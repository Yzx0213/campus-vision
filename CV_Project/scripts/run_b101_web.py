"""Run the frozen B10.1 engine on one selected pair. Only derived results are published."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("cam_A", "cam_B")


def write_json(dest, obj):
    dest.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf8")


def save_replay(dest, stream, side, traces, rate, observed, privacy):
    """Use the very frames sampled by incoming101, including offsets and unequal source frame rates."""
    from incoming101 import read
    scale = min(1280 / stream.width, 960 / stream.height, 1.0)
    width, height = [2 * max(1, round(x * scale / 2)) for x in (stream.width, stream.height)]
    video = dest / "phase1_tracking" / f"tracked_{CAMERAS[side]}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), rate, (width, height))
    if not writer.isOpened():
        raise ValueError("无法创建本机回放文件，请检查磁盘和视频编码组件")
    boxes = [[] for _ in stream.paths]
    for t in traces:
        if t['side'] != side:
            continue
        trail = []
        for ts, x, y, w, h, interp in t["points"]:
            frame = round(ts * rate)
            if trail and frame != trail[-1][0] + 1:
                trail = []
            trail.append((frame, (int(x*width), int(y*height))))
            rect = (max(0,round((x-w/2)*width)),max(0,round((y-h)*height)),
                    min(width-1,round((x+w/2)*width)),min(height-1,round(y*height)))
            boxes[frame].append((t["id"], rect, int(interp), [v[1] for v in trail[-24:]]))
    clean=None
    try:
        # B10.1 has no pre-assigned global identity video. Its second media
        # slot holds the masked background for the reviewed trajectories.
        if privacy=="masked":
            review=dest/"phase2_association"/f"global_{CAMERAS[side]}.mp4"
            review.parent.mkdir(exist_ok=True)
            clean=cv2.VideoWriter(str(review),cv2.VideoWriter_fourcc(*"mp4v"),rate,(width,height))
            if not clean.isOpened():
                raise ValueError("无法创建纠错回放底图，请检查磁盘空间")
        for i,path in enumerate(stream.paths):
            if privacy == "tracks":
                img = np.full((height, width, 3), (54, 43, 23), np.uint8)
                for j in range(1,10):
                    cv2.line(img,(width*j//10,0),(width*j//10,height),(70,57,37))
                    cv2.line(img,(0,height*j//10),(width,height*j//10),(70,57,37))
            else:
                img=read(path)
                if (img.shape[1],img.shape[0]) != (width,height):
                    img = cv2.resize(img, (width,height), interpolation=cv2.INTER_AREA)
                # Obscure the top of each tracked box before drawing labels. No face crops retained.
                for _,(x,y,r,b),_,_ in boxes[i]:
                    pad = max(2, (r-x)//8)
                    cv2.rectangle(img,(x-pad,y-pad),(r+pad,y+max(3,int(.37*(b-y)))), (57,68,68),-1)
                if clean is not None:
                    clean.write(img)
            for name,(x,y,r,b),interpolated,trail in boxes[i]:
                color = (118,237,88) if name in observed else ((248,204,82) if not side else (85,190,255))
                if interpolated:
                    color = (183,183,183)
                if len(trail)>1:
                    cv2.polylines(img,[np.array(trail, np.int32)],False,color,2,cv2.LINE_AA)
                cv2.rectangle(img,(x,y),(r,b),color,2)
                label = name + ('*' if interpolated else '')
                size = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.50,1)[0][0]+6
                y0=max(y-19,0);x0=max(0,min(x,width-size))
                cv2.rectangle(img,(x0,y0),(x0+size,y0+18),color,-1)
                cv2.putText(img,label,(x0+3,y0+14),cv2.FONT_HERSHEY_SIMPLEX,.50,(18,29,31),1,cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()
        if clean is not None:
            clean.release()
    for source in ([video,review] if clean is not None else [video]):
        cap=cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(stream.paths) or not cap.read()[0]:
                raise ValueError("回放编码不完整，请检查可用磁盘空间")
        finally:
            cap.release()


def run(job):
    started=time.perf_counter()
    dest=Path(job["output"])
    folder=Path(job["scratch"])
    sys.path.insert(0,job["engine"])
    import demo101 as engine
    from incoming101 import prepare_pair
    def progress(label):
        print("PROGRESS "+label,flush=True)
    engine.tick=lambda text:progress(text) if not text.startswith("处理完成") else None
    config=job["settings"]
    progress("检查两路视频、起点与帧率")
    streams,ids,rate,calibs=prepare_pair(job["inputs"],folder,config["seconds"],
            (config["start_a"],config["start_b"]),(None,None),job["calibration"])
    mode=config["mode"]
    if mode=="auto" and calibs:
        mode="overlap"
    spec=engine.load(engine.CONFIG)
    engine.check_spec(spec)
    meta,proposals,traces,positions=engine.evaluate_stream(
        streams,ids,rate,calibs,mode,spec,detector=config["detector"],
        ranking=config["ranking"],gait=config["gait"],size=320)
    progress("准备双向候选与区域统计")
    engine.save_demo(dest/"b101",meta,proposals,traces,positions)
    # Use the engine's own quality/occupancy packet and its canonical batch fingerprint.
    page=(dest/"b101/index.html").read_text(encoding="utf8")
    packet=json.loads(page.split('<script id="data" type="application/json">',1)[1].split('</script>',1)[0])
    assert packet['meta']==meta and len(packet['zones'])==2
    observed={k for row in proposals if row['recommended'] for k in (row['query'],row['display'])}
    (dest/"phase1_tracking").mkdir()
    for side,st in enumerate(streams):
        progress("生成机位 "+"AB"[side]+" 的带框回放")
        save_replay(dest,st,side,traces,rate,observed,config["privacy"])
    (dest/"analytics").mkdir()
    write_json(dest/"analytics/analytics_summary.json",packet)
    with (dest/"b101/occupancy.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["camera","time_seconds","source_frame_index","all"]+["zone_"+str(i+1) for i in range(9)])
        for side,stream in enumerate(streams):
            counts=packet['zones'][side]['occupancy']
            for i,n in enumerate(counts[-1]):
                w.writerow(["AB"[side],round(i/rate,6),stream.source[i],n]+[a[i] for a in counts[:9]])
    cameras=[dict(camera_id=c,label='机位 '+c[-1],width=st.width,height=st.height,
                  fps=rate,processed_frames=len(ids),tracklets_count=len([t for t in traces if t["side"]==side]))
             for side,(c,st) in enumerate(zip(CAMERAS,streams))]
    summary=dict(dataset=dict(name="B10.1 授权样片" if config['source']=='sample' else "B10.1 双路视频"),
        association_scheme="b101",settings=config,cameras=cameras,detector_model=meta["detector"],
        total_tracklets=len(traces),total_identities=len(traces),total_links=0,cross_camera_identities=0,
        paired_candidates=meta["paired_candidates"],queries=len(proposals),blur_head=True,retain_raw_crops=False,
        calibrated=bool(calibs),total_elapsed_sec=round(time.perf_counter()-started,2),sample_id=packet['packet'])
    write_json(dest/"run_summary.json",summary)


if __name__=="__main__":
    try:
        run(json.loads(Path(sys.argv[1]).read_bytes()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        # Only return a user-facing input message. Never expose local filenames in the UI.
        message=str(exc).splitlines()[0][:140] if str(exc) else ""
        if isinstance(exc,ValueError) and message and not any(c in message for c in ("\\","/",":")):
            print("ISSUE "+message,flush=True)
        elif "out of memory" in message.lower():
            print("ISSUE 显存不足。请关闭其他推理任务，或改用标准检测和更短片段。",flush=True)
        elif isinstance(exc, OSError) and exc.errno==28:
            print("ISSUE 本机磁盘空间不足，请缩短片段。",flush=True)
        sys.exit(1)
