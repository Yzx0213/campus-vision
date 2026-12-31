'use strict';
// A review layer for B10.1. Never modify the analyzed packet, stored predictions or evaluation tables.
(() => {
  const C=window.Campus,B=C.b101,states=new WeakMap();
  const key=(id,f)=>id+':'+f, side=id=>id[0]==='A'?0:1, camera=id=>'cam_'+id[0];
  const manualId=id=>/^[AB]M[0-9]{3,6}$/.test(id);
  const header='sample_id,camera,track,frame,time_seconds,x1,y1,x2,y2,source,from_frame';
  const order=(a,b)=>a.id.localeCompare(b.id)||a.frame-b.frame;
  const clip=(n,a,b)=>Math.max(a,Math.min(n,b));
  const canName=(m,aliases,id,name)=>typeof name==='string'&&/^[AB]\d{3,8}$/.test(name)&&
    name[0]===id[0]&&!m.original.has(name)&&![...aliases.values()].includes(name);
  function tailId(m,id,aliases=m.aliases){
    if(aliases.has(id))return aliases.get(id);
    let n=0;
    for(const k of m.original.keys())if(k[0]===id[0]&&/^[AB]\d+$/.test(k))n=Math.max(n,Number(k.slice(1)));
    const used=new Set(aliases.values());
    let candidate;
    do{candidate=id[0]+String(++n).padStart(3,'0')}while(used.has(candidate));
    return candidate;
  }
  function baseId(m,id){
    for(const [parent,child] of m.aliases)if(child===id)return parent;
    return id;
  }
  const legacyId=(d,id)=>typeof id==='string'&&id.endsWith('-2')?prepare(d).aliases.get(id.slice(0,-2))||id:id;
  // Dynamic IDs must also be correct on the first frame, before any review.
  B.reviewBackground=(d,cam)=>!!d.b101&&!!d.cameras[cam]?.media?.global;
  B.reviewRequest=async(d,kind,payload)=>{
    const response=await fetch('/api/runs/'+encodeURIComponent(d.run_id)+'/review/'+kind,{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({packet:d.b101.packet,...payload})
    });
    const data=await response.json();
    if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'该操作暂时不可用，请手动核对。');
    return data;
  };
  B.canRematch=(d,id)=>{
    const b=B.book(d),tr=b.tracks.get(id);
    if(!tr||B.decisions(b).occupied.has(id))return false;
    const edited=tr.manual||tr.points.some(p=>p[6]==='manual');
    return (d.review_media&&(edited||tr.cutAt!=null))||(tr.cutAt!=null&&d.review_scores);
  };
  // A boundary refers to the first frame of the new segment. Both segments
  // must contain an actual model observation, independent of later box edits.
  function canSplit(m,id,f){
    const tr=m.original.get(id);
    return !!(m.allowed&&tr&&Number.isInteger(f)
      &&tr.points.some(p=>!p[5]&&Math.round(p[0]*m.hz)<f)
      &&tr.points.some(p=>!p[5]&&Math.round(p[0]*m.hz)>=f));
  }
  function validRecord(d,m,r){
    if(!r||typeof r.id!=='string'||(!manualId(r.id)&&!m.original.has(r.id)))return false;
    const cam=d.cameras[camera(r.id)];
    if(!cam||!Number.isInteger(r.frame)||r.frame<0||r.frame>=d.b101.meta.frames)return false;
    if(!Array.isArray(r.box)||r.box.length!==4||!r.box.every(Number.isInteger))return false;
    const [x,y,u,v]=r.box;
    if(x<0||y<0||u>cam.width||v>cam.height||u-x<2||v-y<2)return false;
    if(r.from!=null&&(!Number.isInteger(r.from)||r.from<0||r.frame-r.from<2||r.frame-r.from>m.maxGap))return false;
    return !m.seen.has(key(r.id,r.frame));
  }
  function prepare(d){
    if(states.has(d))return states.get(d);
    const p=d.b101,hz=p.meta.sample_rate;
    const m={key:'campus.repair.v1.'+d.run_id+'.'+p.packet,hz,maxGap:Math.floor(2*hz),seen:new Set(),
      original:new Map(p.tracks.map(t=>[t.id,t])),marks:new Map(),cuts:new Map(),aliases:new Map(),history:[],local:true,
      allowed:d.summary.settings.privacy!=='tracks',revision:0,derived:null,next:[1,1]};
    for(const t of p.tracks)for(const pt of t.points)if(!pt[5])m.seen.add(key(t.id,Math.round(pt[0]*hz)));
    if(m.allowed)try{
      const entries=JSON.parse(localStorage.getItem(m.key)||'[]');
      if(!Array.isArray(entries)||entries.length>20000)throw Error('invalid');
      for(const r of entries){
        if(!validRecord(d,m,r)||m.marks.has(key(r.id,r.frame)))throw Error('invalid');
        m.marks.set(key(r.id,r.frame),r);
      }
    }catch{m.local=false;m.marks.clear()}
    if(m.allowed)try{
      const saved=JSON.parse(localStorage.getItem(m.key+'.split')||'[]');
      for(const [id,f,child] of saved)if(canSplit(m,id,f)&&!m.cuts.has(id)){
        const name=child??tailId(m,id);
        if(!canName(m,m.aliases,id,name))throw Error('invalid');
        m.cuts.set(id,f);m.aliases.set(id,name);
      }
    }catch{m.local=false;m.cuts.clear();m.aliases.clear()}
    for(const {id} of m.marks.values())if(manualId(id))m.next[side(id)]=Math.max(m.next[side(id)],Number(id.slice(2))+1);
    states.set(d,m);return m;
  }
  function nextId(d,cam){
    const m=prepare(d),letter=cam.slice(-1);
    return letter+'M'+String(m.next[side(letter)]).padStart(3,'0');
  }
  function expanded(m){
    const records=[...m.marks.values()].sort(order),all=[];
    for(const r of records){
      const first=r.from==null?null:m.marks.get(key(r.id,r.from));
      if(first&&!(first.frame<m.cuts.get(r.id)&&r.frame>=m.cuts.get(r.id))){
        for(let i=first.frame+1;i<r.frame;i++){
          const k=key(r.id,i);
          if(m.seen.has(k)||m.marks.has(k))continue;
          const a=(i-first.frame)/(r.frame-first.frame);
          all.push({id:r.id,frame:i,box:r.box.map((v,j)=>Math.round(first.box[j]*(1-a)+v*a)),source:'linear',from:r.from});
        }
      }
      all.push({...r,source:'manual'});
    }
    return all;
  }
  function derive(d){
    const m=prepare(d);
    if(m.derived)return m.derived;
    const rows=expanded(m),tracks=new Map(m.original);
    const replay={replay_tracks:{...d.replay_tracks},tracklet_info:{...d.tracklet_info},tracklet_to_anon:{...d.tracklet_to_anon}};
    const trackKey=new Map(Object.entries(d.tracklet_to_anon).map(([k,id])=>[id,k]));
    const edits=new Map();
    for(const r of rows){
      if(!edits.has(r.id))edits.set(r.id,[]);
      edits.get(r.id).push(r);
    }
    for(const [id,items] of edits){
      const cam=camera(id),{width:w,height:h}=d.cameras[cam];
      const orig=m.original.get(id)||{id,side:side(id),manual:true,searchable:false,points:[]};
      const points=new Map(orig.points.map(p=>[Math.round(p[0]*m.hz),p]));
      const ref=trackKey.get(id)||cam+':'+id,raw=d.replay_tracks[ref]||{stitched_key:ref,boxes:[]};
      const boxes=new Map(raw.boxes.map(p=>[p[0],p]));
      for(const {frame:f,box,source} of items){
        const [x,y,u,v]=box;
        points.set(f,[f/m.hz,(x+u)/(2*w),v/h,(u-x)/w,(v-y)/h,source==='linear'?1:0,source]);
        boxes.set(f,[f,...box,source]);
      }
      const sorted=[...boxes.values()].sort((a,b)=>a[0]-b[0]);
      tracks.set(id,{...orig,points:[...points.values()].sort((a,b)=>a[0]-b[0])});
      replay.replay_tracks[ref]={...raw,boxes:sorted};
      replay.tracklet_to_anon[ref]=id;
      if(!replay.tracklet_info[ref])replay.tracklet_info[ref]={camera_id:cam,manual:true,local_track_id:id,
        start_frame:sorted[0][0],end_frame:sorted.at(-1)[0],start_time_sec:sorted[0][0]/m.hz,end_time_sec:sorted.at(-1)[0]/m.hz};
    }
    // Keep the first ID (and its judgments). A new segment has no inherited pair.
    // Never carry an estimated path across a human-declared break.
    for(const [id,f] of m.cuts){
      const tr=tracks.get(id),ref=trackKey.get(id),raw=replay.replay_tracks[ref];
      const frame=p=>Math.round(p[0]*m.hz);
      const before=frame(tr.points.findLast(p=>!p[5]&&frame(p)<f));
      const after=frame(tr.points.find(p=>!p[5]&&frame(p)>=f));
      for(const second of [false,true]){
        const part=second?tailId(m,id):id,k=second?ref+'-2':ref;
        const keep=i=>second?i>=after:i<=before;
        const points=tr.points.filter(p=>keep(frame(p)));
        const estimates=new Set(points.filter(p=>p[5]).map(frame));
        const boxes=raw.boxes.filter(p=>keep(p[0])).map(p=>estimates.has(p[0])?[...p.slice(0,5),'linear']:p);
        tracks.set(part,{...tr,id:part,points,cutAt:f,splitFrom:second?id:null,searchable:false});
        replay.replay_tracks[k]={...raw,stitched_key:k,boxes};
        replay.tracklet_to_anon[k]=part;
        const start=boxes[0][0],end=boxes.at(-1)[0];
        replay.tracklet_info[k]={...d.tracklet_info[ref],local_track_id:second?part:d.tracklet_info[ref].local_track_id,
          start_frame:start,end_frame:end,start_time_sec:start/m.hz,end_time_sec:end/m.hz};
      }
    }
    m.derived={replay,tracks:[...tracks.values()],rows};
    return m.derived;
  }
  function packet(d){
    const m=prepare(d);
    if(!m.marks.size&&!m.cuts.size)return d.b101;
    const v=derive(d);
    if(v.packet)return v.packet;
    const zones=d.b101.zones.map(a=>({occupancy:a.occupancy.map(c=>c.slice()),density:a.density.map(r=>r.slice()),tracks:a.tracks.slice()}));
    const cell=(x,y)=>clip(Math.floor(y*3),0,2)*3+clip(Math.floor(x*3),0,2);
    const touched=new Map();
    for(const r of m.marks.values()){
      const cam=d.cameras[camera(r.id)],z=zones[side(r.id)];
      const x=(r.box[0]+r.box[2])/(2*cam.width),y=r.box[3]/cam.height;
      const idx=cell(x,y);
      if(!touched.has(r.id)){
        const prior=(m.original.get(r.id)?.points||[]).filter(p=>!p[5]);
        const active=new Set(prior.map(p=>cell(p[1],p[2])));
        if(prior.length)active.add(9);
        touched.set(r.id,active);
      }
      const active=touched.get(r.id);
      for(const q of [idx,9]){
        z.occupancy[q][r.frame]++;
        if(!active.has(q)){z.tracks[q]++;active.add(q)}
      }
      const dy=Math.min(z.density.length-1,Math.floor(y*z.density.length));
      const dx=Math.min(z.density[dy].length-1,Math.floor(x*z.density[dy].length));
      z.density[dy][dx]+=1/m.hz;
    }
    if(m.cuts.size){
      // Identity edits change segment totals but never attendance or dwell time.
      for(const z of zones)z.tracks.fill(0);
      for(const tr of v.tracks){
        const cells=new Set(tr.points.filter(p=>!p[5]).map(p=>cell(p[1],p[2])));
        if(cells.size)cells.add(9);
        for(const idx of cells)zones[tr.side].tracks[idx]++;
      }
    }
    return v.packet={...d.b101,tracks:v.tracks,zones};
  }
  // Flag short holes bracketed by observations. A suggested rectangle is never saved
  // automatically. It can represent occlusion, a missed detection or a tracking failure.
  function gaps(d,letter){
    const m=prepare(d),v=derive(d);
    if(!v.gaps){
      v.gaps={A:[],B:[]};
      for(const t of v.tracks){
        if(t.manual||t.splitFrom)continue;
        const cam=d.cameras[camera(t.id)];
        let a=null;
        for(const p of t.points){
          if(p[5])continue;
          const f=Math.round(p[0]*m.hz),j=a?Math.round(a[0]*m.hz):-1;
          if(a&&f-j>1&&f-j<=m.maxGap){
            const frame=Math.floor((j+f)/2),alpha=(frame-j)/(f-j);
            const blend=i=>a[i]+(p[i]-a[i])*alpha;
            const x=blend(1),y=blend(2),w=blend(3),h=blend(4);
            const l=clip(Math.round((x-w/2)*cam.width),0,cam.width),r=clip(Math.round((x+w/2)*cam.width),0,cam.width);
            const u=clip(Math.round((y-h)*cam.height),0,cam.height),b=clip(Math.round(y*cam.height),0,cam.height);
            if(r>l&&b>u)v.gaps[t.id[0]].push({id:t.id,start:j+1,end:f-1,frame,box:[l,u,r,b]});
          }
          a=p;
        }
      }
      for(const list of Object.values(v.gaps))list.sort((a,b)=>a.frame-b.frame||a.id.localeCompare(b.id));
    }
    return v.gaps[letter];
  }
  function persist(d,m,next,cuts=m.cuts,aliases=m.aliases){
    const b=B.book(d);
    m.cuts=cuts;m.aliases=aliases;m.marks=next;m.derived=null;m.revision++;
    for(const r of next.values())if(manualId(r.id))m.next[side(r.id)]=Math.max(m.next[side(r.id)],Number(r.id.slice(2))+1);
    try{
      localStorage.setItem(m.key+'.split',JSON.stringify([...cuts].map(([id,f])=>[id,f,aliases.get(id)])));
      localStorage.setItem(m.key,JSON.stringify([...next.values()]));m.local=true;
    }catch{m.local=false}
    b.tracks.clear();
    for(const t of derive(d).tracks)b.tracks.set(t.id,t);
    b.queue=null;
    // Do not allow an old pairing undo to resurrect a now-removed manual track.
    b.history=b.history.filter(changes=>changes.every(([k])=>b.valid.has(k)));
    C.replay.invalidate(d);
  }
  function setSplit(d,id,f){
    const m=prepare(d),cuts=new Map(m.cuts),aliases=new Map(m.aliases);
    if(f===null){
      if(!cuts.has(id))return;
      if([...B.book(d).votes.keys()].some(k=>k.split(',').includes(tailId(m,id))))
        throw Error(tailId(m,id)+' 已有独立判断。请先在「全部人工判断」清除该段的判断，再撤销拆分。');
      cuts.delete(id);aliases.delete(id);
    }else{
      if(cuts.has(id)||!canSplit(m,id,f))throw Error('请在轨迹中间选择换人时刻，前后都要有实际检测框。');
      cuts.set(id,f);aliases.set(id,tailId(m,id));
    }
    persist(d,m,m.marks,cuts,aliases);
  }
  function check(d,m,next){
    if(!m.allowed)throw Error('仅轨迹回放缺少场景画面，无法补框。');
    if(next.size>20000)throw Error('单个任务最多保留 20,000 个人工框，请先导出。');
    const ids=new Set();
    for(const r of next.values()){
      if(!validRecord(d,m,r))throw Error('框坐标、帧号或轨迹不匹配，不能覆盖已有实测框。');
      ids.add(r.id);
      if(r.from!=null){
        if(!next.has(key(r.id,r.from)))throw Error('补间缺少对应的起始框。');
        for(let f=r.from+1;f<r.frame;f++){
          if(next.has(key(r.id,f))||m.seen.has(key(r.id,f)))throw Error('这段内已有观测，请逐段补框。');
        }
      }
    }
    for(const k of B.book(d).votes.keys())for(const id of k.split(',')){
      if(manualId(id)&&!ids.has(id))throw Error(id+' 已有跨镜判断。请先在「全部人工判断」清除此编号的判断，再移除最后一个框。');
    }
  }
  function commit(d,next,cuts=prepare(d).cuts,aliases=prepare(d).aliases){
    const m=prepare(d);
    check(d,m,next);
    const diff=[];
    for(const k of new Set([...m.marks.keys(),...next.keys()]))if(m.marks.get(k)!==next.get(k))diff.push([k,m.marks.get(k)]);
    if(!diff.length&&cuts.size===m.cuts.size)return;
    if(diff.length)m.history.push(diff);if(m.history.length>50)m.history.shift();
    persist(d,m,next,cuts,aliases);
  }
  function put(d,id,frame,box,from=null){
    const m=prepare(d),next=new Map(m.marks);
    for(const [k,r] of next)if(r.id===id&&r.from!=null&&r.from<frame&&frame<r.frame)next.set(k,{...r,from:frame});
    next.set(key(id,frame),{id,frame,box,from});
    commit(d,next);
  }
  function remove(d,id,frame){
    const m=prepare(d),next=new Map(m.marks);
    next.delete(key(id,frame));
    for(const [k,r] of next)if(r.id===id&&r.from===frame)next.set(k,{...r,from:null});
    commit(d,next);
  }
  function undo(d){
    const m=prepare(d),changes=m.history.at(-1);
    if(!changes)return;
    const next=new Map(m.marks);
    for(const [k,r] of changes)if(r)next.set(k,r);else next.delete(k);
    check(d,m,next);m.history.pop();persist(d,m,next);
  }
  function download(filename,rows){
    const text=rows.map(r=>r.join(',')).join('\r\n');
    const url=URL.createObjectURL(new Blob(['\uFEFF',text,'\r\n'],{type:'text/csv;charset=utf-8'}));
    const el=document.createElement('a');
    el.href=url;el.download=filename+'.csv';document.body.append(el);el.click();el.remove();
    setTimeout(()=>URL.revokeObjectURL(url),3000);
  }
  function exportMarks(d){
    const m=prepare(d),pid=d.b101.packet;
    if(!m.marks.size&&!m.cuts.size)return;
    download('boxes_'+pid.slice(0,10),[(header+(m.cuts.size?',new_track':'')).split(','),...[...m.marks.values()].sort(order).map(r=>[
      pid,r.id[0],r.id,r.frame,(r.frame/m.hz).toFixed(5),...r.box,'manual',r.from??'',...(m.cuts.size?['']:[])
    ]),...[...m.cuts].map(([id,f])=>[pid,id[0],id,f,(f/m.hz).toFixed(5),'','','','','split','',tailId(m,id)])]);
  }
  function importMarks(d,text){
    const lines=text.replace(/^\uFEFF/,'').trimEnd().split(/\r?\n/),m=prepare(d);
    const format=lines.shift(),named=format===header+',new_track';
    if((!named&&format!==header)||!lines.length)throw Error('请选择本系统导出的单镜修正 CSV 或旧补框表。');
    const next=new Map(m.marks),known=new Set(),cuts=new Map(m.cuts),aliases=new Map(m.aliases);
    for(const line of lines){
      const [pid,cam,id,f,t,x,y,u,v,source,from,...rest]=line.split(',');
      const name=named?rest.shift():'';
      if(named&&(name===undefined||(source!=='split'&&name!=='')))throw Error('修正表缺少或多出新编号。');
      if(pid!==d.b101.packet)throw Error('单镜修正表与当前视频任务不匹配。');
      if(source==='split'){
        if(rest.length||!id||cam!==id[0]||!/^\d+$/.test(f)||!t||!Number.isFinite(+t)||Math.abs(+t-Number(f)/m.hz)>.0001||
            [x,y,u,v,from].some(q=>q!=='')||!canSplit(m,id,+f)||known.has(id)||cuts.has(id)&&cuts.get(id)!==+f)
          throw Error('拆分记录无效或与本机拆分位置冲突，未导入。');
        const child=named?name:tailId(m,id,aliases);
        if(aliases.has(id)?aliases.get(id)!==child:!canName(m,aliases,id,child))
          throw Error('新编号无效或与本机轨迹冲突，未导入。');
        known.add(id);cuts.set(id,+f);aliases.set(id,child);continue;
      }
      if(rest.length||source!=='manual'||!id||cam!==id[0]||![f,x,y,u,v,...(from===''?[]:[from])].every(v=>/^\d+$/.test(v))||
        !t||!Number.isFinite(+t)||Math.abs(+t-Number(f)/m.hz)>.0001)throw Error('补框表格式不正确。');
      const r={id,frame:Number(f),box:[x,y,u,v].map(Number),from:from===''?null:Number(from)},k=key(id,r.frame);
      if(!validRecord(d,m,r)||known.has(k))throw Error('检查轨迹编号、重复帧号和框坐标。');
      known.add(k);
      if(next.has(k)){
        const old=next.get(k);
        if(old.from!==r.from||old.box.join()!==r.box.join())throw Error('同一帧已有不同的补框，未导入。');
      }else next.set(k,r);
    }
    const count=next.size-m.marks.size;
    commit(d,next,cuts,aliases);return count;
  }
  function exportCounts(d){
    const m=prepare(d),p=packet(d),rows=[['sample_id','camera','frame','time_seconds','model_count','manual_count','reviewed_count']];
    for(const c of [0,1]){
      const raw=d.b101.zones[c].occupancy[9];
      p.zones[c].occupancy[9].forEach((count,f)=>rows.push([p.packet,'AB'[c],f,(f/m.hz).toFixed(5),raw[f],count-raw[f],count]));
    }
    download('occupancy_reviewed_'+p.packet.slice(0,10),rows);
  }
  B.markers={prepare,key,nextId,derive,put,remove,undo,packet,gaps,importMarks,exportMarks,exportCounts,manualId,baseId,tailId,legacyId,canSplit,setSplit};
  const edited=d=>prepare(d).marks.size||prepare(d).cuts.size;
  B.repairTracks=d=>edited(d)?derive(d).tracks:d.b101.tracks;
  B.repairReplay=d=>edited(d)?derive(d).replay:d;
  B.repairTimeline=(d,cam,raw)=>prepare(d).marks.size?packet(d).zones[side(cam.slice(-1))].occupancy[9]:raw;
  Object.assign(C.actions,{
    repairCsv:()=>exportMarks(C.state.detail),
    repairCounts:()=>exportCounts(C.state.detail)
  });
})();
