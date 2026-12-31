"""Launcher for the team-only Web update. No web server is exposed outside loopback."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys,subprocess,tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
APP=ROOT/'CV_Project'
MANIFEST=HERE/'package.json'
SOURCES=HERE/'from09.json'

def digest(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def safe(root,rel):
    path=root/rel
    if Path(rel).is_absolute() or not path.resolve().is_relative_to(root.resolve()):raise ValueError('目录外路径 '+rel)
    return path
def match(f,r):
    return f.is_file() and f.stat().st_size==r['bytes'] and digest(f)==r['sha256']
def verify():
    rows=load(MANIFEST)['files']
    bad=[r['path'] for r in rows if not match(safe(ROOT,r['path']),r)]
    if bad:raise ValueError('文件缺失或发生变化，请重新解压到新目录。\n'+'\n'.join(bad[:6]))
    print('更新包校验通过，共',len(rows),'个文件。',flush=True)
def runtime_ready(rows):
    return all((ROOT/r['path']).is_file() and (ROOT/r['path']).stat().st_size==r['bytes'] for r in rows)
def locate(given):
    if given:
        p=Path(given.strip('"')).expanduser().resolve()
        options=[p,p/'09_B101_Runtime',p/'Campus_B101/09_B101_Runtime']
    else:
        options=[p/'09_B101_Runtime' for p in [ROOT,ROOT.parent,ROOT.parent.parent,ROOT.parent/'Campus_B101',ROOT.parent.parent/'Campus_B101']]
    return next((q for q in options if (q/'outputs/Campus_B10_1/design/frozen.json').is_file()),None)
def import_runtime(src):
    rows=load(SOURCES)
    if src is None:
        raise ValueError('未找到解压后的 09_B101_Runtime。请把它放在本更新目录旁，或用 03 手动选择。')
    if src.resolve().is_relative_to(ROOT.resolve()) and src.resolve()!=ROOT/'09_B101_Runtime':
        raise ValueError('请选原交接包中的 09_B101_Runtime。')
    changes=[]
    for r in rows:
        dst=safe(ROOT,r['path'])
        if dst.exists():
            if not match(dst,r):raise ValueError('不会覆盖已有文件，请检查 '+r['path'])
        else:changes.append(r)
    size=sum(r['bytes'] for r in changes)
    if size+30*1024**2>shutil.disk_usage(ROOT).free:raise ValueError('请预留至少 800 MB 磁盘空间。')
    print('核对 09 号包。只复制缺少的模型、依赖与样片，旧目录保持不变。',flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='check_09_') as tmp:
        staging=Path(tmp).resolve()
        for r in changes:
            srcfile=safe(src,r['source'])
            stage=safe(staging,r['path'])
            stage.parent.mkdir(parents=True,exist_ok=True)
            if not srcfile.is_file() or srcfile.stat().st_size!=r['bytes']:raise ValueError('09 号包不完整，请核对 '+r['source'])
            shutil.copyfile(srcfile,stage)
            if not match(stage,r):raise ValueError('09 号包版本不同或文件损坏，请核对 '+r['source'])
        for r in sorted(changes,key=lambda r:r['path']=='CV_Project/weights/MANIFEST.json'):
            dst=safe(ROOT,r['path'])
            if dst.exists():raise ValueError('另一个启动程序正在复制文件，请稍后启动。')
            dst.parent.mkdir(parents=True,exist_ok=True)
            (staging/r['path']).rename(dst)
    print('已核对运行文件',len(rows),'个，本次复制',round(size/1024**2,1),'MiB。',flush=True)
def launch(args):
    cmd=[sys.executable,'-B','-X','utf8','scripts/launch_course.py',*args]
    e=os.environ.copy()
    for name in ('CAMPUS_B101_DIR','B10_BASE','B101_WORK','B10_WORK','B101_TEN','B101_DATA','PYTHONPATH','PYTHONHOME'):
        e.pop(name,None)
    e.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             CAMPUS_MTMCT_ROOT=str(APP),PROJECT_ROOT=str(APP),B101_DATA=str(APP/'Datasets/SCOUT/scout'))
    return subprocess.call(cmd,cwd=APP,env=e)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--runtime',metavar='DIR')
    ap.add_argument('--ask',action='store_true')
    ap.add_argument('--no-open',action='store_true')
    ap.add_argument('--no-import',action='store_true')
    ap.add_argument('--stop',action='store_true')
    ap.add_argument('--port',type=int,default=8022)
    x=ap.parse_args()
    if x.stop:return launch(['--stop'])
    if x.ask:x.runtime=input('请把 09_B101_Runtime 文件夹拖到这里并回车\n').strip()
    if x.runtime or x.ask:
        verify()
        import_runtime(locate(x.runtime))
        return 0
    rows=load(SOURCES)
    if x.check:
        verify()
        if runtime_ready(rows):
            bad=[r['path'] for r in rows if not match(safe(ROOT,r['path']),r)]
            if bad:raise ValueError('运行文件校验失败 '+str(bad[:3]))
            print('09 号运行文件校验通过。显卡和 Python 依赖另行检查。')
        else:print('可用已保存的演示任务。尚未接入 09 号运行文件。')
        return 0
    import importlib.util
    modules=('numpy','cv2','yaml','uvicorn','fastapi','multipart','pydantic')
    missing=[m for m in modules if importlib.util.find_spec(m) is None]
    if missing:raise ValueError('缺少回放依赖 '+', '.join(missing)+'。请先使用 05 安装回放环境，或指定已有项目解释器。')
    if not runtime_ready(rows):
        src=locate(None)
        if src and not x.no_import:
            try:import_runtime(src)
            except (OSError,ValueError) as exc:print('运行文件未接入，仍可回放。',exc,flush=True)
        else:print('启动回放和纠错。分析新视频可用 03 接入原包的 09_B101_Runtime。',flush=True)
    return launch(['--port',str(x.port)]+(['--no-open'] if x.no_open else []))
if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError) as exc:print('提示：',exc);sys.exit(1)
