"""Additional holdout. Use the frozen inference implementations in a separate process."""
from common101 import *
import common101 as common
XPLAN=D/'design/extension_split.json'
XROOT=W/'extension'
XROOT.mkdir(exist_ok=True,parents=True)
XH=load(XPLAN)['holdout']
XPAIR=XH['pairs'];XTIME=XH['test']
def extract():
    import extract_subset as exporter
    exporter.S=XPLAN;exporter.W=XROOT;exporter.folder=FRAMES
    exporter.main()
def enable():
    # Module state is scoped to this short-lived process. Do not change files for the primary test.
    assert not set(sum(common.PAIR.values(),[]))&set(sum(XPAIR.values(),[]))
    assert all(b<=m or n<=a for a,b in XTIME.values() for m,n in common.SLICES.values())
    common.SLICES.update(XTIME)
    common.PAIR.clear();common.PAIR.update(XPAIR);common.FRESH=tuple(XTIME)
    assert sum(len(common.sample(s,c)) for s,sg,cs in common.clips('new') for c in cs)==36000
def run(stage):
    if stage=='extract':return extract()
    enable()
    if stage=='vision':
        import vision101
        vision101.run('new',wait=True)
    elif stage=='appearance':
        import appearance101
        appearance101.run(['new'])
    elif stage=='mask':
        import silhouette101
        silhouette101.run(['new'],320)
    elif stage=='gait':
        import gait101
        gait101.run(['new'],320)
    elif stage=='verify':
        rec=load(XROOT/'extract_status.json');assert rec['selected']==36000
        must(XPLAN,rec['sha256'])
        for s,scene,cs in common.clips('new'):
            for c in cs:
                r=load(FRAMES/f'{s}_{c}.json')
                assert rec['groups'][f'{s}_{c}']==r
                f=hashlib.sha256(''.join(sha(frame_path(s,c,t)) for t in sample(s,c)).encode()).hexdigest()
                assert f==r['sha256']
        print('Verified 36,000 individual frames in 48 camera blocks')
    else:raise ValueError(stage)
if __name__=='__main__':run(sys.argv[1])
