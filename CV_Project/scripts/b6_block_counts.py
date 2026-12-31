"""Build paired, anonymous 100-frame tallies. No tracks, images, frame IDs or features."""
from b6_select import *
import yaml

def main():
    ref={(r['camera'],r['mode']):r for r in csv.DictReader((E/'test_detection.csv').open(encoding='utf-8-sig'))}
    cfg=yaml.safe_load(CONFIG.read_bytes())
    out=[]
    for c in CAMS:
        d=np.load(E/f'cache/test/m960_{c}.npz')
        frames=d['ids'].tolist()
        assert len(frames)==1200 and frames==list(range(frames[0],frames[0]+1200))
        raw=d['boxes'].copy()
        cal=raw.copy()
        cal[:,1:5]=correct(raw[:,1:5],cfg['detector']['box_calibration'][f'cam_{c}'])
        tallies=[]
        for first in range(0,1200,100):
            g,ig=gt(c,frames[first:first+100],'h50')
            counts=[]
            for a in (raw,cal):
                bs=a[(a[:,0]>=first)&(a[:,0]<first+100)].copy()
                bs[:,0]-=first
                result=ap(bs,g,ig)
                counts.append([int(result[k+'@0.5']) for k in ('tp','fp','fn')])
            tallies.append(counts)
        for j,key in enumerate(('model','calibration')):
            r=ref[(f'cam_{c}',key)]
            assert np.array_equal(np.array(tallies)[:,j,:].sum(axis=0),[int(r[k+'@0.5']) for k in ('tp','fp','fn')])
        out.append(tallies)
    (E/'paired_counts.json').write_text(json.dumps(out,separators=(',',':')),encoding='ascii')
    print('Aggregates reconcile with every camera', np.array(out).shape)

if __name__=='__main__':main()
