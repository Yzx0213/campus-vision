from run_b9 import *
if __name__=='__main__':
    stable_mode='--stable' in sys.argv
    name='smoke'+str(time.time_ns())
    dest=predict_interval('plaza',D,8500,60,name,destination=CACHE,conservative=stable_mode)
    summary=load(dest/'run_summary.json')
    assert summary['association_scheme']==('b9s' if stable_mode else 'b9') and summary['dataset']['split']=='custom'
    assert len(summary['cameras'])==2 and all(x['processed_frames']==60 for x in summary['cameras'])
    assert len(load(dest/'phase2_association/b9_recover.json'))==summary['total_tracklets']
    print('CUSTOM INTERVAL OK',summary['total_tracklets'],summary['total_links'])
