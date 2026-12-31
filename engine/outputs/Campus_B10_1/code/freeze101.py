"""Record model provenance and the complete experimental contract before sequence_1 scoring."""
from predict101 import *
def plan(sizes=(320,512)):
    a=load(D/'design/route_selection.json')
    b=load(D/'design/context_selection.json')
    must(D/'design/route_selection.json',b['source']);must(D/'code/context101.py',b['context'])
    must(R/'route_selection.csv',a['evidence']);must(R/'context_selection.csv',b['table'])
    must(D/'code/develop101.py',a['code']);must(D/'code/choose101.py',b['code'])
    code=['common101','quality101','silhouette101','gait101','appearance101','vision101','matrix101','score101',
          'context101','memo101','develop101','choose101','predict101','freeze101','extract_subset','supplement101']
    tr=load(D/'design/travel_selection.json')
    must(D/'design/travel_prior.json',tr['prior'])
    must(D/'code/travel101.py',tr['predictor'])
    must(R/'travel_selection.csv',tr['table'])
    code+=['travel101','travel_select101','fittravel101','partial101','extension101','evaluate101','diagnose101','trackcheck101','stable101','continuity101']
    internal=[f'code/{k}.py' for k in code]+[f'design/{x}.json' for x in ('split','dino','route_selection','context_selection','travel_prior','travel_selection')]
    deps=['experiments/b7/lock.json','experiments/b7/split.json','experiments/b8/cal2.json','experiments/b8/priors.json',
          'experiments/b8/route_lock.json','experiments/b8/tracking_lock.json','src/association/route_search.py',
          'src/reid/temporal_retrieval.py','src/evaluation/mtmct_metrics.py','src/evaluation/scout_gt.py',
          'scripts/b9_descriptors.py','scripts/b8_features.py','scripts/b8_calibrate.py','scripts/b8_tracker.py','scripts/b7_common.py']
    deps+=['experiments/b9/stable/lock.json','experiments/b9/trust.json','src/tracking/reliability.py',
           'src/tracking/stable.py','scripts/b9_hypotheses.py','src/evaluation/mot_metrics.py','src/evaluation/det_metrics.py']
    det=load(PRE/'experiments/b7/lock.json');weights='weights/'+det['model']
    must(PRE/weights,det['sha'][weights]);deps+=[weights]
    deps+=[x.relative_to(PRE).as_posix() for x in (PRE/'weights').glob('osnet*.pth')]
    pinned=[f'code/{s}.py' for s in ('common10','windows10','geometry10','sil10','rank10','network10','features10')]
    pinned+=['protocol.json','results/projected_box_dev.json']
    return dict(version='B10.1',created=now(),sizes=list(sizes),rescue=512 in sizes,travel=tr['recipe'],
      extension='Secondary hypotheses. Camera-specific journey score fit on original sequence_2 B8 route training spans only. Secondary small-window branch only for tracks with no qualified main window, 16-30 real masks, no duplication, lower confidence. Never replace qualified main embeddings.',
      primary='All sequence_1 scorable queries, split per pair and pooled. Re-ID Rank-1. Reference is the original B8 route on the two known pairs and unmodified OSNet cosine on the two unseen pairs. Identity available in the full opposite gallery is required for retrieval evaluation.',
      contrasts=['proposed - reference (non-gait method)','quality_multi - proposed (increment of ordered gait, quality-adjusted, 320)','quality_multi - reference (total)','quality_multi - still and mean shuffled (temporal evidence)','simple_motion - uncalibrated (no geometry)'],
      secondary='Rank-5, retrieval AP, paired direction changes, identity-cluster bootstrap, time blocks, abstention, standalone gait on its own common support, 512 input to segmentation, alternate gallery-wide correction, past replay, strict label association.',
      mapping='IoU >= 0.50, at least 30% of all track observations supporting the dominant person. Repeat with 50%. Retain all gallery candidates, including unmapped ones. No individual-label training. Boot segment is never used in test results.',
      window='24-30 genuine observations in 3 s at 10 Hz. Up to three automatically proposed time-disjoint windows plus original B10 choices. Select by measured quality. Combine windows with less than 40% frame overlap by quality and embedding agreement.',
      scale='Without identity labels. Use positive top-5 score ranges on dev+fit of sequence_2 only. If fewer than 10 in one scene, pool dev+fit scenes. For unseen cameras transfer the generic scores from the original overlapping pair. Do not adapt on test outcomes.',
      fixed_weight=POWER,quality='clip((q - 0.52)/0.36, 0, 1). Pair uses minimum confidence. Only reorder available top-five slots if the first slot is eligible and at least two slots are usable.',
      controls='One repeated middle-frame encoding and five seed-based permutations on the exact same windows. Each control uses the same ordered score scale and the same confidence. Seeds derive from mask content.',
      uncertainty='Cluster by label within sequence, pairing both directions and all fragments. 5000 bootstrap draws, seed 101. Report leave-one-time-block results and exact win/loss counts. Exploratory intervals. Cameras purposively sampled. Unknown labels never counted as correct accepted links.',
      deployment='No silent merge, no overwriting B8/B9/B10. Gait is experimental unless positive on new camera pairs, nonnegative on each known pair, no reversal with stricter labels, evidence stronger than temporal controls, and positive pooled lower bound.',
      initial={k:v['recipe'] for k,v in a['selected'].items()},selection=b['selected'],
      code={p:sha(D/p) for p in internal},external={p:sha(PRE/p) for p in deps},
      b10={p:sha(TEN/p) for p in pinned},weights=load(TEN/'protocol.json')['model'],dino=load(D/'design/dino.json'))
def compile_spec(dry=False):
    spec=plan([320] if dry else [320,512])
    if not dry and (R/'seal.json').is_file():raise RuntimeError('test predictions are sealed')
    check_spec(spec)
    scale,rows=estimate(spec,spec['sizes'])
    spec['scales']=scale
    for r in rows:
        if r['recipe']=='proposed':print(r['scene'],r['size'],r['window'],r['source'],r['n_gait'],r['enabled'],flush=True)
    if dry:
        save(W/'trial.json',spec);emit(W/'trial_scales.csv',rows)
    else:
        emit(R/'scales.csv',rows);spec['scales_sha']=sha(R/'scales.csv')
        if CONFIG.is_file():raise RuntimeError('use a new output folder to repeat a locked experiment')
        save(CONFIG,spec)
    return spec
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry',action='store_true');compile_spec(p.parse_args().dry)
