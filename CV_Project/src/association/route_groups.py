"""Convert unambiguous route proposals to anonymous groups. No transitive merging."""
import numpy as np
from src.data_manager.schemas import GlobalIdentity,CrossCameraLink
from src.privacy.anonymizer import AnonymousIdManager

def group_tracks(tr,emb,decisions):
    members={t.tracklet_key:t for group in tr.values() for t in group}
    if len(members)!=sum(map(len,tr.values())):raise ValueError('Duplicate track key')
    for k,t in members.items():t.embedding=emb.get(k)
    paired={}
    edges=[]
    for d in decisions:
        if not d['accept']:continue
        k,u=d['a'],d['b']
        a,b=members[k],members[u]
        if a.camera_id==b.camera_id or k in paired or u in paired:raise ValueError('One-to-one conflict')
        if a.start_time_sec>b.start_time_sec:a,b=b,a
        gap=b.start_time_sec-a.end_time_sec
        edge=CrossCameraLink(src_key=a.tracklet_key,dst_key=b.tracklet_key,src_cam=a.camera_id,dst_cam=b.camera_id,
            src_track_id=a.local_track_id,dst_track_id=b.local_track_id,cosine_sim=float(d['appearance']),
            dt_sec=gap,overlap=gap<=0,direction=f'{a.camera_id}->{b.camera_id}',temporal_prior=float(d.get('timing',1.)),
            joint_cost=None)
        edges.append(edge)
        paired[k]=(u,edge);paired[u]=(k,edge)
    gen=AnonymousIdManager(prefix='Anon-')
    used={};identities=[]
    for k in sorted(members,key=lambda k:(members[k].start_time_sec,k)):
        if k in used:continue
        keys=[k];links=[]
        if k in paired:
            u,edge=paired[k];keys.append(u);links.append(edge)
            status='matched_cross_camera'
        elif k not in emb:status='no_embedding_unmatched'
        else:status='single_camera_unmatched'
        anon=gen.next_id(seed=k,match_status=status)
        identities.append(GlobalIdentity(anon,keys,sorted({members[v].camera_id for v in keys}),links,
            min(members[v].start_time_sec for v in keys),max(members[v].end_time_sec for v in keys),status))
        for key in keys:used[key]=anon
    keys=[k for k in members if k in emb]
    z=np.stack([emb[k] for k in keys]) if keys else np.empty((0,512))
    return dict(links=edges,tracklet_to_anon=used,identities=identities,tracklet_keys=keys,similarity_matrix=z@z.T)