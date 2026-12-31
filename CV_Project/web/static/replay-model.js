'use strict';
// A visit belongs to one camera. An anonymous ID can have more than one visit.
(() => {
  const cache=new WeakMap();
  const getList=(map,k)=>{
    if(!map.has(k))map.set(k,[]);
    return map.get(k);
  };
  function index(d){
    if(cache.has(d))return cache.get(d);
    const frames=new Map(),people=new Map(),groups=new Map(),tracks=new Map();
    const model={frames,people,groups,tracks};
    const view=d.b101&&typeof window!=='undefined'?window.Campus?.b101?.repairReplay?.(d)||d:d;
    const estimated=new Set();
    if(d.b101)for(const t of d.b101.tracks)for(const p of t.points)if(p[5])estimated.add(t.id+'/'+Math.round(p[0]*d.b101.meta.sample_rate));
    for(const [key,raw] of Object.entries(view.replay_tracks||{})){
      const meta=view.tracklet_info[key],id=view.tracklet_to_anon[key],cam=meta?.camera_id;
      const camera=d.cameras[cam];
      if(!camera||!id||!raw.boxes?.length)continue;
      const group=raw.stitched_key||key;
      const t={key,cam,id,group,local:meta.manual?'人工新增':'T'+meta.local_track_id,rows:[]};
      if(!frames.has(cam))frames.set(cam,new Map());
      const byFrame=frames.get(cam);
      for(const [f,x,y,right,bottom,source] of raw.boxes){
        const sec=camera.frame_timestamps_sec?.[f]??f/(camera.fps||10);
        if(!Number.isFinite(sec)||right<=x||bottom<=y)continue;
        const o={f,x,y,w:right-x,h:bottom-y,sec,t,source:source||(estimated.has(id+'/'+f)?'linear':undefined)};
        t.rows.push(o);
        getList(byFrame,f).push(o);
      }
      if(!t.rows.length)continue;
      t.first=t.rows[0];t.last=t.rows.at(-1);
      tracks.set(key,t);
      getList(groups,group).push(t);
      if(!people.has(id))people.set(id,{id,tracks:[],links:[],ticks:new Map()});
      people.get(id).tracks.push(t);
    }
    for(const list of groups.values())list.sort((a,b)=>a.first.sec-b.first.sec);
    for(const person of people.values())person.tracks.sort((a,b)=>a.first.sec-b.first.sec);
    (d.links||[]).forEach((l,i)=>people.get(l.anon_id)?.links.push(i));
    cache.set(d,model);
    return model;
  }
  function rowsAt(d,cam,f){
    return index(d).frames.get(cam)?.get(f)||[];
  }
  function members(d,key){
    const model=index(d),t=model.tracks.get(key);
    return t?model.groups.get(t.group).filter(item=>item.cam===t.cam&&item.id===t.id):[];
  }
  // B5 archives have no replay boxes or raw_to_stitched map. Only expand a
  // representative when the stored identity has ONE such key in this camera
  // and both the trajectory and raw-ID mapping agree. Do not enable playback.
  function sourceKeys(d,key){
    const tracks=members(d,key);
    if(tracks.length)return tracks.map(t=>t.key);
    const cam=d.tracklet_info?.[key]?.camera_id,id=d.tracklet_to_anon?.[key];
    if(!cam||!id)return [key];
    const identity=d.identities?.find(g=>g.anon_id===id);
    const reps=identity?.tracklet_keys?.filter(k=>d.tracklet_info?.[k]?.camera_id===cam);
    if(reps?.length!==1||reps[0]!==key)return [key];
    const keys=(d.trajectories?.[cam]||[]).filter(t=>t.anon_id===id&&
      d.tracklet_to_anon?.[t.tracklet_key]===id&&d.tracklet_info?.[t.tracklet_key]?.camera_id===cam)
      .map(t=>t.tracklet_key);
    return keys.includes(key)?[...new Set(keys)].sort((a,b)=>d.tracklet_info[a].start_frame-d.tracklet_info[b].start_frame):[key];
  }
  function observedPoints(d,key){
    const cam=d.tracklet_info?.[key]?.camera_id,keys=new Set(sourceKeys(d,key));
    return (d.trajectories?.[cam]||[]).filter(t=>keys.has(t.tracklet_key)).flatMap(t=>t.points||[]).sort((a,b)=>a[0]-b[0]);
  }
  function meta(d,key){
    const raw=d.tracklet_info[key],group=members(d,key);
    if(group.length>1){
      const end=group.reduce((a,b)=>a.last.f>b.last.f?a:b).last;
      return {...raw,start_frame:group[0].first.f,end_frame:end.f,
        start_time_sec:group[0].first.sec,end_time_sec:end.sec,
        label:group.map(t=>t.local).join(' + ')};
    }
    const keys=sourceKeys(d,key);
    if(keys.length<2)return raw;
    const parts=keys.map(k=>d.tracklet_info[k]),last=parts.reduce((a,b)=>a.end_frame>b.end_frame?a:b);
    return {...raw,start_frame:parts[0].start_frame,start_time_sec:parts[0].start_time_sec,
      end_frame:last.end_frame,end_time_sec:last.end_time_sec,label:parts.map(t=>'T'+t.local_track_id).join(' + ')};
  }
  // A bar spans the first to last observation. Only continuous runs count
  // towards the recorded duration; a missing frame or camera time jump breaks a run.
  function intervalStats(d,key){
    const metaInfo=meta(d,key)||{},camera=d.cameras[metaInfo.camera_id];
    const ts=camera?.frame_timestamps_sec||[];
    const group=members(d,key);
    let samples;
    if(group.length){
      samples=group.flatMap(t=>t.rows.map(r=>[r.f,r.sec]));
    }else{
      // An analytics-only task may have trajectory points but no saved frame boxes.
      samples=observedPoints(d,key).map(p=>[p[0],ts[p[0]]??p[1]]);
    }
    const points=samples.filter(([f,t])=>Number.isInteger(f)&&Number.isFinite(t)).sort((a,b)=>a[0]-b[0]);
    const first=metaInfo.start_time_sec??ts[metaInfo.start_frame]??points[0]?.[1];
    const last=metaInfo.end_time_sec??ts[metaInfo.end_frame]??points.at(-1)?.[1];
    const span=Number.isFinite(first)&&Number.isFinite(last)&&last>=first?last-first:null;
    const gaps=[];
    const limit=Math.max(.45,1.5/(camera?.fps||10));
    const detailed=span!=null&&points.length>0&&Math.abs(points[0][1]-first)<.002&&Math.abs(points.at(-1)[1]-last)<.002;
    if(detailed){
      for(let i=1;i<points.length;i++){
        const [f,a]=points[i-1],[g,b]=points[i];
        if(b>a&&(g>f+1||b-a>limit))gaps.push({from:a,to:b});
      }
    }
    const missing=gaps.reduce((sum,g)=>sum+g.to-g.from,0);
    return {first,last,span,gaps,missing,recorded:detailed?Math.max(0,span-missing):null};
  }
  function steps(d,person,mode){
    if(person.ticks.has(mode))return person.ticks.get(mode);
    const all=person.tracks.filter(t=>d.cameras[t.cam].media[mode]).flatMap(t=>t.rows);
    all.sort((a,b)=>a.sec-b.sec);
    const ticks=[];
    // Merge near-simultaneous views only. A camera never loses an observation.
    for(const row of all){
      let tick=ticks.at(-1);
      const tolerance=Math.min(.06,.51/(d.cameras[row.t.cam].fps||10));
      if(!tick||tick.byCam.has(row.t.cam)||row.sec-tick.sec>tolerance){
        tick={sec:row.sec,byCam:new Map()};
        ticks.push(tick);
      }
      tick.byCam.set(row.t.cam,row);
    }
    person.ticks.set(mode,ticks);
    return ticks;
  }
  function simultaneous(a,b){
    let j=0,best=null,score=Infinity;
    // Prefer an interior point of a real overlap of two raw segments, not the
    // midpoint of a stitched interval, which can be inside a gap or at an edge.
    for(const p of a){
      while(j+1<b.length&&Math.abs(b[j+1].sec-p.sec)<Math.abs(b[j].sec-p.sec))j++;
      const q=b[j],offset=Math.abs(p.sec-q.sec);
      const margin=Math.min(p.sec-p.t.first.sec,p.t.last.sec-p.sec,q.sec-q.t.first.sec,q.t.last.sec-q.sec);
      const cost=offset>.065?10000+offset*100:offset-Math.min(5,margin)*.15;
      if(cost<score){best=[p,q];score=cost}
    }
    return best;
  }
  function pair(d,l){
    if(!l)return null;
    const sides=['src','dst'].map(side=>members(d,l[side+'_key']));
    if(sides.some(ts=>!ts.length||ts.some(t=>t.id!==l.anon_id)))return null;
    const [a,b]=sides.map(side=>side.flatMap(t=>t.rows).sort((p,q)=>p.sec-q.sec));
    const atEdge=l.overlap?simultaneous(a,b):[a.at(-1),b[0]];
    const middle=[a,b].map(list=>list[Math.floor(list.length/2)]);
    const gaps=sides.flatMap(group=>group.slice(1).map((t,i)=>({
      from:group[i],to:t,seconds:t.first.sec-group[i].last.sec
    })));
    return {sides,atEdge,middle,gaps,l};
  }
  // The video timeline also contains times before, between and after real
  // observations. Keep a gap out of the track; cursor is its predecessor
  // (-1 before the first observation), so the next tick is always cursor+1.
  function locate(ticks,sec){
    let lo=0,hi=ticks.length;
    while(lo<hi){
      const mid=(lo+hi)>>1;
      if(ticks[mid].sec<sec-1e-6)lo=mid+1;else hi=mid;
    }
    if(lo<ticks.length&&Math.abs(ticks[lo].sec-sec)<=1e-6)return {cursor:lo,point:ticks[lo]};
    return {cursor:lo-1,point:{sec,byCam:new Map(),gap:true}};
  }
  function nextBreak(ticks,cursor,a=ticks[cursor]){
    const b=ticks[cursor+1];
    if(!a||!b)return null;
    const delta=b.sec-a.sec;
    const switchCam=!a.gap&&![...a.byCam.keys()].some(id=>b.byCam.has(id));
    return {delta,switchCam,skip:delta>.45};
  }
  // Clear a path at a missing frame. Keep this consistent with the video renderer.
  function trail(d,row,mode,measured,limit=Infinity){
    const points=[],{t}=row;
    for(let i=row.f;i>=0&&points.length<limit;i--){
      const p=rowsAt(d,t.cam,i).find(r=>mode==='local'?r.t===t:r.t.id===t.id);
      if(!p||(measured&&!measured.has(p.t.id+'/'+p.f)))break;
      points.push((p.x+p.w/2)+','+(p.y+p.h));
    }
    return points.reverse().join(' ');
  }
  const api={index,rowsAt,sourceKeys,observedPoints,meta,intervalStats,steps,pair,locate,nextBreak,trail,invalidate:d=>cache.delete(d)};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else window.Campus.replay=api;
})();
