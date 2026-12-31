'use strict';
// Additional evidence at decision time. No training labels, run names, camera IDs or saved votes.
(() => {
  const B=window.Campus.b101;
  const finite=Number.isFinite,median=a=>B.motion.quantile(a);
  const supported=(t,margin,rank,visual)=>finite(t.data?.margin)&&finite(t.data?.rank_margin)&&finite(t.data?.visual)
    &&t.data.margin>=margin&&t.data.rank_margin>=rank&&t.data.visual>=visual;
  // For opposite-facing views consider a departure near the bottom followed
  // by an arrival near the bottom. All displacement and height changes are
  // tested WITHIN each view. Never compare pixel coordinates across cameras.
  function edge(points,last,hz){
    const p=[...points.values()];
    if(last)p.reverse();
    const a=p.filter(r=>Math.abs(r[0]-p[0][0])<=.31);
    const b=p.filter(r=>{const dt=Math.abs(r[0]-p[0][0]);return dt>=1.1&&dt<=1.71});
    if(a.length<Math.max(2,Math.round(.24*hz))||b.length<Math.max(3,Math.round(.34*hz)))return false;
    const mid=(set,k)=>median(set.map(v=>v[k]));
    const y=mid(a,2),h=mid(a,4);
    return y>=.8&&h>=.25&&y-mid(b,2)>=.08&&h>=mid(b,4)*1.035;
  }
  function doorway(t,first,last,hz){
    if(!t.travel||t.travel.gap<1||t.travel.gap>12||t.small<Math.max(20,2*hz))return false;
    if(first.values().next().value[0]>last.values().next().value[0])[first,last]=[last,first];
    return edge(first,true,hz)&&edge(last,false,hz);
  }
  function context(t,all){
    const peers=all.filter(v=>v!==t&&!v.issue&&!v.changed&&!v.rivals.length&&!v.objection);
    if(t.doorway){
      // The gap is learned from OTHER reciprocal pairs in this clip. Use
      // both travel directions only when both ends exhibit the near passage.
      // A narrowly tied alternative can still inform the elapsed time. It
      // never counts as a vote for which identity took that route.
      const others=peers.filter(v=>v.doorway&&v.score>=.75&&supported(v,-.03,.01,.60));
      const gaps=others.map(v=>v.travel.gap),center=median(gaps);
      const spread=median(gaps.map(g=>Math.abs(g-center)));
      if(gaps.length>=3&&spread<=Math.max(.6,.3*center)){
        t.interval={n:gaps.length,median:center,compatible:Math.abs(t.travel.gap-center)<=Math.max(1,.35*center,3*spread)};
      }
    }
  }
  // A long blind interval and a second overlapping person at a shared
  // endpoint together make a match unsafe outside the jointly seen part.
  function occlusion(t,b,get,boxIoU){
    if(t.issue||!t.joint||t.balanced||t.changed||t.rivals.length||t.objection)return;
    const ids=[t.id,t.peer],both=ids.map(get);
    const gap=m=>{
      let prev;
      for(const f of m.keys()){
        if(f-prev-1>=b.rate)return true;
        prev=f;
      }
      return false;
    };
    if(!both.some(gap))return;
    const frames=[...both[0].keys()].filter(f=>both[1].has(f));
    const edge=f=>Math.min(Math.abs(f-frames[0]),Math.abs(f-frames.at(-1)))<=b.rate;
    let peak=null;
    for(const id of ids){
      const tr=b.tracks.get(id),points=[...get(id)].filter(([f])=>edge(f));
      for(const [other,z] of b.tracks){
        if(z.side!==tr.side||other===id||z.manual||z.splitFrom||z.cutAt!=null)continue;
        const boxes=get(other);
        if(boxes.size<5)continue;
        let n=0,best=null;
        for(const [frame,p] of points){
          if(!boxes.has(frame))continue;
          const value=boxIoU(p,boxes.get(frame));
          if(value<.50)continue;
          n++;
          if(!best||value>best.value)best={frame,id,other,value};
        }
        if(n>=Math.max(2,Math.ceil(b.rate*.2))&&(!peak||best.value>peak.value))peak=best;
      }
    }
    if(peak){
      t.issue=peak.id+' 与 '+peak.other+' 在共同观测边缘重叠，且有一路中断至少 1 秒。请检查两段轨迹。';
      t.pin=peak;t.strong=false;
    }
  }
  function transfer(t,mode){
    // Disjoint tracks never pass merely for a high appearance cosine.
    if(!t.travel||!t.endorsed||t.travel.gap<1||t.travel.gap>12||t.small<30||t.score<.80||t.routeHint?.deviates)return '';
    if(mode==='auto'&&t.interval?.compatible&&supported(t,.20,1,.75))return 'passage';
    if(mode==='transit'&&t.physics.journey&&t.data?.route?.fit>=.65&&t.data.route.quality>=.75&&
       t.data.route.alignment>=.8&&supported(t,.35,2,.75))return 'transit';
    return '';
  }
  function synchronised(t,mode){
    if(!t.joint||t.encounter||t.sync.conflict||!t.sync.continuous||!t.sync.moving)return '';
    // The lower appearance floor requires verified ground-plane movement.
    if(mode==='overlap'&&t.physics.ground&&t.endorsed&&t.joint>=20&&t.joint>=.65*t.small&&
       t.score>=.80&&supported(t,.18,1,.70))return 'ground';
    return '';
  }
  B.criteria={doorway,context,transfer,synchronised,occlusion};
})();
