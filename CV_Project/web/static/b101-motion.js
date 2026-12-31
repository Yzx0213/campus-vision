'use strict';
// All inputs are predictions from this clip. No camera IDs, labels, saved verdicts or training data.
(() => {
  const B=window.Campus.b101;
  const len=v=>Math.hypot(...v);
  const dot=(a,b)=>Math.max(-1,Math.min(1,(a[0]*b[0]+a[1]*b[1])/(len(a)*len(b)||1)));
  const minus=(v,w)=>[v[0]-w[0],v[1]-w[1]];
  function quantile(series,f=.5){
    const a=series.slice().sort((x,y)=>x-y);
    if(!a.length)return NaN;
    const j=(a.length-1)*f,i=Math.floor(j);
    return a[i]+(a[Math.ceil(j)]-a[i])*(j-i);
  }
  const med=(pts,k)=>quantile(pts.map(p=>p[k]));
  const center=pts=>[med(pts,1),med(pts,2)];
  const diff=(p,q)=>[(p[1]-q[1])/Math.max(.0001,(p[3]+q[3])*.5),(p[2]-q[2])/Math.max(.0001,(p[4]+q[4])*.5)];
  const move=(a,b,w,h)=>[(b[0]-a[0])/w,(b[1]-a[1])/h];
  function common(a,b){
    const x=[],y=[];
    for(const [f,p] of a)if(b.has(f)){x.push(p);y.push(b.get(f))}
    return [x,y];
  }
  function path(pts){
    const n=Math.max(1,Math.floor(pts.length*.18)),w=Math.max(.0001,med(pts,3)),h=Math.max(.0001,med(pts,4));
    const start=center(pts.slice(0,n)),end=center(pts.slice(-n));
    const d=move(start,end,w,h),blocks=[];
    const count=Math.min(6,Math.floor(pts.length/2));
    for(let i=0;i<count;i++)blocks.push(center(pts.slice(Math.floor(i*pts.length/count),Math.floor((i+1)*pts.length/count))));
    const travel=blocks.slice(1).reduce((s,v,i)=>s+len(move(blocks[i],v,w,h)),0);
    return {d,travel,span:len(d),efficiency:len(d)/Math.max(.01,travel)};
  }
  function breaks(pts,hz,mark){
    // Only large discontinuities corroborated by the points before and after.
    // A smooth turn or an isolated bad box is insufficient by itself.
    const n=Math.max(2,Math.round(.32*hz));
    for(let i=n;i+n<=pts.length;i++){
      const p=pts[i-1],q=pts[i],dt=q[0]-p[0];
      if(dt<=0||dt>1.05/hz)continue;
      const jump=len(diff(p,q));
      const scale=Math.max(q[4]/p[4],p[4]/q[4]);
      if(jump<Math.max(.68,3.6*dt)&&scale<1.6)continue;
      const before=pts.slice(i-n,i),after=pts.slice(i,i+n);
      if(q[0]-before[0][0]>.75||after.at(-1)[0]-p[0]>.75)continue;
      const w=Math.max(.0001,(p[3]+q[3])*.5),h=Math.max(.0001,(p[4]+q[4])*.5);
      const drift=len(move(center(before),center(after),w,h));
      const step=len(diff(q,p)),jitter=Math.max(len(diff(before[0],p)),len(diff(after.at(-1),q)))/(n-1);
      const ratio=med(before,4)/med(after,4);
      if((step>Math.max(.78,4.0*dt,3.5*jitter)&&drift>.85)||
        (scale>1.6&&Math.max(ratio,1/ratio)>1.55&&drift>.45)){
        mark?.(q);
        return q[0].toFixed(1)+' 秒附近位置或框高突变，请检查是否换人';
      }
    }
    return '';
  }
  function duplicate(a,b,ious){
    const [x,y]=common(a,b),n=x.length;
    if(n<10||n<.8*Math.min(a.size,b.size)||n>.6*Math.max(a.size,b.size))return false;
    if(quantile(ious,.1)<.36||quantile(ious)<.45)return false;
    // A short overlapping detection can have a stable offset. Require both
    // absolute proximity and compatible motion from first to last block.
    const offsets=x.map((p,i)=>diff(p,y[i]));
    const xs=offsets.map(o=>o[0]),ys=offsets.map(o=>o[1]);
    if(quantile(xs.map(Math.abs),.8)>.38||quantile(ys.map(Math.abs),.8)>.18)return false;
    if(quantile(xs,.9)-quantile(xs,.1)>.18||quantile(ys,.9)-quantile(ys,.1)>.13)return false;
    const s=path(x),t=path(y);
    if(Math.min(s.efficiency,t.efficiency)<.86||Math.min(s.span,t.span)<.80||dot(s.d,t.d)<.97)return false;
    const n0=Math.max(1,Math.floor(n*.18)),w=med(x,3),h=med(x,4);
    const d=z=>move(center(z.slice(0,n0)),center(z.slice(-n0)),w,h);
    return len(minus(d(x),d(y)))<=.23;
  }
  function fragment(a,b,hz){
    // This is an explanation for review, never a licence to stitch two IDs.
    const ab=[...a.values()],ba=[...b.values()];
    if(Math.min(ab.length,ba.length)<8)return null;
    const [first,last]=ab[0][0]<ba[0][0]?[ab,ba]:[ba,ab];
    const x=first.at(-1),y=last[0],gap=y[0]-x[0];
    if(gap<=0||gap>Math.max(.7,1.5/hz)||Math.abs(Math.log(y[4]/x[4]))>.27)return null;
    const p=first.find(z=>x[0]-z[0]<=.75),q=last.findLast(z=>z[0]-y[0]<=.75);
    const u=diff(x,p),v=diff(q,y),step=diff(y,x);
    if(Math.min(x[0]-p[0],q[0]-y[0])<.35||Math.min(len(u),len(v))<.32||dot(u,v)<.80)return null;
    const pred=u.map((z,i)=>.5*gap*(z/(x[0]-p[0])+v[i]/(q[0]-y[0])));
    if(len(minus(pred,step))>.58||len(step)>2.1)return null;
    return {gap,first:ab===first};
  }
  // Speeds in raw camera pixels are incomparable across views. For uncalibrated
  // footage use only within-view movement and agreement in observation time.
  function simultaneous(a,b,hz){
    const [x,y]=common(a,b),n=x.length;
    let best=n?1:0,run=best;
    for(let i=1;i<n;i++){
      run=(x[i][0]-x[i-1][0])*hz<1.55?run+1:1;best=Math.max(run,best);
    }
    if(n<10)return {continuous:false,moving:false,conflict:false,best};
    const v=path(x),w=path(y);
    const continuous=best>=Math.min(n,Math.max(10,Math.ceil(1.5*hz)))&&n>=.72*(1+Math.round((x.at(-1)[0]-x[0][0])*hz));
    // A person walking towards the camera can change in scale more than in
    // horizontal position. Require a consistent trend across multiple windows.
    const advances=(series,m)=>{
      if(m.span>=.55&&m.efficiency>.65)return true;
      if(n<3*hz||m.span<.20||m.efficiency<.65)return false;
      const heights=Array.from({length:4},(_,i)=>med(series.slice(Math.floor(n*i/4),Math.floor(n*(i+1)/4)),4));
      const shift=Math.log(heights[3]/heights[0]);
      return Math.abs(shift)>=.12&&heights.slice(1).every((z,i)=>Math.sign(shift)*(z-heights[i])>=0);
    };
    const moving=advances(x,v)&&advances(y,w);
    const shortRun=best>=10&&n>=.8*(1+Math.round((x.at(-1)[0]-x[0][0])*hz));
    const conflict=n>=2*hz&&Math.min(v.travel,w.travel)<.22&&Math.max(v.span,w.span)>3.5;
    return {continuous,moving,conflict,best,shortRun};
  }
  function timing(a,b,hz){
    if(!a.size||!b.size)return null;
    const x=[...a.values()],y=[...b.values()];
    const ab=y[0][0]-x.at(-1)[0],ba=x[0][0]-y.at(-1)[0];
    if(Math.max(ab,ba)<=0)return null;
    const [prev,next]=ab>ba?[x,y]:[y,x];
    const exit=prev.at(-1),enter=next[0];
    const gap=Math.max(ab,ba),label=ab>ba?'A → B':'B → A';
    // Same-direction transfers can be compared within each view. Never subtract
    // endpoint coordinates belonging to two different cameras.
    const point=(set,from)=>center(set.filter(p=>Math.abs(p[0]-from[0])<=Math.max(.2,1/hz)));
    return {gap,label,exit:point(prev,exit),enter:point(next,enter)};
  }
  function travelHint(t,others){
    const route=t.travel;
    if(!route)return null;
    const neighbours=others.filter(v=>v!==t&&v.travel?.label===route.label&&v.endorsed&&v.score>=.80&&
      !v.changed&&!v.issue&&!v.rivals.length&&v.travel.gap<=45&&
      len(minus(route.exit,v.travel.exit))<=.28&&len(minus(route.enter,v.travel.enter))<=.28);
    if(neighbours.length<3)return null;
    const gaps=neighbours.map(v=>v.travel.gap),median=quantile(gaps);
    const mad=quantile(gaps.map(g=>Math.abs(g-median)));
    if(mad>Math.max(1.5,median*.45))return null;
    return {n:gaps.length,median,deviates:Math.abs(route.gap-median)>Math.max(1.75,median*.65,4.5*mad)};
  }
  function physical(s,travel,mode,rate,joint){
    const z=s?.plane,r=s?.route;
    const complete=(v,keys)=>keys.every(k=>Number.isFinite(v[k]));
    const result={ground:false,journey:false,conflict:'',detail:''};
    if(mode==='overlap'&&z&&joint>=10&&complete(z,['frames','median','p80'])&&z.frames>=10&&z.frames<=joint){
      const moving=Number.isFinite(z.cosine)&&Number.isFinite(z.speed_error);
      result.ground=z.frames>=.6*joint&&z.median<=1.1&&z.p80<=1.65&&moving&&z.cosine>=.70&&z.speed_error<=.80;
      if(z.frames>=.6*joint&&z.frames>=15&&(z.median>3.5||
        (moving&&z.cosine<-.45&&z.speed_error>1.35&&z.p80>1.7)))
        result.conflict='地面位置或行走方向有明显差异，请检查配对和标定。';
      result.detail='标定有效 '+z.frames+' 帧，地面距离中位数约 '+z.median.toFixed(1)+' 米'+
        (moving?'，'+(z.cosine>=.70?'行走方向相近':z.cosine<-.45?'行走方向相反':'行走方向证据有限'):'，位移不足以比较方向')+'。';
    }
    if(mode==='transit'&&r&&travel&&complete(r,['gap','distance','quality','alignment','fit'])&&
      Math.abs(r.gap-travel.gap)<=Math.max(.16,1/rate)&&r.quality>=.45&&r.gap>=.5){
      const speed=r.distance/r.gap;
      result.journey=r.gap>=1&&r.gap<=30&&r.quality>=.60&&r.alignment>=.50&&r.fit>=.48&&speed>=.40&&speed<=2.60;
      if(r.quality>=.65&&(speed>4.5&&r.distance>6||r.alignment<-.65&&r.distance>3))
        result.conflict='两路端点间的速度或方向异常，请检查通行路线与时间对齐。';
      result.detail='端点直线距离约 '+r.distance.toFixed(1)+' 米，所需平均速度至少约 '+speed.toFixed(1)+' 米/秒。'+
        (result.journey?'行进方向和时间支持通行。':'通行证据有限。');
    }
    return result;
  }
  Object.assign(B,{motion:{breaks,duplicate,fragment,simultaneous,quantile,common,timing,travelHint,physical}});
})();
