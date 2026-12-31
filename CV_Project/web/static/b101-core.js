'use strict';
// Shared B10.1 rules. Extracted without changes from inputcheck101.html and journey101.html.
(() => {
function quality({meta:m,proposals:p,tracks:t}){
const byId=new Map(t.map(r=>[r.id,r]));
function collectInput(side){
 const stream=m.streams[side],tracks=t.filter(r=>r.side===side),queried=p.filter(r=>byId.get(r.query)?.side===side);
 const h=[],counts=[];let searchable=0;
 for(const tr of tracks){
   let real=0;
   if(tr.searchable)searchable++;
   for(const point of tr.points){
     if(point[5])continue;
     real++;h.push(point[4]*stream.height);
   }
   counts.push(real);
 }
 h.sort((x,y)=>x-y);
 const v=m.gait_summary?.[side],n=h.length;
 const hits=(...states)=>queried.filter(o=>states.includes(o.state)).length;
 return {
   camera:side?'B':'A',width:stream.width,height:stream.height,fps:stream.fps??null,hz:m.sample_rate,
   tracks:tracks.length,measured:n,median_px:n?+((h[(n-1)>>1]+h[n>>1])/2).toFixed(1):null,
   under50:h.filter(x=>x<50).length,have24:counts.filter(k=>k>=24).length,searchable,
   attempted:v?.tried??null,passed:v?.passed??null,initial:v?.single??null,
   retry:v?.retry??null,adaptive:v?.adaptive??null,any:v?.unique??null,queries:queried.length,
   compared:hits('same','different'),changed:queried.filter(o=>o.gait!==o.base).length,
   missing:hits('missing'),few:hits('single'),scale:hits('scale'),off:hits('off')
 };
}

return [collectInput(0),collectInput(1)];
}
function assembleJourneys(votes,tracks,rate){
 const edges=new Map(),visited=new Set(),output=[];
 const add=(a,b)=>{if(!edges.has(a))edges.set(a,new Set());edges.get(a).add(b)};
 for(const [key,value] of votes)if(value==='same'){
  const [a,b]=key.split(',');add(a,b);add(b,a);
 }
 for(const seed of [...edges.keys()].sort()){
  if(visited.has(seed))continue;
  const todo=[seed],ids=[],pairs=new Set(),seen=[new Set(),new Set()],tips=new Set(),points=[];
  while(todo.length){
   const id=todo.pop();if(visited.has(id))continue;
   visited.add(id);ids.push(id);
   for(const target of edges.get(id)){
    pairs.add([id,target].sort().join(','));
    if(!visited.has(target))todo.push(target);
   }
  }
  ids.sort();
  const members=new Set(ids);
  for(const [key,value] of votes){
   if(value==='same')continue;
   const [a,b]=key.split(',');
   if(members.has(a)&&members.has(b))tips.add('组内有不同判断或证据不足');
  }
  for(const id of ids){
   const track=tracks.get(id),side=track.side;
   let measured=0;
   for(const sample of track.points){
    if(sample[5])continue;
    const pos=Math.round(sample[0]*rate);
    if(seen[side].has(pos))tips.add('同一机位同时出现了不同轨迹');
    seen[side].add(pos);points.push([pos,id,sample]);measured++;
   }
   if(!measured)tips.add('存在没有实测点的轨迹');
  }
  points.sort((a,b)=>a[0]-b[0]||a[1].localeCompare(b[1]));
  const unique=new Set([...seen[0],...seen[1]]).size;
  output.push({label:'G-'+seed,ids,pairs:[...pairs].sort(),points,unique,overlap:points.length-unique,tips:[...tips]});
 }
 return output;
}

window.Campus.b101={quality,assembleJourneys,stop:()=>{}};
})();
