'use strict';
(() => {
  const C=window.Campus,B=C.b101,{esc,tag,icon,btn}=C;
  // Browser policy only. Similarity is not a calibrated probability.
  const MIN_REID=.90;
  function continuity(t,hz,mark){
    if(t.cutAt!=null||t.splitFrom||t.manual||t.points.some(p=>p[6]==='manual'))return '轨迹已经修正，原分数只适用于修正前';
    const pts=t.points.filter(p=>!p[5]),span=Math.max(1,Math.round(hz*.5));
    if(pts.length<10)return '实测点少于 10 个';
    for(let i=1;i<pts.length;i++){
      const a=pts[i-1],z=pts[i],missed=Math.round((z[0]-a[0])*hz)-1;
      if(missed<=0)continue;
      if(missed>hz*2){mark(z);return z[0].toFixed(1)+' 秒前轨迹中断超过 2 秒'}
      // Around a missed observation, test motion in box-relative coordinates.
      // Suppress jitter. Flag a large turn, never infer or apply a physical split.
      const before=pts[Math.max(0,i-1-span)],after=pts[Math.min(pts.length-1,i+span)];
      const w=(a[3]+z[3])/2,h=(a[4]+z[4])/2;
      if(!(w>0&&h>0))return '框尺寸异常';
      if(missed>hz*.5&&(Math.abs(z[1]-a[1])>2*w||Math.abs(z[2]-a[2])>h)){
        mark(z);return z[0].toFixed(1)+' 秒附近中断后位置跳变';
      }
      const dx=(a[1]-before[1])/w,dy=(a[2]-before[2])/h;
      const ex=(after[1]-z[1])/w,ey=(after[2]-z[2])/h;
      if(Math.min(Math.hypot(dx,dy),Math.hypot(ex,ey))>=.1&&dx*ex+dy*ey<=0){
        mark(z);
        return z[0].toFixed(1)+' 秒附近短暂中断并转向，请检查是否换人';
      }
    }
    return B.motion.breaks(pts,hz,mark);
  }
  // The evidence concerns original top choices only. Never count an item
  // that merely appears on a shortlist as another vote for an identity.
  const closeGap=.03,overlapFloor=.87;
  function measured(t,rate){
    return new Map(t.points.filter(p=>!p[5]).map(p=>[Math.round(p[0]*rate),p]));
  }
  function boxIoU(a,z){
    const [,x,y,w,h]=a,[,u,v,d,e]=z;
    const dx=Math.max(0,Math.min(x+w/2,u+d/2)-Math.max(x-w/2,u-d/2));
    const dy=Math.max(0,Math.min(y,v)-Math.max(y-h,v-e));
    return dx*dy/(w*h+d*e-dx*dy||1);
  }
  function evidence(b,original){
    // Cache immutable model evidence, not human decisions. Mark edits replace
    // track objects, so rebuild if any track was split, redrawn or removed.
    const last=b.evidence;
    if(last&&last.tracks.size===b.tracks.size&&[...b.tracks].every(([id,t])=>last.tracks.get(id)===t))return last;
    const points=new Map(),incoming=new Map(),pairs=new Map(),issues=new Map(),pins=new Map();
    const risk=id=>{
      if(!issues.has(id))issues.set(id,continuity(b.tracks.get(id),b.rate,p=>pins.set(id,{id,frame:Math.round(p[0]*b.rate)})));
      return issues.get(id);
    };
    const get=id=>{
      if(!points.has(id))points.set(id,measured(b.tracks.get(id),b.rate));
      return points.get(id);
    };
    for(const r of original.values()){
      if(!b.valid.has(B.pair(r.query,r.display)))continue;
      if(!incoming.has(r.display))incoming.set(r.display,[]);
      incoming.get(r.display).push(r);
    }
    for(const a of original.values()){
      const id=a.query,peer=a.display,z=original.get(peer),key=B.pair(id,peer);
      if(b.tracks.get(id)?.side!==0||!b.valid.has(key)||z?.display!==id)continue;
      const row=[a,z],endorsed=row.every(r=>r.recommended===true);
      const score=row.every(r=>Number.isFinite(r.reid_similarity))?Math.min(a.reid_similarity,z.reid_similarity):-1;
      const changed=row.some(r=>r.base!==r.display||(b.gaitMode!=='compare'&&r.state==='different'));
      const x=get(id),y=get(peer);
      let joint=0,issue='',pin=null;
      for(const frame of x.keys())if(y.has(frame))joint++;
      const aligned=joint>=10&&joint>=.8*Math.min(x.size,y.size);
      const sync=B.motion.simultaneous(x,y,b.rate),travel=B.motion.timing(x,y,b.rate);
      const data=b.support?.[key]||null;
      const physics=B.motion.physical(data,travel,b.mode,b.rate,joint);
      for(const r of row){
        const why=risk(r.query);
        if(why){issue=r.query+' '+why;pin=pins.get(r.query)||null;break}
      }
      const rivals=[],duplicates=[];
      for(const r of row)for(const challenger of incoming.get(r.display)||[]){
        const who=challenger.query,s=challenger.reid_similarity;
        if(who===r.query||!Number.isFinite(s)||s<.79||score-s>closeGap+1e-8)continue;
        const first=get(r.query),other=get(who);
        let common=0,near=0,high=0;
        const ious=[];
        for(const [f,box] of other){
          if(!first.has(f))continue;
          common++;
          const iou=boxIoU(first.get(f),box);
          ious.push(iou);
          if(iou>=.40)near++;
          if(iou>=.50)high++;
        }
        const alt={id:who,primary:r.query,peer:r.display,score:s,key:B.pair(who,r.display),common,near};
        // Only identify a possible duplicate of the SAME camera. Do not merge
        // the two local IDs or add a second box to an exported journey.
        const clean=Math.abs(score-s)<=closeGap+1e-8&&!risk(who);
        const tight=common>=10&&near>=.90*common&&high>=.60*common;
        const coherent=clean&&!tight&&B.motion.duplicate(first,other,ious);
        if(clean&&(tight||coherent))duplicates.push({...alt,coherent});
        else {
          if(!common&&clean)alt.fragment=B.motion.fragment(first,other,b.rate);
          rivals.push(alt);
        }
      }
      rivals.sort((u,v)=>v.score-u.score);
      const objection=physics.conflict||
        (b.mode==='transit'&&joint>=Math.max(10,b.rate)?'通行模式下两人长时间同时出现，请核对机位关系。':'');
      const strong=endorsed&&score>=MIN_REID&&!changed&&!issue&&!rivals.length&&!objection;
      const balanced=joint>=.5*Math.max(x.size,y.size);
      pairs.set(key,{key,id,peer,score,aligned,joint,balanced,issue,pin,changed,endorsed,strong,rivals,duplicates,
        sync,travel,physics,objection,data,small:Math.min(x.size,y.size),large:Math.max(x.size,y.size)});
    }
    const all=[...pairs.values()];
    for(const t of all){
      t.doorway=B.criteria.doorway(t,get(t.id),get(t.peer),b.rate);
      B.criteria.occlusion(t,b,get,boxIoU);
    }
    // At a crossing, two unrelated mutual pairs can share pixels. This check
    // only limits new relaxations. Neither shared pixels nor a brief pause is a split.
    const crowdedEnd=(id,other)=>{
      const p=[...get(id)],s=get(other);
      if(!p.length||!s.size)return false;
      const length=Math.min(p.length,Math.max(4,Math.round(.7*b.rate)));
      const near=part=>part.map(([frame,a])=>({frame,value:s.has(frame)?boxIoU(a,s.get(frame)):0})).filter(v=>v.value>=.55);
      const head=near(p.slice(0,length)),tail=near(p.slice(-length)),high=head.length>=tail.length?head:tail;
      if(high.length<.55*length||near(p).length>=.6*p.length)return null;
      const peak=high.sort((a,b)=>b.value-a.value)[0];
      return {id,other,...peak};
    };
    for(const t of all){
      B.criteria.context(t,all);
      if(t.travel)t.routeHint=B.motion.travelHint(t,all);
      if(t.aligned&&!t.strong&&!t.issue&&!t.changed&&!t.rivals.length&&t.score>=.79){
        for(const v of all){
          if(v===t||v.issue||v.score<.79)continue;
          const best=crowdedEnd(t.id,v.id)||crowdedEnd(t.peer,v.peer);
          if(!best)continue;
          t.encounter=v.key;t.pin=best;
          break;
        }
      }
    }
    // A crossing often occurs near the end of just one track. The two
    // corresponding comparisons should both point at the same actual frame.
    for(const t of all){
      const side=pairs.get(t.encounter);
      if(!side||!t.pin||side.pin||side.strong||side.issue||side.changed||side.rivals.length||!side.aligned)continue;
      side.encounter=t.key;side.pin={id:t.pin.other,other:t.pin.id,frame:t.pin.frame,value:t.pin.value};
    }
    return b.evidence={tracks:new Map(b.tracks),pairs};
  }
  function choose(t,coVisible,mode){
    if(t.issue||t.changed||t.rivals.length||t.objection)return '';
    const {score,aligned,balanced,duplicates,joint,small,large,data,physics,sync}=t;
    if(t.travel)return B.criteria.transfer(t,mode);
    if(sync.conflict)return '';
    if(t.strong)return 'strong';
    const endorsed=t.endorsed;
    const ordinary=coVisible&&aligned&&(endorsed?score>=overlapFloor:score>=MIN_REID&&joint>=20&&(balanced||duplicates.length));
    if(ordinary&&!t.encounter)return 'overlap';
    // New evidence may only reinforce the original reciprocal winner. Restrict
    // extensions when the second encoder or the runner-up explicitly contradicts it.
    const real=Number.isFinite;
    const separated=data&&real(data.margin)&&real(data.visual)&&data.margin>=.04&&data.visual>=.55;
    const twin=duplicates.some(c=>c.coherent);
    const closeTwin=twin&&real(data?.margin)&&data.margin>=-closeGap&&real(data?.visual)&&data.visual>=.70;
    const extended=B.criteria.synchronised(t,mode);
    if(extended)return extended;
    if(data&&(!real(data.rank_margin)||data.rank_margin<=0||(!endorsed&&!separated&&!closeTwin)))return '';
    if(!aligned||t.encounter||sync.conflict)return '';
    if(coVisible&&twin&&sync.shortRun&&sync.moving&&joint>=.9*small&&score>=.88)
      return 'duplicate';
    if(!sync.continuous)return '';
    if(mode==='overlap'&&physics.ground&&separated&&score>=.82&&joint>=15)return 'ground';
    if(!coVisible||score<.85)return '';
    // Uncalibrated footage needs independent time anchors and sustained motion.
    // Never use raw differences between the two pixel coordinate systems.
    if(!sync.moving)return '';
    // A long shared observation can also span a change of person.
    // Motion alone must not override a missing recommendation.
    if(joint>=20&&endorsed)return 'motion';
    if(score>=.90&&joint>=50&&joint>=.90*small&&joint>=.20*large)return 'partial';
    return '';
  }
  function explanation(t,kind,near){
    const {travel,routeHint:h,joint,score,sync,physics:p}=t;
    const s=score.toFixed(4);
    const why={strong:'两个检索方向均推荐',overlap:'有多组配对支持时间对齐',motion:'两路持续观测到移动，另有多组配对支持时间对齐',
      passage:'离开和进入的运动方向符合近处通行，间隔与其他轨迹相近，两项外观特征均支持',
      partial:'短轨迹绝大多数时刻在另一路也有观测',ground:'标定后的地面位置、运动方向和速度相符',
      duplicate:'同镜短框与主轨迹持续重叠、移动一致',transit:'标定后的通行时间和行进方向相符'};
    const gap=travel?travel.label+' 相隔 '+travel.gap.toFixed(1)+' 秒。':'';
    if(kind)return '双向首选一致，外观相似度 '+s+'。'+why[kind]+(joint?'，共同实测 '+joint+' 帧。':'。')+gap+'可直接跟随，误配时可排除或改配。';
    if(t.issue)return t.issue;
    if(t.changed)return '启用步态调整后首选发生变化，请检查两路画面。';
    if(t.objection)return t.objection;
    if(near.length)return near.some(c=>c.fragment)?'另一条同镜轨迹可能是中断后的延续，请核对交接处。':'双向首选一致，还有外观分数接近或更高的轨迹。';
    if(t.rivals.length)return '原来有接近的候选，需核对后再关联。';
    if(travel){
      const why=h?.deviates||t.interval&&!t.interval.compatible?'通行间隔明显偏离相似路线。':
        t.interval?.compatible?'通行时间相近，但外观或领先幅度不足。':
        p.detail?'通行或外观证据不足。':t.doorway?'相似路线的参照不足。':'进出画面的运动或时间证据不足。';
      return gap+why+'请核对离开和进入画面时的行人。';
    }
    if(t.encounter)return '轨迹首尾与另一组候选 '+t.encounter.replace(',',' ↔ ')+' 明显重叠，请检查遮挡前后是否换人。';
    if(sync.conflict)return '一路几乎静止，另一路持续移动，请核对是否同一人。';
    if(Number.isFinite(t.data?.margin)&&t.data.margin<.04)return '互为首选，但基础分与其他候选接近或更低，请核对外观。';
    if(!t.aligned&&joint)return '两路只共同观测到 '+joint+' 帧，单靠这段画面难以判断整条轨迹。';
    if(!t.endorsed)return '双向首选一致，其他证据不足。请核对两路画面。';
    return '双向首选一致，外观相似度或共同观测未达到自动匹配要求。';
  }
  function decisions(b){
    if(b.queue)return b.queue;
    const occupied=new Set(),byId=new Map(),touched=new Set(),groups=b.groups();
    const good=groups.filter(g=>!g.tips.length),disputes=groups.filter(g=>g.tips.length);
    for(const key of b.votes.keys())for(const id of key.split(','))touched.add(id);
    for(const g of groups){
      for(const id of g.ids)occupied.add(id);
      for(const key of g.pairs){
        const ids=key.split(',');
        for(const id of ids)if(!byId.has(id))byId.set(id,{
          id,peer:ids.find(x=>x!==id),key,kind:g.tips.length?'conflict':'confirmed',
          reason:g.tips.length?g.tips.join('，'):'已由人工确认，可以双镜跟随。'
        });
      }
    }
    // Accept only reciprocal ORIGINAL bests. Removing a rival, vetoing a match
    // or selecting a fallback may never promote a weaker edge automatically.
    const original=new Map(b.proposals.map(r=>[r.query,r])),autoEdges=new Map(),held=new Map(),alternates=new Map();
    const {pairs}=evidence(b,original);
    const available=t=>!occupied.has(t.id)&&!occupied.has(t.peer)&&!b.votes.has(t.key);
    const refs=[...pairs.values()].filter(t=>t.strong&&t.aligned&&
      (available(t)||good.some(g=>g.pairs.includes(t.key))));
    const coVisible=['auto','overlap','selfmap','epipolar'].includes(b.mode)&&refs.length>=2;
    for(const t of pairs.values()){
      if(!available(t))continue;
      const {key,score,joint,issue,changed,endorsed,strong,rivals,duplicates}=t;
      const near=rivals.filter(available),sameView=duplicates.filter(available);
      // No promotion after a veto: eligibility uses all original rivals,
      // even if the operator subsequently excludes one of them.
      const channel=choose(t,coVisible,b.mode);
      const why=explanation(t,channel,near);
      const info={...t,rivals:near,duplicates:sameView,why,channel};
      held.set(key,info);
      if(channel)autoEdges.set(key,'same');
      for(const alt of [...near,...sameView])alternates.set(alt.id,{...alt,duplicate:sameView.includes(alt),main:key});
    }
    const automatic=B.assembleJourneys(autoEdges,b.tracks,b.rate).filter(g=>!g.tips.length)
      .map(g=>({...g,automatic:true}));
    for(const g of automatic)for(const id of g.ids){
      const row=original.get(id),info=held.get(g.pairs[0]);
      occupied.add(id);
      byId.set(id,{id,peer:row.display,row,key:g.pairs[0],kind:'auto',short:'自动匹配',mutual:true,
        reason:info.why});
    }
    const matched=[...automatic,...good],groupBy=new Map(matched.flatMap(g=>g.ids.map(id=>[id,g])));
    const pending=[];
    for(const r of b.proposals){
      const id=r.query;
      if(occupied.has(id)||!b.tracks.has(id))continue;
      if(groupBy.get(r.display)?.automatic){
        const alt=alternates.get(id);
        if(alt?.duplicate&&alt.peer===r.display&&!b.votes.has(alt.key)){
          byId.set(id,{id,peer:r.display,row:r,key:alt.key,kind:'weak',short:'疑似同镜重框',
            reason:id+' 与 '+alt.primary+' 的框持续重叠。'+alt.primary+' 已匹配 '+r.display+'，当前只预览，不重复成组。'});
        }
        continue;
      }
      // Never resurrect a rejection, treat "not sure" as settled for reminders,
      // and do not silently steal the other side of an existing human match.
      const peer=[r.display,...B.candidates(r)].find(a=>a&&b.valid.has(B.pair(id,a))
        &&!occupied.has(a)&&!b.votes.has(B.pair(id,a)));
      if(!peer)continue;
      const entry={id,peer,row:r,key:B.pair(id,peer),fallback:peer!==r.display};
      byId.set(id,entry);pending.push(entry);
    }
    // Only actionable doubts enter the queue. Weak one-way links remain
    // available on demand, never in active groups or exported trajectories.
    for(const item of pending){
      const {id,peer,row:r,fallback}=item,rev=byId.get(peer);
      const mutual=rev?.peer===id,info=held.get(item.key),alt=alternates.get(id);
      const redirected=fallback||(mutual&&rev.fallback);
      // In compare mode gait is diagnostic only. A different hypothetical
      // first choice neither changes the actual pairing nor raises an alert.
      const doubt=!!info||redirected||(!alt&&(r.recommended||r.reid_similarity>=MIN_REID));
      item.kind=!doubt?'weak':info?.endorsed&&!info.changed&&!info.rivals.length&&!info.objection&&!info.issue&&!info.encounter?'suggest':'risk';
      item.reason=info?.why||(redirected?'原配对已处理，当前仅预览备选。':
        rev?'反查 '+peer+' 指向 '+rev.peer+'，本对只有单向支持。':'另一方向没有可用建议。');
      item.short=redirected?'查看备选':info?.issue?'核对单镜轨迹':info?.changed?'排序已调整':
        info?.objection?'核对时空关系':info?.rivals.some(v=>v.fragment)?'疑似同镜断轨':
        info?.rivals.length?'另有相近候选':info?.encounter?'核对遮挡片段':info?.travel?'核对跨镜通行':info?'双向首选 · 待核对':!doubt?'单向候选':'反查结果不一致';
      item.mutual=mutual;item.crowded=!!info?.rivals.length;item.issue=!!info?.issue;
      item.focus=doubt&&!!(redirected||info?.endorsed||(info&&info.score>=.85&&(info.pin||info.aligned||info.rivals.length||info.objection)));
      item.frames=b.tracks.get(id).points.reduce((n,p)=>n+(!p[5]?1:0),0);
    }
    const order=(a,c)=>Number(c.focus)-Number(a.focus)||Number(c.mutual)-Number(a.mutual)||Number(a.fallback)-Number(c.fallback)
      ||Number(c.row.recommended)-Number(a.row.recommended)||Number(a.issue)-Number(c.issue)
      ||c.row.reid_similarity-a.row.reid_similarity||a.id.localeCompare(c.id);
    const unique=(kind,order)=>{
      const seen=new Set();
      return pending.filter(x=>x.kind===kind).sort(order).filter(x=>{
        if(seen.has(x.key))return false;
        seen.add(x.key);return true;
      });
    };
    const risk=unique('risk',order),suggest=unique('suggest',order);
    const review=[...risk,...suggest].sort(order),priority=new Map(review.map((x,i)=>[x.id,i]));
    const focus=review.filter(x=>x.focus);
    return b.queue={byId,occupied,touched,good,disputes,risk,suggest,priority,automatic,matched,groupBy,review,focus,held,alternates};
  }
  function player(d){
    const m=d.b101.meta,b=B.book(d),q=decisions(b),area=document.querySelector('#tab-sync .links');
    if(!area)return;
    // Show active results first and leave space for actionable doubts. Never
    // fill the whole replay panel with repeated diagnostic categories.
    const shown=q.matched.slice(0,Math.max(2,4-q.review.length));
    const visible=[];
    const choices=q.focus.length?q.focus:q.review;
    for(const c of [...choices.filter((x,i,all)=>all.findIndex(y=>y.short===x.short)===i),...choices,...q.review]){
      if(visible.length+shown.length>=4)break;
      if(!visible.includes(c))visible.push(c);
    }
    const active=shown.map(g=>{
      const [id,peer]=g.pairs[0].split(',');
      return `<button class="b-pair" data-kind="${g.automatic?'auto':'confirmed'}" data-action="b101Group" data-group="${esc(g.label)}" data-pair="${esc(g.pairs[0])}" title="直接双镜跟随"><span><b>${esc(id)} ↔ ${esc(peer)}</b><small>${g.automatic?'自动匹配':'人工确认'} · ${esc(g.label)}</small></span>${icon('track',16)}</button>`;
    }).join('');
    const filter=(name,items,title)=>items.length?btn(title+' '+items.length,'b101Query','compact b-status b-'+name,'',
      `data-query="${esc(items[0].id)}" data-other="${esc(items[0].peer)}" data-filter="${name}"`):'';
    const first=q.review[0];
    const both=new Set([...b.tracks.values()].map(t=>t.side)).size===2;
    const fallback=both?'暂无待核对的模型配对，可从全部轨迹手动选择。':'至少一路未找到行人轨迹，请检查输入画面。';
    const kpi=document.querySelector('#tab-sync .metrics');
    if(kpi)kpi.outerHTML=B.stats(d);
    area.innerHTML=`<div class="section-head b-queue-head"><div class="row"><h2>跨镜匹配</h2>
        ${filter('auto',q.automatic.map(g=>q.byId.get(g.ids[0])),'自动匹配')}
        ${q.good.length?btn('人工确认 '+q.good.length,'b101Query','compact b-status b-auto','','data-query="'+esc(q.good[0].ids[0])+'" data-filter="confirmed"'):''}
        ${filter('review',q.review,'待核对')}
        ${q.disputes.length?tag('配对冲突 '+q.disputes.length+' 组','amber'):''}</div>
      <div class="row"><span class="dim b-link-tip">点任一画面的人框，联动另一机位</span>
      <button class="plain" data-action="b101Query" data-filter="" data-query="${esc(first?.id||'')}" data-other="${esc(first?.peer||'')}">全部轨迹 ${icon('right',15)}</button></div></div>
      <div class="b-pairs${shown.length?' b-has-groups':''}">${active}${visible.map(c=>`<button class="b-pair" data-kind="${c.kind}" data-action="b101Query" data-query="${esc(c.id)}" data-other="${esc(c.peer)}" title="${esc(c.reason)}"><span><b>${esc(c.id)} ${c.mutual?'↔':'→'} ${esc(c.peer)}</b><small>${esc(c.short)}</small></span>${icon('right',16)}</button>`).join('')}${!active&&!visible.length?`<p class="dim b-queue-empty">${fallback}</p>`:''}</div>`;
    if(q.matched.length>shown.length||q.disputes.length)area.insertAdjacentHTML('beforeend',`<div class="row b-confirmed">${q.matched.slice(shown.length,6).map(g=>B.followButton(g,(g.automatic?'自动 ':'人工 ')+g.label)).join('')}
      ${q.matched.length>6?btn('查看全部 '+q.matched.length+' 组','b101Query','compact','','data-filter="matched" data-query="'+esc(q.matched[0].ids[0])+'"'):''}
      ${q.disputes.map(g=>{const [id,peer]=g.pairs[0].split(',');return btn('排查 '+id+' ↔ '+peer,'b101Query','compact b-risk','','data-query="'+esc(id)+'" data-other="'+esc(peer)+'"')}).join('')}</div>`);
    const meta=document.querySelector('#tab-sync .meta-row');
    if(meta)meta.innerHTML=`${icon('shield',15)} ${esc(B.detector[m.detector])} · ${d.summary.settings.privacy==='tracks'?'仅显示轨迹':'已遮挡跟踪框上部，仍可能漏检'} · 相同 G 编号表示跨镜匹配，自动结果可纠错 · 估算框不计入跨镜轨迹<span id="overview-run-tag" data-run="${esc(d.run_id)}">${esc(d.run_id)}</span>`;
  }
  Object.assign(B,{decisions,player});
})();
