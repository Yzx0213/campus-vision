'use strict';
(() => {
  const C=window.Campus,B=C.b101,{$,state:s,esc,btn,icon,n,actions}=C;
  // Only human decisions are committed. Automatic matches are recomputed on change.
  function commit(b,next){
    const changes=[];
    for(const k of new Set([...b.votes.keys(),...next.keys()])){
      const from=b.votes.get(k),to=next.get(k);
      if(from===to)continue;
      if(!b.valid.has(k)||(to!==undefined&&!Object.hasOwn(B.labels,to)))throw Error('配对不属于本次分析。');
      changes.push([k,from,to]);
    }
    if(!changes.length)return false;
    b.history.push(changes);
    if(b.history.length>50)b.history.shift();
    for(const [k,,v] of changes)v===undefined?b.votes.delete(k):b.votes.set(k,v);
    B.save(b);return true;
  }
  function undo(b){
    const changes=b.history.pop();
    if(!changes)return false;
    for(const [k,v] of changes)v===undefined?b.votes.delete(k):b.votes.set(k,v);
    B.save(b);return true;
  }
  function links(b,id){
    const keys=[];
    for(const [key,v] of b.votes)if(v==='same'&&key.split(',').includes(id))keys.push(key);
    return keys;
  }
  function resolve(b,id){
    const good=b.groups().filter(g=>!g.tips.length&&g.ids.includes(id));
    return good.flatMap(g=>g.pairs.filter(k=>k.split(',').includes(id)).map(k=>k.split(',').find(t=>t!==id)));
  }
  function targetFor(b,row){
    const q=B.decisions(b),next=q.byId.get(row.query)?.peer;
    if(next)return next;
    const opposite=[...b.tracks.keys()].filter(id=>id[0]!==row.query[0]);
    // A task with no model proposal still allows manual selection. If all pairs
    // have been reviewed, show the first reviewed record as history only.
    return opposite.find(id=>!q.occupied.has(id)&&!b.votes.has(B.pair(row.query,id)))||opposite[0];
  }
  function option(t,m,compact=false){
    const first=t.points.find(p=>!p[5]),last=t.points.findLast(p=>!p[5]);
    const info=first?n(first[0],1)+'–'+n(last[0],1)+' s':'缺少实测帧';
    const detail=esc(t.id)+'　'+info+(m?'　'+esc(m):'');
    return `<option value="${esc(t.id)}" title="${detail}">${compact?esc(t.id):detail}</option>`;
  }
  const title=key=>key.replace(',',' ↔ ');
  const groupFor=(b,key)=>B.decisions(b).matched.find(g=>g.pairs.includes(key));
  function judge(d,id,other,decision,onDone){
    if(!C.valid()||s.detail!==d)return;
    C.pause();B.stop(false);
    const b=B.book(d),k=B.pair(id,other);
    if(!b.valid.has(k))return C.alert('请各选择一个机位的轨迹。');
    const next=new Map(b.votes);
    decision?next.set(k,decision):next.delete(k);
    function apply(map,text){
      if(!C.valid()||d!==s.detail)return;
      const changed=commit(b,map);
      onDone?.(!b.local?'当前浏览器无法保存，请及时导出复核表。':changed?text:'本对判断未改变。');
    }
    const summary=title(k)+' · '+(decision?B.labels[decision]:'已清除本对判断');
    if(decision!=='same'||b.votes.get(k)==='same'){apply(next,summary);return}
    if([id,other].some(id=>!b.tracks.get(id).points.some(p=>!p[5]))){
      C.alert('其中一条轨迹没有实测点，不能确认同一人。');return;
    }
    const old=[...new Set([...links(b,id),...links(b,other)])];
    if(!old.length){apply(next,summary);return}
    // A collision never silently invalidates an existing journey.
    const proposed=B.assembleJourneys(next,b.tracks,d.b101.meta.sample_rate).find(g=>g.pairs.includes(k));
    const replace=new Map(next);
    for(const item of old)replace.delete(item);
    const clash=proposed.tips.length>0;
    C.modal(clash?'请核对重叠轨迹':'已有人工配对',`<section class="stack b-change">
      <div><small>现有人工配对</small><p>${old.map(key=>esc(title(key))).join('、')}</p></div>
      <div><small>本次要确认</small><p>${esc(title(k))}</p></div>
      <p class="dim">${clash?esc(proposed.tips.join('，'))+'。无法将它们合入同一组。':'如果是同一人先后出现的不同片段，可以保留原配对。'}点击「替换原配对」会清除上面列出的原配对，随后可撤销整次更改。</p>
      <div class="row"><button data-action="close">取消</button>${clash?'':'<button id="b-keep">合并为一组</button>'}<button class="primary" id="b-replace">替换原配对</button></div></section>`);
    $('b-replace').onclick=()=>{$('modal').close();apply(replace,summary+'，已替换原配对。')};
    if($('b-keep'))$('b-keep').onclick=()=>{$('modal').close();apply(next,summary)};
  }

  let selection=null;
  const picking=()=>!!selection&&s.tab==='sync'&&s.detail===selection.d;
  function markBoxes(root){
    if(!picking())return;
    const {ids,suggested}=selection;
    for(const el of root.querySelectorAll('.person-hit')){
      const id=el.dataset.person;
      el.classList.toggle('fix-picked',ids.includes(id));
      el.classList.toggle('fix-hint',id===suggested&&!ids.includes(id));
      el.title=el.getAttribute('aria-label').replace('点击联动另一机位','选中此轨迹');
      el.setAttribute('aria-label',el.title);
      el.setAttribute('aria-pressed',String(ids.includes(id)));
    }
  }
  function finishPick(){
    if(!selection)return;
    selection=null;
    $('b-pickbar')?.remove();
    $('b-pick-toggle')?.setAttribute('aria-pressed','false');
    $('player')?.classList.remove('correcting');
    for(const el of document.querySelectorAll('#player .person-hit')){
      el.classList.remove('fix-picked','fix-hint');el.removeAttribute('aria-pressed');
      el.title=el.getAttribute('aria-label').replace('选中此轨迹','点击联动另一机位');
      el.setAttribute('aria-label',el.title);
    }
  }
  function pickId(id){
    if(!picking())return;
    C.pause();
    if($('modal').open)$('modal').close();
    const t=B.book(selection.d).tracks.get(id);
    if(!t)return;
    selection.ids[t.side]=selection.ids[t.side]===id?'':id;
    if(!selection.anchor||!selection.ids.includes(selection.anchor))selection.anchor=selection.ids.find(Boolean)||'';
    paint();
  }
  function beginPick(id,other=''){
    const d=s.detail;
    if(!d?.b101||!C.valid())return;
    B.finishRepair?.();
    if(!id&&picking()){finishPick();return}
    B.stop();C.pause();C.alert();
    const fromCompare=s.tab==='matches';
    if(s.tab!=='sync')C.tab('sync');
    if(!$('player'))return;
    actions.followLeave();
    const b=B.book(d),ids=['',''];
    for(const k of [id,other])if(b.tracks.has(k))ids[b.tracks.get(k).side]=k;
    selection={d,ids,anchor:ids.includes(id)?id:'',suggested:''};
    $('player').classList.add('correcting');
    $('b-pick-toggle')?.setAttribute('aria-pressed','true');
    if(!$('b-pickbar'))$('sync-cams-grid').insertAdjacentHTML('afterend','<div id="b-pickbar" aria-label="画面纠错"></div>');
    if(fromCompare&&b.tracks.has(id)){
      const frame=p=>Math.round(p[0]*d.b101.meta.sample_rate);
      const source=b.tracks.get(id).points.filter(p=>!p[5]);
      const peer=new Set((b.tracks.get(other)?.points||[]).filter(p=>!p[5]).map(frame));
      const point=source.find(p=>peer.has(frame(p)))||source[0];
      if(point)C.jump('cam_'+id[0],frame(point));
    }
    paint();
    $('player').scrollIntoView({block:'nearest'});
  }
  function paint(message=''){
    if(!picking())return;
    const {ids,d,anchor}=selection,bar=$('b-pickbar'),b=B.book(d);
    const done=ids.every(Boolean),other=ids.find(id=>id&&id!==anchor);
    const choice=B.decisions(b).byId.get(anchor);
    const hint=choice?.kind==='conflict'?'':choice?.peer||'';
    const hintLabel=choice?.kind==='auto'?'自动匹配':choice?.kind==='confirmed'?'人工确认':choice?.kind==='weak'?choice.short:choice?.fallback?'查看备选':'待核对';
    const key=done?B.pair(...ids):'',vote=b.votes.get(key),group=groupFor(b,key);
    selection.suggested=done?'':hint;
    const text=done?(vote?B.labels[vote]:hint===other?(choice.reason||'请核对两路画面'):'手动选择，待确认'):
      anchor?(choice?.reason||'可拖动时间轴，在另一路点选行人。'):'在两路画面各点一个框，或从列表选取。';
    const selector=side=>{
      const letter=side?'B':'A';
      const list=[...b.tracks.values()].filter(t=>t.side===side);
      return `<label><span>摄像头 ${letter}</span><select data-fix-side="${side}" aria-label="选择摄像头 ${letter} 的轨迹">
        <option value="">选择轨迹</option>${list.map(t=>option(t,t.id===hint?hintLabel:'',true)).join('')}</select></label>`;
    };
    const active=k=>vote===k?'true':'false';
    bar.innerHTML=`<div class="b-fixline"><div class="row b-fixleft">${icon('review',16)}<b>画面纠错</b>${selector(0)}<span>↔</span>${selector(1)}</div>
       <div class="row b-fixtools">
       ${!done&&hint?`<button id="b-suggest">${hintLabel} ${esc(hint)}</button>`:''}
       ${anchor?`<button data-action="b101Query" data-query="${esc(anchor)}" data-other="${esc(other)}">双镜对比</button>`:''}
       ${done?`<button class="b-agree" data-judge="same" aria-pressed="${active('same')}">同一人</button>
       <button data-judge="different" aria-pressed="${active('different')}">不同人</button><button data-judge="uncertain" aria-pressed="${active('uncertain')}">不确定</button>`:''}
       ${group?`<button data-action="b101Group" data-group="${esc(group.label)}" data-pair="${esc(key)}">双镜跟随</button>`:''}
       <button id="b-pick-exit" title="退出画面纠错（Esc）">${icon('close',14)} 退出</button></div></div>
       <div class="b-fixline"><span class="b-fixmessage" role="status">${esc(message||text)}${!b.local?' · 请导出表格保存记录':''}</span>
       <div class="row"><button id="b-reset" ${!anchor?'disabled':''}>清空选择</button><button id="b-back" ${b.history.length?'':'disabled'}>撤销上一步</button></div></div>`;
    markBoxes($('player'));
    for(const el of bar.querySelectorAll('select')){
      const i=+el.dataset.fixSide;el.value=ids[i];
      el.onchange=()=>{
        C.pause();ids[i]=el.value;
        if(!anchor||!ids.includes(anchor))selection.anchor=ids.find(Boolean)||'';
        const point=b.tracks.get(el.value)?.points.find(p=>!p[5]);
        if(point)C.jump('cam_'+el.value[0],Math.round(point[0]*d.b101.meta.sample_rate));
        paint();
      };
    }
    const refresh=msg=>{if(!picking())return;B.player(d);for(const cam of Object.values(d.cameras)){
      const frame=$('frame-'+cam.camera_id);
      if(frame?.dataset.frame)C.followUI.decorate(frame,d,cam,+frame.dataset.frame,null,s.mode);
    }paint(msg)};
    if($('b-suggest'))$('b-suggest').onclick=()=>{
      const point=b.tracks.get(hint)?.points.find(p=>!p[5]);
      pickId(hint);
      if(point&&!document.querySelector('.person-hit[data-person="'+hint+'"]'))C.jump('cam_'+hint[0],Math.round(point[0]*d.b101.meta.sample_rate));
    };
    $('b-pick-exit').onclick=finishPick;
    $('b-reset').onclick=()=>{selection.ids=['',''];selection.anchor='';paint()};
    $('b-back').onclick=()=>{if(undo(b))refresh('已撤销上一步。')};
    for(const el of bar.querySelectorAll('[data-judge]'))el.onclick=()=>judge(d,ids[0],ids[1],el.dataset.judge,refresh);
  }
  actions.b101Pick=el=>beginPick(el.dataset.anchor,el.dataset.other);
  Object.assign(B,{commit,undo,judge,resolve,targetFor,option,groupFor,picking,markBoxes,finishPick,pickId,beginPick});
})();
