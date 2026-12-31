'use strict';
/* A camera colour always refers to the same stream within the current task.
   Anonymous ID dots use the separate colours supplied by the tracking result. */
(() => {
  const C=window.Campus, {$,esc,state:s,n,time,icon,btn,camLabel,camName}=C;
  const palette=['#61e3c2','#a99cff','#f7b557','#77c9ff','#f497aa'];
  const camColor=id=>palette[Math.max(0,Object.keys(s.detail.cameras).indexOf(id))%palette.length];
  const pct=(num,total)=>Math.min(100,Math.max(0,100*num/Math.max(total,.000001)));
  function dataSeries(d,streams,getTimes){
    return streams.map(c=>{
      const id=c.camera_id;
      const data=d.occupancy_timeseries?.cameras?.[id]||[];
      return {id,ts:getTimes(c),data:d.b101?C.b101?.repairTimeline?.(d,id,data)||data:data};
    });
  }
  function at(row,t){
    return row.data[C.findNearestFrameByTime(row.ts,t)];
  }
  function areaChart(rows,ref){
    const count=ref.length;
    if(count<2)return '';
    const series=rows.filter(r=>r.data.length);
    let max=1;
    for(const r of series)for(const v of r.data)if(v>max)max=v;
    // Step plots share a count scale. Sample at most one point per screen column.
    const columns=Math.min(count-1,1600);
    let paths='';
    for(const row of series){
      let line='',old;
      for(let i=0;i<=columns;i++){
        const v=at(row,ref[Math.round(i*(count-1)/columns)]);
        if(!Number.isFinite(v)){line='';break}
        const x=n(1000*i/columns,2),y=n(23-20*v/max,2);
        if(!i)line='M0 '+y;
        else if(v!==old)line+='H'+x+'V'+y;
        old=v;
      }
      if(line){
        line+='H1000';
        paths+=`<g style="color:${camColor(row.id)}"><path d="${line}V25H0Z" fill="currentColor" opacity=".13"/>
          <path d="${line}" vector-effect="non-scaling-stroke" stroke-width="1.45" fill="none" stroke="currentColor"/></g>`;
      }
    }
    return paths?`<svg aria-hidden="true" viewBox="0 0 1000 26" preserveAspectRatio="none">${paths}</svg>`:'';
  }
  function controls(rows,ref,mode){
    const ok=ref.length>0,off=ok?'':' disabled';
    const plot=areaChart(rows,ref);
    return `<div class="deck">
      <div class="scrub-row">${plot?'<span class="scrub-label">'+icon('activity',15)+(s.detail?.b101?'画面人数':'在场人数')+'</span>':''}
      <div class="scrub${plot?'':' no-plot'}">
        <div class="plot">${plot}<i></i></div>
        <input type="range" id="timeline-slider" aria-label="同步回放时间轴" min="0" max="${Math.max(0,ref.length-1)}" step="1" value="${s.frame}"${off}>
        <output id="hover-clock" aria-hidden="true" hidden></output>
      </div></div>
      <div class="controls">
        <div class="transport">
          <button class="mini" id="step-prev-btn" data-action="prev" aria-label="上一帧" title="上一帧 (←)"${off}>${icon('prev')}</button>
          <button class="primary" data-action="play" id="play-toggle-btn" aria-label="播放"${off}>${icon('play',19)}</button>
          <button class="mini" id="step-next-btn" data-action="next" aria-label="下一帧" title="下一帧 (→)"${off}>${icon('next')}</button>
        </div>
        <div class="timebar"><strong class="mono" id="frame-readout">--:--.-</strong>
          <span class="mono">/ ${ok?time(ref.at(-1)):'--:--.-'}</span></div>
        <span id="frame-index" class="dim" title="按参考机位从第 0 帧计数，末帧编号等于总帧数减一"></span><span id="sync-status-pill"></span>
        <div class="seg" id="mode-switch">${mode}</div>
        <select id="speed-select" aria-label="回放速度"${off}>${[0.25,0.5,1,1.5,2].map(x=>`<option value="${x}"${s.speed===x?' selected':''}>${x}×</option>`).join('')}</select>
        <button type="button" class="mini" id="focus-btn" data-action="focus" aria-pressed="false" aria-label="专注回放" title="专注回放 (F)"${off}>${icon('focus',19)}</button>
      </div>
    </div><div id="retry" hidden></div>`;
  }
  function bind(rows,ref,seek,pause){
    bindDetails();
    const slider=$('timeline-slider'),hover=$('hover-clock');
    if(!ref.length)return;
    slider.oninput=e=>{pause();seek(+e.target.value)};
    // The range keeps focus after a drag, so global playback shortcuts skip it.
    slider.onkeydown=e=>{
      if(e.key!==' '||e.altKey||e.ctrlKey||e.metaKey)return;
      e.preventDefault();
      if(!e.repeat)C.actions.play();
    };
    slider.onpointermove=e=>{
      const r=slider.getBoundingClientRect(),ratio=Math.max(0,Math.min(1,(e.clientX-r.left-6)/(r.width-12)));
      const t=ref[Math.round(ratio*(ref.length-1))];
      hover.textContent=time(t)+'　'+rows.map(row=>camName(row.id)+' '+(at(row,t)??'—')+' 人').join(' · ');
      hover.hidden=false;
      const x=Math.max(0,Math.min(r.width-hover.offsetWidth,ratio*r.width-hover.offsetWidth/2));
      hover.style.left=x+'px';
    };
    slider.onpointerleave=slider.onpointercancel=()=>{hover.hidden=true};
    slider.onpointerup=()=>{hover.hidden=true};
  }
  function update(f,t,ref){
    const slider=$('timeline-slider');
    slider.value=f;
    slider.setAttribute('aria-valuetext',time(t)+'，第 '+f+' 帧');
    $('player').style.setProperty('--played',pct(f,ref.length-1)+'%');
    const pills=$('jump-pills');
    if(pills)pills.style.setProperty('--pos',pct(t,+pills.dataset.duration)+'%');
  }
  function legend(d,hasRef){
    if(!d.links.length)return '';
    const used=new Set(d.links.slice(0,3).flatMap(l=>[l.src_cam,l.dst_cam]));
    const keys=Object.keys(d.cameras).filter(id=>used.has(id)).map(id=>
      `<span class="key-camera"><i style="--co:${camColor(id)}"></i>${esc(camName(id))}</span>`).join('');
    return `<div class="track-key" role="group" aria-label="轨迹图例">
      <div class="key-cameras">${keys}<small>长按色条查看详情</small></div>
      <div class="key-symbols">
      <span class="key-person" title="圆点对应行人编号，颜色可能重复"><i></i>行人编号</span>
      <span class="key-gap" hidden><i></i>记录空档</span>
      ${hasRef?'<span class="key-now"><i></i>播放位置</span>':''}
      </div>
    </div>`;
  }
  function exactTime(t){
    if(!Number.isFinite(t))return '—';
    const ms=Math.max(0,Math.round(t*1000));
    return C.pad(Math.floor(ms/60000))+':'+C.pad(Math.floor(ms/1000)%60)+'.'+String(ms%1000).padStart(3,'0');
  }
  function seconds(t){
    return t==null?'—':n(t,3).replace(/0+$/,'').replace(/\.$/,'')+' 秒';
  }
  function tipMarkup(id,track,info){
    const {first,last,gaps,span,missing,recorded}=info;
    const name=camName(id),number=C.camNo(id);
    const camera=/^\d+$/.test(number)?number+' 号机位':'摄像头';
    const subtitle=camera+' · '+track.replaceAll(' + ','、');
    const period=gaps.length||recorded==null?'首尾跨度':'持续时长';
    const extra=gaps.length?`<div class="tip-duration"><span>累计记录时长</span><b>${seconds(recorded)}</b></div>
      <div class="tip-gap"><i></i>已扣除 ${gaps.length} 处记录空档，共 ${seconds(missing)}</div>`:'';
    return `<div class="tip-head"><strong><i style="--co:${camColor(id)}"></i>${esc(name)}</strong><span>${esc(subtitle)}</span></div>
      <div class="tip-times"><div>首次出现<b>${exactTime(first)}</b></div>${icon('arrow',15)}<div>最后出现<b>${exactTime(last)}</b></div></div>
      <div class="tip-duration"><span>${period}</span><b>${seconds(span)}</b></div>${extra}`;
  }
  // A single floating detail card lives outside the size container. Both the time
  // label and the bar open it, so even very short observations are easy to inspect.
  let unbindDetails;
  function clean(){unbindDetails?.();unbindDetails=null}
  function bindDetails(){
    clean();
    const host=$('jump-pills'),tip=$('track-tip');
    if(!host||!tip)return;
    const buttons=host.querySelectorAll('[data-visit]');
    if(!buttons.length)return;
    const gapKey=document.querySelector('.track-key .key-gap');
    if(gapKey)gapKey.hidden=!host.querySelector('.record-gap');
    const events=new AbortController(),options={signal:events.signal};
    let active=null,hold=null,held=null;
    function clearHold(){clearTimeout(hold);hold=null}
    function hide(){
      clearHold();
      active?.removeAttribute('aria-describedby');
      active?.removeAttribute('data-showing');
      active=null;held=null;tip.hidden=true;
    }
    unbindDetails=()=>{hide();events.abort();tip.replaceChildren()};
    function show(el){
      const source=$(el.dataset.visit);
      if(!source||!el.isConnected||$('modal').open)return;
      hide();active=el;
      tip.replaceChildren(source.content.cloneNode(true));
      tip.hidden=false;
      el.setAttribute('aria-describedby',tip.id);
      el.dataset.showing='true';
      position();
    }
    function position(){
      if(!active)return;
      const r=active.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
      if(!r.width||r.bottom<0||r.top>innerHeight){hide();return}
      const pad=8,cx=r.left+r.width/2;
      const left=Math.max(pad,Math.min(cx-w/2,document.documentElement.clientWidth-w-pad));
      const above=r.top>=h+16||r.top>innerHeight-r.bottom;
      const top=above?r.top-h-9:r.bottom+9;
      tip.style.left=left+'px';
      tip.style.top=Math.max(pad,Math.min(top,innerHeight-h-pad))+'px';
      tip.style.setProperty('--tip-x',Math.max(12,Math.min(w-12,cx-left))+'px');
      tip.dataset.side=above?'above':'below';
    }
    for(const el of buttons){
      el.addEventListener('pointerenter',e=>{if(e.pointerType!=='touch')show(el)},options);
      el.addEventListener('pointerleave',e=>{if(e.pointerType!=='touch'&&active===el)hide()},options);
      el.addEventListener('focus',()=>{if(el.matches(':focus-visible')&&!hold)show(el)},options);
      el.addEventListener('blur',()=>{if(active===el)hide()},options);
      // A short tap keeps the existing jump. A long press reads the details in place.
      el.addEventListener('pointerdown',e=>{
        if(e.pointerType!=='touch')return;
        hide();hold=setTimeout(()=>{show(el);held=el},390);
      },options);
      el.addEventListener('contextmenu',e=>{if(held===el||hold)e.preventDefault()},options);
      el.addEventListener('click',e=>{
        if(held===el&&e.detail){e.preventDefault();e.stopPropagation();held=null;return}
        hide();
      },options);
    }
    document.addEventListener('pointerdown',e=>{if(!active?.contains(e.target))hide()},{capture:true,...options});
    document.addEventListener('pointerup',clearHold,options);
    document.addEventListener('pointercancel',hide,options);
    document.addEventListener('keydown',e=>{if(e.key==='Escape'||e.key.toLowerCase()==='f'||((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'))hide()},options);
    window.addEventListener('blur',hide,options);
    document.addEventListener('visibilitychange',hide,options);
    window.addEventListener('resize',position,options);
    window.addEventListener('scroll',position,{capture:true,passive:true,...options});
  }
  function linkRow(d,l,i,duration,hasRef,idColor){
    const available=id=>Object.values(d.cameras[id]?.media||{}).some(Boolean);
    const both=available(l.src_cam)&&available(l.dst_cam);
    const span=key=>{
      const id=l[key+'_cam'],f=l[key+'_start_frame'],no=l[key+'_track_id'];
      const track=l[key+'_key'],meta=C.replay.meta(d,track)||{};
      const info=C.replay.intervalStats(d,track);
      const start=info.first??d.cameras[id]?.frame_timestamps_sec?.[f]??0;
      const end=info.last??start,begin=pct(start,duration),width=Math.max(0,pct(end,duration)-begin);
      const local=meta.label||'T'+no,label=camName(id)+' · '+local,visit='visit-'+i+'-'+key;
      const jump=available(id)?'data-action="jump"':'aria-disabled="true"';
      const hint=(available(id)?'定位':'查看')+' '+l.anon_id+' · '+label+'，'+time(start)+' 至 '+time(end);
      const attrs=`${jump} data-cam="${esc(id)}" data-f="${f}" data-visit="${visit}" aria-label="${esc(hint)}"`;
      const stripes=info.gaps.map(g=>`<em class="record-gap" aria-hidden="true"
        style="left:${pct(g.from-start,info.span)}%;width:${pct(g.to-g.from,info.span)}%"></em>`).join('');
      // Keep labels inside a solid portion of the bar, clear of the gap hatching.
      let left=start,best=start,length=0;
      for(const gap of [...info.gaps,{from:end}]){
        if(gap.from-left>length){best=left;length=gap.from-left}
        left=gap.to;
      }
      const caption=info.gaps.length
        ? `<span class="run-caption" style="left:${pct(best-start,info.span)}%;width:${pct(length,info.span)}%">${esc(camName(id))}<span class="run-number"> · ${esc(local)}</span></span>`
        : `<span>${esc(label)}</span>`;
      return {attrs,start,end,
        template:`<template id="${visit}">${tipMarkup(id,local,info)}</template>`,
        mark:`<button type="button" class="interval ${width<14||pct(length,duration)<10?'sliver':''}" ${attrs}
        style="--co:${camColor(id)};--start:${begin}%;--span:${width}%">${stripes}${caption}</button>`};
    };
    const a=span('src'),b=span('dst'),overlap=a.end>b.start&&b.end>a.start;
    return `<div class="linkline">
      <b class="anon"><i style="--id-color:${idColor}"></i>${esc(l.anon_id)}</b>
      <div class="route"><button ${a.attrs}>${esc(camName(l.src_cam))} <span class="mono">${time(a.start)}</span></button>
        ${icon(l.overlap?'cross':'arrow',16)}<button ${b.attrs}>${esc(camName(l.dst_cam))} <span class="mono">${time(b.start)}</span></button></div>
      <div class="lane${overlap?' dual':''}">${a.mark}${b.mark}${hasRef?'<i></i>':''}</div>
      <span class="similarity">余弦相似度 <b>${n(l.cosine_sim,4)}</b></span>
      ${btn('双镜对比','pair','compact','split',`data-i="${i}"`+(both?'':' disabled'))}
      ${a.template}${b.template}
    </div>`;
  }
  C.timeline={dataSeries,camColor,controls,bind,update,linkRow,legend,clean};
})();
