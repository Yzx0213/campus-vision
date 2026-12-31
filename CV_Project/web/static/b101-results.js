'use strict';
(() => {
  const C=window.Campus,B=C.b101,{$,state:s,esc,n,icon,btn,tag,renderers}=C;
  const classicStats=renderers.analytics,classicFiles=renderers.export;
  const filename=f=>esc(f.rel_path.split('/').at(-1));
  const records=(d,f)=>`<a class="file" href="${esc(f.url)}" download data-run="${esc(d.run_id)}">${icon('file',18)}<span>${esc(f.label)}<small>${filename(f)}</small></span><small>${f.size_kb>1024?n(f.size_kb/1024,1)+' MB':f.size_kb+' KB'}</small>${icon('down',16)}</a>`;
  function files(d){
    const b=B.book(d),q=B.decisions(b),good=q.matched,p=d.b101;
    const media=d.summary.settings.privacy==='tracks';
    $('content').innerHTML=`<div id="tab-export" class="stack">
      <div class="card export-head"><div><small class="dim">B10.1 · ${esc(d.run_id)}</small><h2 id="export-id" data-run="${esc(d.run_id)}">${esc(C.runName(d))}</h2>
        <p class="dim">原模型 ${p.tracks.length} 条单镜轨迹 · ${p.meta.paired_candidates} 对推荐 · 样本编号 ${esc(p.packet)}</p></div>
        <a class="primary" id="zip-download-btn" href="${esc(d.export_zip_url)}" data-run="${esc(d.run_id)}" download>${icon('down')}下载报告 ZIP</a></div>
      <section class="card" id="privacy-panel"><div class="section-head"><div class="row"><h2>本机复核与质量表</h2>${tag(b.votes.size+' 对已复核')+tag('自动匹配 '+q.automatic.length+' 组','good')+tag('人工确认 '+q.good.length+' 组','good')+ (q.disputes.length?tag('冲突组已排除','amber'):'')}</div>
        <button class="plain" data-tab="matches">继续复核 ${icon('right',15)}</button></div>
        <div class="row">${btn('复核判断 CSV','b101ReviewCsv','','down',b.votes.size?'':'disabled')}
        ${btn('跨镜轨迹 CSV','b101JourneyCsv','','down',good.length?'':'disabled')}
        ${btn('输入质量 CSV','b101QualityCsv','','down')}
        ${btn('查看质量','b101Quality','plain','chart')}</div>
        <p class="dim">跨镜轨迹表包含自动匹配和人工确认，match_source 标明来源。复核表只记录人工判断。人工记录保存在当前浏览器，换电脑前请单独下载。报告 ZIP 只包含模型生成的 CSV 和 JSON，不含人工判断、补框、原视频或回放。</p></section>
      <div id="download-catalog-grid" class="catalogs">${[['tables','实验数据 · CSV'],['json','任务详情 · JSON'],['videos','逐路回放 · MP4']].map(([key,title])=>`<section class="card"><div class="section-head"><h2>${title}</h2>${tag((d.downloads[key]||[]).length+' 项')}</div>
        ${(d.downloads[key]||[]).map(f=>records(d,f)).join('')}</section>`).join('')}
      <section class="card"><div class="section-head"><h2>使用范围</h2>${tag(media?'仅轨迹':'局部遮挡',media?'good':'amber')}</div>
        <p class="dim">${media?'回放不保留摄像头原始场景，仅展示跟踪框及轨迹。':'回放对跟踪框上部进行了遮挡，漏检和遮挡不完全仍可能暴露可识别信息。'}所有输出仅供获授权的课程组使用。候选仅供复核，跨镜轨迹组只在本片段内有效。</p>
        <p class="dim">本页只导出当前任务。<button class="plain" data-tab="b101">B10.1 冻结评测和 62 题盲审</button>另列。</p></section></div></div>`;
  }
  renderers.export=()=>{
    if(!s.detail?.b101)return classicFiles();
    files(s.detail);B.attachRepairExport?.(s.detail);
  };

  function stats(d){
    const m=d.b101.meta,b=B.book(d),edits=B.markers.prepare(d),corrections=edits.marks.size+edits.cuts.size;
    let p=B.markers.packet(d);
    let side=0,zone=9,selected='',frame=Math.min(m.frames-1,Math.max(0,s.frame||0)),layer='both';
    const groups=B.decisions(b).matched,groupBy=new Map(groups.flatMap(g=>g.ids.map(id=>[id,g.label])));
    const types=[['both','热力与轨迹'],['heat','停留热力'],['paths','行人轨迹']];
    const region=i=>i===9?'全画面':'区域 '+(i+1);
    const at=()=>p.zones[side].occupancy[zone];
    const tracks=()=>p.tracks.filter(t=>t.side===side);
    const title=()=>side?'B':'A';
    const options=(list,getval=x=>x,getlabel=x=>x)=>list.map(x=>`<option value="${esc(getval(x))}">${esc(getlabel(x))}</option>`).join('');
    $('content').innerHTML=`<div id="b-flow" class="stack">
      <div class="section-head"><div class="row"><div class="b-switch" id="b-side">${['A','B'].map((c,i)=>`<button data-side="${i}" aria-pressed="${!i}">机位 ${c}</button>`).join('')}</div>
        <select id="b-zone" aria-label="选择统计区域">${options([9,0,1,2,3,4,5,6,7,8],x=>x,region)}</select></div>
        <div class="row"><button class="compact" id="b-jump">${icon('screen',16)} 回到这一帧</button><button class="plain" data-tab="export">导出数据 ${icon('right',14)}</button></div></div>
      ${corrections?`<div class="mr-flow-toggle"><label class="check"><input type="checkbox" id="mr-adjust" checked> 计入单镜修正（${edits.cuts.size} 处拆分，${edits.marks.size} 个补框）</label><small class="dim">取消勾选可查看原始统计。拆分不改变逐帧人数。</small></div>`:''}
      <div id="b-flow-stats"></div>
      <div class="b-flowgrid">
        <section class="card"><div class="section-head"><h2>区域分布</h2><div class="row"><select id="b-layer" aria-label="图层">${options(types,t=>t[0],t=>t[1])}</select><select id="b-trail" aria-label="显示单镜轨迹"></select></div></div>
          <canvas id="b-heat" width="960" height="540" aria-label="脚点停留热力与轨迹，选择区域可用上方下拉框"></canvas>
          <div class="row between b-heatnote"><small class="dim" id="b-scale"></small><span class="b-ramp">低<i></i>高</span></div>
          <div id="b-track-actions" class="row"></div></section>
        <section class="card b-timecard"><div class="section-head"><h2>画面内检出人数</h2><span id="b-now"></span></div>
          <svg id="b-flowline" viewBox="0 0 530 244" role="img" aria-label="区域在场人数随时间的变化"></svg>
          <input id="b-moment" type="range" min="0" max="${m.frames-1}" value="${frame}" step="1" aria-label="查看时刻">
          <div class="b-facts" id="b-highlight"></div>
          <p class="dim">分机位统计画面中已检出的行人，远处、遮挡处可能漏计。按脚下位置划分区域，排除估算帧。1 人停留 1 秒计 1 人秒，轨迹条数不能当作独立人数。</p></section>
      </div>
      <section class="card"><div class="section-head"><h2>九宫格明细</h2><span class="dim">点击区域编号定位</span></div><div id="b-regions"></div></section></div>`;
    function drawMap(){
      const grid=p.zones[side].density,high=Math.max(...grid.flat()),canvas=$('b-heat'),ctx=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
      ctx.fillStyle='#12282f';ctx.fillRect(0,0,W,H);
      if(layer!=='paths')grid.forEach((line,y)=>line.forEach((v,x)=>{
        if(!v)return;
        const t=Math.pow(v/Math.max(high,.001),.45),a=t<.6?[22,57,67]:[39,185,164],b=t<.6?[39,185,164]:[255,189,83],u=t<.6?t/.6:(t-.6)/.4;
        ctx.fillStyle='rgb('+a.map((k,i)=>Math.round(k+(b[i]-k)*u)).join(',')+')';
        ctx.fillRect(x*30,y*30,30,30);
      }));
      for(let q=0;q<9;q++){
        const x=q%3*320,y=Math.floor(q/3)*180;
        if(zone!==9&&zone!==q){ctx.fillStyle='#07172173';ctx.fillRect(x,y,320,180)}
        ctx.lineWidth=q===zone?4:1;ctx.strokeStyle=q===zone?'#ffce78':'#ccd9de77';ctx.strokeRect(x+1.5,y+1.5,317,177);
        ctx.font='bold 23px Segoe UI';ctx.fillStyle=q===zone?'#ffce78':'#eeffff';ctx.fillText(q+1,x+14,y+32);
      }
      if(layer!=='heat'){
        for(const tr of tracks()){
          if(selected&&tr.id!==selected)continue;
          const color=selected?'#ffdb94':groupBy.has(tr.id)?'#ffc274':layer==='paths'?'#60ead7':'#ecffffcb';
          ctx.lineWidth=selected?4:2.5;ctx.strokeStyle=color;ctx.beginPath();let prev=-2,tick;
          for(const sample of tr.points){
            const [t,x,y,,,gap]=sample;if(gap)continue;
            const i=Math.round(t*m.sample_rate);
            if(i!==prev+1)ctx.moveTo(x*W,y*H);else ctx.lineTo(x*W,y*H);
            prev=i;if(i===frame)tick=sample;
          }
          ctx.stroke();
          if(tick){
            ctx.fillStyle=color;ctx.beginPath();ctx.arc(tick[1]*W,tick[2]*H,selected?8:5,0,Math.PI*2);
            ctx.fill();ctx.strokeStyle='#12282f';ctx.lineWidth=1.8;ctx.stroke();
          }
        }
      }
      $('b-scale').textContent='点选九宫格查看人数 · '+(layer==='paths'?'圆点为当前时刻实测脚点':'单格最高 '+n(high,1)+' 人秒');
      document.querySelector('.b-ramp').hidden=layer==='paths';
    }
    const X=(i,len)=>39+471*i/Math.max(1,len-1);
    function curve(){
      const a=at(),count=a.length,peak=Math.max(...a),hi=Math.max(2,Math.ceil(peak/2)*2);
      const y=v=>201-177*v/hi;
      const path=a.map((v,i)=>`${i?'H'+n(X(i,count),2)+'V':'M39 '}${n(y(v),2)}`).join('');
      $('b-flowline').innerHTML=`${[0,.5,1].map(t=>`<line x1="39" y1="${y(hi*t)}" x2="510" y2="${y(hi*t)}" stroke="var(--line)"/><text x="28" y="${y(hi*t)+5}" text-anchor="end">${hi*t}</text>`).join('')}
        <path d="${path}V201H39Z" fill="var(--brand)" fill-opacity=".10"/><path d="${path}" fill="none" stroke="var(--brand)" stroke-width="2.6"/>
        ${[0,.25,.5,.75,1].map(t=>`<text x="${39+471*t}" y="230" text-anchor="middle">${n((count-1)*t/m.sample_rate,1)}s</text>`).join('')}
        <line id="b-x" y1="19" y2="201" stroke="var(--line3)" stroke-width="2"/><circle id="b-point" r="6" fill="var(--line3)" stroke="var(--paper)" stroke-width="2"/>`;
      const sum=a.reduce((k,v)=>k+v,0);
      $('b-flow-stats').innerHTML=C.metrics([
        ['区域轨迹',p.zones[side].tracks[zone]+' 条','机位 '+title()+' · '+region(zone),'track'],
        ['峰值人数',peak+' 人',peak?'首次出现在 '+n(a.indexOf(peak)/m.sample_rate,2)+' 秒':'无实测脚点','cam'],
        ['平均人数',n(sum/count,2)+' 人',count+' 个采样时刻','chart'],
        ['累计停留',n(sum/m.sample_rate,1)+' 人秒','不包含插值','clock']]);
      $('b-highlight').innerHTML=`<div><small>有人时长</small><strong>${n(a.filter(v=>v>0).length/m.sample_rate,1)} 秒</strong></div><div><small>选定区域</small><strong>${region(zone)}</strong></div><div><small>采样频率</small><strong>${n(m.sample_rate,1)} Hz</strong></div>`;
      $('b-regions').innerHTML=C.table(['区域','轨迹条数','平均人数','峰值人数','累计停留（人秒）'],p.zones[side].occupancy.map((a,i)=>{
        const sum=a.reduce((x,y)=>x+y,0);
        return [`<button class="plain" data-zone="${i}" aria-pressed="${i===zone}">${region(i)}</button>`,p.zones[side].tracks[i],n(sum/a.length,2),Math.max(...a),n(sum/m.sample_rate,1)]
      }));
      locate();
    }
    function locate(){
      const a=at(),hi=Math.max(2,Math.ceil(Math.max(...a)/2)*2),x=X(frame,a.length);
      $('b-now').innerHTML=tag(n(frame/m.sample_rate,2)+' s · '+a[frame]+' 人','good');
      $('b-x').setAttribute('x1',x);$('b-x').setAttribute('x2',x);
      $('b-point').setAttribute('cx',x);$('b-point').setAttribute('cy',201-177*a[frame]/hi);
      $('b-moment').value=frame;drawMap();
    }
    function chooseTrack(){
      selected=$('b-trail').value;
      if(selected&&layer==='heat')$('b-layer').value=layer='both';
      const t=p.tracks.find(t=>t.id===selected),count=t?.points.filter(p=>!p[5]).length||0;
      const added=t?.points.filter(p=>p[6]==='manual').length||0;
      $('b-track-actions').innerHTML=t?`<span>${esc(t.id)} · 记录 ${n(count/m.sample_rate,1)} 秒${added?'（含 '+added+' 个手补框）':''}</span>
        ${groupBy.has(t.id)?tag(groupBy.get(t.id),'good'):''}
        ${btn('跟随','followId','compact','track','data-person="'+esc(t.id)+'"')}
        ${p.tracks.some(o=>o.side!==t.side)?btn('查另一机位','b101Query','plain','link','data-query="'+esc(t.id)+'"'):''}`:'';
      drawMap();
    }
    function camera(){
      for(const el of $('b-side').querySelectorAll('button'))el.setAttribute('aria-pressed',String(+el.dataset.side===side));
      $('b-trail').innerHTML='<option value="">全部轨迹</option>'+options(tracks(),t=>t.id,t=>t.id+(groupBy.has(t.id)?' · '+groupBy.get(t.id):''));
      chooseTrack();curve();
    }
    if($('mr-adjust'))$('mr-adjust').onchange=e=>{p=e.target.checked?B.markers.packet(d):d.b101;camera()};
    $('b-side').onclick=e=>{const el=e.target.closest('[data-side]');if(el){side=+el.dataset.side;camera()}};
    $('b-layer').onchange=e=>{layer=e.target.value;if(layer==='heat'){$('b-trail').value='';chooseTrack()}else drawMap()};
    $('b-trail').onchange=chooseTrack;
    function pick(index){zone=index;$('b-zone').value=index;curve()}
    $('b-zone').onchange=e=>pick(+e.target.value);
    $('b-heat').onclick=e=>{
      const rect=e.target.getBoundingClientRect(),i=Math.min(2,Math.floor((e.clientX-rect.left)*3/rect.width))+3*Math.min(2,Math.floor((e.clientY-rect.top)*3/rect.height));
      pick(i===zone?9:i);
    };
    $('b-regions').onclick=e=>{const el=e.target.closest('[data-zone]');if(el){pick(+el.dataset.zone);$('b-flow').scrollIntoView({block:'start'})}};
    $('b-flowline').onclick=e=>{
      const rect=$('b-flowline').getBoundingClientRect();frame=Math.round(Math.min(1,Math.max(0,((e.clientX-rect.left)*530/rect.width-39)/471))*(m.frames-1));locate();
    };
    $('b-moment').oninput=e=>{frame=+e.target.value;locate()};
    $('b-jump').onclick=()=>C.jump('cam_'+title(),frame);
    camera();
  }
  renderers.analytics=()=>s.detail?.b101?stats(s.detail):classicStats();
})();
