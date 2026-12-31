'use strict';
(() => {
  const C=window.Campus, {$,state:s,esc,icon,n,time,btn,tag,note,empty,table,camLabel,camNo,actions}=C;
  const palette=['var(--line1)','var(--line2)','var(--line3)','var(--info)','var(--danger)'];
  const zones={plaza_zone:'广场区域',walkway_zone:'步道区域',plaza_full:'广场全区',plaza_center:'广场中心',
    corridor_main:'走廊主区',corridor_center:'走廊中心',entry_zone:'外侧入口',plaza_a:'广场 A',plaza_b:'广场 B'};
  const opt=(id,name)=>`<option value="${esc(id)}">${esc(name)}</option>`;
  let serial=0;
  function background(src){
    if(!src)return Promise.resolve(null);
    const img=new Image();img.src=src;return img.decode().then(()=>img,()=>null);
  }
  function base(ctx,bg,w,h){
    if(bg){
      ctx.drawImage(bg,0,0,w,h);
      ctx.fillStyle='rgba(11,28,51,.40)';ctx.fillRect(0,0,w,h);
    }else{
      ctx.fillStyle='#172328';ctx.fillRect(0,0,w,h);
      ctx.strokeStyle='rgba(175,210,245,.12)';ctx.lineWidth=1;
      for(let x=0;x<w;x+=64){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}
      for(let y=0;y<h;y+=64){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke()}
    }
  }
  function density(ctx,traces,cam,w,h){
    // Sum recorded foot-point observations in image coordinates. No new inference.
    const nx=160,ny=90,field=new Float32Array(nx*ny);
    let peak=0,count=0;
    for(const t of traces)for(const [, ,x,y] of t.points){
      const xp=Math.floor(x*nx/cam.width),yp=Math.floor(y*ny/cam.height);
      if(xp<0||xp>=nx||yp<0||yp>=ny)continue;
      count++;
      for(let v=Math.max(0,yp-5);v<=Math.min(ny-1,yp+5);v++)
        for(let u=Math.max(0,xp-5);u<=Math.min(nx-1,xp+5);u++){
          const at=v*nx+u;field[at]+=Math.exp(-((v-yp)**2+(u-xp)**2)/9);peak=Math.max(peak,field[at]);
        }
    }
    const c=document.createElement('canvas');c.width=nx;c.height=ny;
    const q=c.getContext('2d'),image=q.createImageData(nx,ny);
    field.forEach((v,i)=>{
      const z=Math.sqrt(v/(peak||1));
      const colors=[[34,80,213],[27,203,237],[54,222,160],[255,215,70],[253,84,73]];
      const a=Math.min(3,Math.floor(z*4)),p=z*4-a;
      for(let j=0;j<3;j++)image.data[4*i+j]=colors[a][j]*(1-p)+colors[a+1][j]*p;
      image.data[4*i+3]=Math.min(242,z*480);
    });
    q.putImageData(image,0,0);ctx.drawImage(c,0,0,w,h);return count;
  }
  function drawTrajectories(ctx,traces,cam,w,h,roi){
    const sx=w/cam.width,sy=h/cam.height;
    if(roi)for(const r of cam.rois||[]){
      if(!r.polygon?.length)continue;
      ctx.beginPath();
      r.polygon.forEach(([x,y],i)=>i?ctx.lineTo(x*sx,y*sy):ctx.moveTo(x*sx,y*sy));
      ctx.closePath();ctx.strokeStyle='#9ff7e6';ctx.lineWidth=2.5;
      ctx.fillStyle='rgba(37,220,196,.08)';ctx.fill();ctx.setLineDash([10,7]);ctx.stroke();ctx.setLineDash([]);
      const [x,y]=r.polygon[0];
      ctx.fillStyle='#c8fff5';ctx.font='bold 19px Microsoft YaHei';ctx.fillText(zones[r.name]||r.name, x*sx+8,y*sy+25);
    }
    for(const [i,t] of traces.entries()){
      const color=t.color||C.timeline.camColor(cam.camera_id),p=t.points;
      if(!p?.length)continue;
      ctx.lineJoin='round';ctx.lineCap='round';ctx.beginPath();
      // Do not draw an invented route across an observation gap.
      const limit=Math.max(.45,1.5/(cam.fps||10)),ts=cam.frame_timestamps_sec||[];
      p.forEach(([f,t,x,y],j)=>{
        const last=p[j-1],at=ts[f]??t;
        if(!last||f!==last[0]+1||at-(ts[last[0]]??last[1])>limit)ctx.moveTo(x*sx,y*sy);
        else ctx.lineTo(x*sx,y*sy);
      });
      ctx.strokeStyle='#11223975';ctx.lineWidth=7;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=4;ctx.stroke();
      const [, ,x,y]=p.at(-1);ctx.beginPath();ctx.arc(x*sx,y*sy,6,0,Math.PI*2);
      ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();
      if(traces.length<=10){
        const tx=Math.max(5,Math.min(w-122,x*sx-49)),ty=Math.max(28,Math.min(h-8,y*sy-14));
        ctx.fillStyle='rgba(10,26,48,.85)';ctx.fillRect(tx,ty-23,112,30);ctx.fillStyle='#fff';
        ctx.font='600 19px Segoe UI';ctx.fillText(t.anon_id,tx+9,ty);
      }
    }
  }
  async function draw(){
    const d=s.detail, seq=++serial, id=$('traj-cam-select').value,anon=$('traj-anon-select').value;
    const cam=d.cameras[id];
    if(!cam)return;
    const all=d.trajectories[id]||[], traces=all.filter(t=>anon==='ALL'||anon===t.anon_id);
    // Invalidate the previous camera's jump controls before waiting for its replacement image.
    $('traj-extra').replaceChildren();$('source-charts').replaceChildren();$('traj-legend').replaceChildren();
    $('chart-note').textContent='正在读取当前机位…';
    const bg=await background(d.chart_urls.backgrounds[id]);
    if(seq!==serial||s.detail!==d||s.tab!=='analytics'||!$('traj-canvas'))return;
    const tr=$('traj-canvas'),heat=$('heat-canvas');
    for(const c of [tr,heat]){
      c.width=1280;c.height=Math.round(1280*cam.height/cam.width)||720;
      base(c.getContext('2d'),bg,c.width,c.height);
    }
    drawTrajectories(tr.getContext('2d'),traces,cam,tr.width,tr.height,$('traj-roi-toggle').checked);
    const count=density(heat.getContext('2d'),traces,cam,heat.width,heat.height);
    $('chart-note').textContent=(bg?'机位底图':'未保存底图，使用像素坐标网格')+' · '+traces.length+' 段轨迹 · '+count.toLocaleString('zh-CN')+' 个有效观测点';
    $('traj-legend').innerHTML=traces.slice(0,8).map(t=>`<button class="legend-btn" data-action="trackFilter" data-id="${esc(t.anon_id)}">
      <i style="--id-color:${/^#[a-f0-9]{6}$/i.test(t.color)?t.color:'#3468f6'}"></i>${esc(t.anon_id)}</button>`).join('')+
      (traces.length>8?' <span class="dim">另 '+(traces.length-8)+' 段</span>':'')+(!traces.length?(anon==='ALL'?'<span class="dim">本机位没有轨迹记录</span>':
        '<span class="missing-id">'+esc(anon)+' 在本机位没有记录</span>'+btn('显示全部','trackFilter','compact','','data-id="ALL"')):'');
    $('traj-extra').innerHTML=traces.length===1?`<div class="row between">${tag(time(traces[0].start_time_sec)+' – '+time(traces[0].end_time_sec))}
      ${btn('跳到轨迹开头','jump','compact','play',`data-cam="${esc(id)}" data-f="${traces[0].start_frame}"`+(Object.values(cam.media).some(Boolean)?'':' disabled'))}</div>`:'';
    const files=[['原始轨迹图',d.chart_urls.trajectory_maps[id]],['原始热力图',d.chart_urls.heatmaps[id]],
      ['区域统计图',d.chart_urls.region_flow_chart],['拓扑流向图',d.chart_urls.topology_flow_map]].filter(x=>x[1]);
    $('source-charts').innerHTML=files.length?files.map(([t,url])=>btn(t,'picture','compact','eye',`data-src="${esc(url)}"`)).join(''):
      '<span class="dim">未附静态图表。以上图形由本任务保存的坐标与统计数据生成。</span>';
  }
  function filter(anon='ALL'){
    const ids=[...new Set((s.detail.trajectories[$('traj-cam-select').value]||[]).map(t=>t.anon_id))].sort();
    const missing=anon!=='ALL'&&!ids.includes(anon);
    $('traj-anon-select').innerHTML=opt('ALL','全部匿名 ID')+(missing?opt(anon,anon+'（无记录）'):'')+ids.map(id=>opt(id,id)).join('');
    $('traj-anon-select').value=anon;
    draw();
  }
  function trend(d){
    const series=d.occupancy_timeseries?.cameras||{},ids=Object.keys(series);
    if(!ids.length||!series[ids[0]].length)return empty('未保存逐帧人数');
    const rows=ids.map(id=>series[id]),max=Math.max(1,...rows.map(r=>r.reduce((a,b)=>Math.max(a,b),0)));
    const duration=Math.max(0.1,...ids.map(id=>d.cameras[id].frame_timestamps_sec.at(-1)||0));
    const parts=Math.min(4,max), top=Math.ceil(max/parts)*parts;
    const W=920,H=210,y=v=>H-30-v/top*(H-48),x=t=>32+t/duration*(W-65);
    let svg='';
    for(let i=0;i<=parts;i++){
      const v=i*top/parts;
      svg+=`<line x1="32" x2="${W-32}" y1="${y(v)}" y2="${y(v)}" stroke="var(--edge)" stroke-dasharray="4 4"/><text x="5" y="${y(v)+5}">${v}</text>`;
    }
    for(let i=0;i<=5;i++){
      const t=duration*i/5;
      svg+=`<text x="${x(t)}" y="${H-4}" text-anchor="middle">${n(t,1)}s</text>`;
    }
    ids.forEach((id,i)=>{
      const ts=d.cameras[id].frame_timestamps_sec;
      if(!rows[i].length)return;
      const xs=rows[i].map((v,j)=>n(x(ts[j]??duration*j/Math.max(1,rows[i].length-1)),2));
      const path=rows[i].map((v,j)=>j===0?'M'+xs[j]+' '+n(y(v),2):v===rows[i][j-1]?'':'H'+xs[j]+'V'+n(y(v),2)).join('')+'H'+xs.at(-1);
      svg+=`<path fill="${palette[i%5]}" opacity=".08" d="${path}V${y(0)}H${xs[0]}Z"/>
        <path fill="none" d="${path}" stroke="${palette[i%5]}" stroke-linejoin="round" vector-effect="non-scaling-stroke" stroke-width="1.8"/>`;
    });
    return `<div class="row legend">${ids.map((id,i)=>`<span><i style="--id-color:${palette[i%5]}"></i>${esc(camLabel(id))} · 峰值 ${d.cameras[id].peak_occupancy} 人</span>`).join('')}</div>
      <div id="trend"><svg role="img" aria-label="各机位在场人数随时间的变化" width="100%" viewBox="0 0 ${W} ${H}">${svg}<line id="marker" y1="9" y2="180" stroke="var(--muted)" visibility="hidden"/></svg>
      <output id="tooltip" hidden></output></div>`;
  }
  function bindTrend(d){
    const el=$('trend');if(!el)return;
    const ids=Object.keys(d.occupancy_timeseries.cameras);
    const duration=Math.max(.1,...ids.map(id=>d.cameras[id].frame_timestamps_sec.at(-1)||0));
    let pointer=0;
    function probe(e){
      const r=el.getBoundingClientRect();
      const u=pointer=Math.max(0,Math.min(1,typeof e==='number'?e:((e.clientX-r.x)/r.width*920-32)/855));
      el.setAttribute('aria-valuenow',String(Math.round(100*u)));
      const t=u*duration;
      const rows=ids.map(id=>{const j=C.findNearestFrameByTime(d.cameras[id].frame_timestamps_sec,t);
        return {id,j,value:d.occupancy_timeseries.cameras[id][j]}});
      const x=32+u*855;
      $('marker').setAttribute('x1',x);$('marker').setAttribute('x2',x);$('marker').setAttribute('visibility','visible');
      $('tooltip').textContent=time(t)+'   '+rows.map(r=>camNo(r.id)+' 号 '+r.value+' 人').join(' · ');
      el.setAttribute('aria-valuetext',$('tooltip').textContent);
      $('tooltip').hidden=false;$('tooltip').style.left=Math.max(0,Math.min(r.width-$('tooltip').offsetWidth,u*r.width))+'px';
      return rows;
    }
    el.onpointermove=probe;el.onpointerleave=()=>{$('marker').setAttribute('visibility','hidden');$('tooltip').hidden=true};
    const ok=C.hasVideo(d);
    el.tabIndex=0;el.setAttribute('role','slider');el.setAttribute('aria-valuenow','0');
    el.setAttribute('aria-label','在场人数，左右键查看'+(ok?'，回车定位回放':''));
    el.onfocus=()=>probe(pointer);el.onblur=el.onpointerleave;
    el.onkeydown=e=>{
      if(e.key==='Enter'&&ok){e.preventDefault();el.onclick(pointer);return}
      const moves={ArrowLeft:pointer-.01,ArrowRight:pointer+.01,Home:0,End:1,ArrowDown:pointer-.01,ArrowUp:pointer+.01};
      if(Object.hasOwn(moves,e.key)){e.preventDefault();probe(moves[e.key])}
    };
    if(ok){el.classList.add('clickable');el.onclick=e=>{
      const v=probe(e).find(r=>Object.values(d.cameras[r.id].media).some(Boolean));
      if(v)C.jump(v.id,v.j);
    }}
  }
  function graph(d){
    const edges=d.topology_graph.edges||[];
    if(!edges.length)return empty('没有记录跨镜拓扑');
    return edges.map(e=>`<div class="edge">
      <b>${esc(camLabel(e.from))}</b><div><span>${e.overlap?'重叠视野':n(e.t_min_sec,1)+'–'+n(e.t_max_sec,1)+' s'}</span>
      <i class="${e.bidirectional||e.overlap?'both':''}"></i><span>${e.matched_count??0} 条关联</span></div>
      <b>${esc(camLabel(e.to))}</b></div>`).join('');
  }
  C.renderers.analytics=()=>{
    const d=s.detail;
    if(!Object.keys(d.cameras).length){$('content').innerHTML=empty('没有机位记录');return}
    $('content').innerHTML=`<div class="stack" id="tab-analytics">
      <section class="card">
        <div class="section-head"><h2>轨迹与活动密度</h2><div class="row">
          <label class="check"><input type="checkbox" id="traj-roi-toggle" checked>区域边界</label>
          <select id="traj-cam-select" aria-label="机位">${Object.keys(d.cameras).map(id=>opt(id,camLabel(id))).join('')}</select>
          <select id="traj-anon-select" aria-label="匿名身份"></select>
        </div></div>
        <div id="heatmaps-grid" class="pair-grid">
          <div><div class="row between"><b>匿名轨迹</b><span class="dim">圆点为终点，空档处断线</span></div>
            <canvas id="traj-canvas" width="1280" height="720" aria-label="轨迹与区域边界"></canvas><div id="traj-legend" class="row"></div></div>
          <div><div class="row between"><b>轨迹点热力图</b><div class="ramp">低 <i></i> 高</div></div>
            <canvas id="heat-canvas" width="1280" height="720" aria-label="轨迹观测点热力图"></canvas><small class="dim">按筛选范围归一化，暖色表示脚点记录密集。</small></div>
        </div>
        <div id="traj-extra"></div><div class="row between chart-foot"><span class="dim" id="chart-note"></span><div class="row" id="source-charts"></div></div>
        <small class="scope-note">机位和编号只筛选上方两图。原始图表、人数曲线和下方统计使用完整任务记录。</small>
      </section>
      <div class="two-col"><section class="card"><div class="section-head"><h2>在场人数变化</h2><small class="dim">${C.hasVideo(d)?'点击曲线定位回放':'逐帧统计'}</small></div>
        <div id="occupancy-svg-wrap">${trend(d)}</div></section>
        <section class="card"><div class="section-head"><h2>摄像头拓扑</h2>${tag(d.topology_graph.nodes.length+' 个机位')}</div>
          <div id="topology-svg-wrap">${graph(d)}</div>
          <small class="scope-note">连线为机位间允许的关联关系，数字为匹配条数。${d.topology_graph.edges?.some(e=>!e.overlap)?'时间窗限定两端观测的允许时差，负值表示允许少量时间交叠。':''}</small></section></div>
      <section class="card" id="camera-stats"><div class="section-head"><h2>各机位概况</h2><small>轨迹片段按镜内拼接前计数</small></div>
        ${table(['机位','分辨率','帧率','处理帧数','轨迹片段','独立访客','峰值在场'],Object.values(d.cameras).map(c=>[
          esc(camLabel(c.camera_id)),c.width+' × '+c.height,n(c.fps)+' FPS',c.processed_frames,c.tracklets_count,c.unique_visitors+' 人',c.peak_occupancy+' 人'
        ]))}</section>
      <section class="card"><div class="section-head"><h2>区域客流统计</h2><small class="dim">同一人可能进入多个区域，访客数不宜相加</small></div>
        <div id="region-stats-wrap">${d.region_stats.length?table(['机位','区域','独立访客','峰值在场','平均在场','平均停留估计','最长停留估计','观测次数'],
          d.region_stats.map(r=>[esc(camLabel(r.camera_id)),esc(zones[r.roi_name]||r.roi_name),r.unique_visitors+' 人',
            r.peak_occupancy+' 人',n(r.avg_occupancy)+' 人',n(r.avg_dwell_sec)+' s',n(r.max_dwell_sec)+' s',r.total_observations])):empty('暂无区域统计')}</div>
        <small class="scope-note">每个区域按匿名 ID 去重。观测次数统计落在区域内的脚点记录。停留估计取该编号在区内的首末时差加一帧时长，中间离开再返回也会计入。</small></section>
    </div>`;
    $('traj-cam-select').onchange=()=>filter($('traj-anon-select').value);
    $('traj-anon-select').onchange=()=>filter($('traj-anon-select').value);$('traj-roi-toggle').onchange=draw;
    bindTrend(d);filter();
  };
  Object.assign(actions,{
    trackFilter:el=>filter($('traj-anon-select').value===el.dataset.id?'ALL':el.dataset.id),
    toTrack:el=>{C.tab('analytics');if(!$('traj-cam-select'))return;
      $('traj-cam-select').value=el.dataset.cam;filter(el.dataset.id)},
    picture:el=>C.modal(el.textContent,`<img class="big-image" alt="${esc(el.textContent)}" src="${esc(el.dataset.src)}">`,true)
  });
})();
