'use strict';
(() => {
  const C=window.Campus,{$,state:s,esc,icon,tag,n,btn,api,note,empty,table,actions,renderers}=C;
  const status={queued:'等待中',running:'运行中',completed:'已完成',failed:'失败'};
  const badge={queued:'amber',running:'',completed:'good',failed:'bad'};
  const names={'demo_cameras.yaml':'双路合成样例','scout_plaza_cam23_24.yaml':'SCOUT 广场双路',
    'scout_3cam_19_23_24.yaml':'SCOUT 广场三路','scout_corridor_cam12_15.yaml':'SCOUT 走廊双路','cameras_template.yaml':'自定义模板'};
  const labels={quality_weighted:'质量加权',confidence_weighted:'置信度加权',mean:'平均池化'};
  let watching='',busy=false,pollTimer=null,configToken=0,delayed,notice='',tasksToken=0,submitting=false;
  try{watching=sessionStorage.getItem('courseWatch')||''}catch{}
  function suggest(){
    const now=new Date();
    const date=[now.getFullYear(),now.getMonth()+1,now.getDate()].map(C.pad).join('');
    const stamp=[now.getHours(),now.getMinutes(),now.getSeconds()].map(C.pad).join('');
    const base='campus_'+date+'_'+stamp;
    const used=new Set(s.runs.concat(s.tasks).map(t=>t.run_id.toLowerCase()));
    let name=base,i=1;
    while(used.has(name.toLowerCase()))name=base+'_'+i++;
    return name;
  }
  const taskName=t=>C.runName(s.runs.find(r=>r.run_id===t.run_id)||t);
  const taskSummary=t=>String(t.message||'').replace('对优先复核','对模型初选')
    .replace('提取外观特征','提取行人外观').replace('多帧外观与空间一致性','提取多帧特征并匹配候选');
  const active=t=>['running','queued'].includes(t.status);
  function message(t){
    return `<div class="state-box ${badge[t.status]||'blue'}">${tag(status[t.status],badge[t.status])}
      <div><b>${esc(taskName(t))}</b><p>${esc(taskSummary(t))}</p></div>${t.status==='completed'?btn('查看结果','openRun','compact','right',`data-id="${esc(t.run_id)}"`):''}</div>`;
  }
  function validatePlan(){
    const field=$('run-name-input');
    if(!field)return;
    const id=field.value,lower=id.toLowerCase(),max=$('max-frames-input');
    const exists=s.runs.some(r=>r.run_id.toLowerCase()===lower)||
      s.tasks.some(t=>active(t)&&t.run_id.toLowerCase()===lower);
    const invalid=!/^[a-z0-9][a-z0-9._-]{0,63}$/i.test(id)||id.includes('..')||id.endsWith('.')||
      /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(id);
    const why=invalid?'请用字母或数字开头，避开系统保留名、连续句点和末尾句点。':
      exists?'已有同名结果或排队任务，请换个名称。':'';
    $('task-name-reason').textContent=why;
    field.setCustomValidity(why);field.setAttribute('aria-invalid',String(!!why));
    const cfg=s.configs.find(c=>c.filename===$('cfg-select').value);
    const presetSel=$('preset-select');
    const preset=s.presets.find(p=>p.id===(presetSel?.value||'default'));
    const presetOk=(!presetSel||!s.presets.length||!!preset?.available)&&(preset?.id!=='b7_selected'||['scout_plaza_cam23_24.yaml','scout_corridor_cam12_15.yaml'].includes(cfg?.filename));
    $('submit-task-btn').disabled=busy||submitting||!cfg?.available||!presetOk||!!why||!max.validity.valid;
  }
  function currentPreset(){
    const id=$('preset-select')?.value||'default';
    return s.presets.find(p=>p.id===id)||null;
  }
  function presetNote(){
    const box=$('preset-note');
    if(!box)return;
    const p=currentPreset(),b6=s.presets.find(x=>x.id==='b6_selected');
    if(!p){box.innerHTML='';return}
    if(!p.available){
      box.innerHTML=note(p.status_note||'所选参数预设当前不可用。','warn');
      return;
    }
    const items=Object.entries(p.summary||{}).map(([k,v])=>`${k}=${v}`).join(' · ');
    const calibrated=['scout_plaza_cam23_24.yaml','scout_corridor_cam12_15.yaml'].includes($('cfg-select')?.value);
    const advice=p.id==='b7_selected'?(calibrated?($('cfg-select').value.includes('plaza')?'使用 B7 行人检测与广场空间约束。':'使用 B7 行人检测与走廊时空规则。'):'B7 仅适用于 SCOUT 广场或走廊双路，请切换摄像头配置。'):p.id==='b6_selected'?(calibrated?'使用对应双路机位的框校准，独立于 A3 实验。':'本组只使用 B6 的模型和跟踪参数。框校准限 SCOUT 广场或走廊双路配置。'):'';
    const b6Hint=p.id==='default'&&b6&&!b6.available?' 未检测到 configs/b6_selected.yaml，B6 优选预设已禁用并保留默认基础预设。':'';
    box.innerHTML=`<div class="row">${tag('预设可用','good')}<span class="dim">${esc(items||p.status_note)}${esc(b6Hint)}</span></div>${advice?note(advice,calibrated?'':'warn'):''}`;
  }
  function applyPresetDefaults(){
    const p=currentPreset();
    if(!p?.available||!p.defaults)return;
    if(p.defaults.pooling&&$('pooling-select'))$('pooling-select').value=p.defaults.pooling;
    if(typeof p.defaults.similarity_threshold==='number'&&$('sim-thresh-input')){
      $('sim-thresh-input').value=String(p.defaults.similarity_threshold);
      $('sim-thresh-val').textContent=n(p.defaults.similarity_threshold);
    }
    if(typeof p.defaults.flip_tta==='boolean'&&$('flip-tta-input'))$('flip-tta-input').checked=p.defaults.flip_tta;
    if(typeof p.defaults.blur_head==='boolean'&&$('blur-head-input'))$('blur-head-input').checked=p.defaults.blur_head;
    if(typeof p.defaults.retain_raw_crops==='boolean'&&$('retain-crops-input'))$('retain-crops-input').checked=p.defaults.retain_raw_crops;
    privacyNote();
  }
  function renderPresets(){
    const sel=$('preset-select');
    if(!sel)return;
    const prev=sel.value||'default';
    if(!s.presets.length){
      sel.innerHTML='<option value="default">默认基础预设 (base_config.yaml)</option>';
      sel.value='default';
      presetNote();
      return;
    }
    sel.innerHTML=s.presets.map(p=>`<option value="${esc(p.id)}"${p.available?'':' disabled'}>${esc(p.label)}${p.available?'':' · 已禁用（缺少或无效）'}</option>`).join('');
    const chosen=s.presets.find(p=>p.id===prev&&p.available)||s.presets.find(p=>p.id==='default'&&p.available)||s.presets[0];
    sel.value=chosen?.id||'default';
    presetNote();
  }
  function previewTask(){
    if($('b101-form')&&!$('b101-form').hidden){C.b101.plan();return}
    const view=$('plan');
    if(!view||!$('task-form'))return;
    validatePlan();
    const name=$('cfg-select').value,config=s.configs.find(c=>c.filename===name);
    const cap=$('max-frames-input').value,save=$('save-video-input').checked,blur=$('blur-head-input').checked,crop=$('retain-crops-input').checked;
    const files=save?'统计表、分析图与回放视频':'统计表与分析图';
    const count=!$('max-frames-input').validity.valid?'帧数请填正整数':cap?'每路最多 '+cap+' 帧':'按配置的完整范围';
    const preset=currentPreset();
    const rows=[
      ['cam','输入',config?names[name]||name:'尚未选择'],
      ['layers','处理范围',count],
      ['file','参数预设',preset?preset.label:'默认基础预设 (base_config.yaml)'],
      ['track','关联参数',labels[$('pooling-select').value]+' · 阈值 '+n($('sim-thresh-input').value)+($('flip-tta-input').checked?' · 翻转增强':'')],
      ['file','计划输出',files],
      ['shield','隐私设置',(blur?'头部模糊':'未模糊头部')+' · '+(crop?'保留裁剪':'不留存裁剪')]
    ];
    view.innerHTML=`<div class="row between"><b>提交前预览</b>${tag('尚未提交')}</div>
      <dl>${rows.map(([ic,label,v])=>`<div><dt>${icon(ic,15)} ${label}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
      <p class="dim">${name==='demo_cameras.yaml'?'合成样例无需 SCOUT 原始帧。运行分析还需模型权重和依赖。':/scout/i.test(name)?'SCOUT 原始帧仅供授权范围内使用。已有实验指标可直接查看。':'请确认所有输入均有使用授权。'}</p>`;
  }
  function renderQueue(){
    if(!$('task-list'))return;
    const current=s.tasks.find(t=>t.job_id===watching&&active(t))||s.tasks.find(active)||s.tasks.find(t=>t.job_id===watching);
    const show=current&&!notice,others=s.tasks.filter(t=>!show||t!==current);
    $('task-banner').innerHTML=notice?note(notice,'warn'):show?message(current):'';
    const running=s.tasks.filter(active).length;
    $('queue-count').textContent=running?running+' 个进行中':'当前空闲';
    $('task-list').innerHTML=others.length?others.map(t=>`<div class="job">
      <div class="row between"><b>${esc(taskName(t))}</b>${tag(status[t.status],badge[t.status])}</div>
      <small>${esc((t.created_at||'').slice(0,19).replace('T',' '))} · ${esc(names[t.cameras_config]||t.cameras_config)}</small>
      <p>${esc(taskSummary(t))}</p>${t.status==='completed'?btn('打开结果','openRun','plain','right',`data-id="${esc(t.run_id)}"`):''}
    </div>`).join(''):show?'':`<div class="waiting">${icon('layers',26)}<b>暂无任务</b>
        <p class="dim">提交任务后，可在这里查看运行状态。</p>
        <button class="plain" data-action="historyJump">查看已保存结果 ${icon('down',14)}</button>
      </div>`;
    previewTask();
    const nav=document.querySelector('nav [data-tab="overview"]');
    if(nav)nav.classList.toggle('working',s.tasks.some(active));
  }
  function historyList(){
    if(!$('history'))return;
    const current=s.runs.filter(r=>C.schemeOf(r)==='b101'),all=$('history-scope').value==='all'||!current.length;
    $('history-scope').hidden=current.length===s.runs.length||!current.length;
    $('history-scope').options[0].textContent='双镜分析（'+current.length+'）';
    $('history-scope').options[1].textContent='全部版本（'+s.runs.length+'）';
    if(!all){
      $('history').innerHTML=table(['任务名称','摄像头','单镜轨迹','模型初选','回放','操作'],current.map(r=>[
        `<b>${esc(C.runName(r))}</b>`,r.camera_count,r.total_tracklets,r.paired_candidates+' 对',
        tag(r.has_video?'可回放':'仅统计',r.has_video?'good':'muted'),
        btn('打开','openRun','plain','right',`data-id="${esc(r.run_id)}"`)]));
      return;
    }
    $('history').innerHTML=s.runs.length?table(['任务名称','方案','机位','轨迹','匿名 ID','跨镜关联','外观阈值','资源','操作'],
      s.runs.map(r=>[`<b>${esc(C.runName(r))}</b>`,C.schemeTag(r)?tag(C.schemeTag(r),C.schemeOf(r)==='a3'?'good':''):'<span class="dim">—</span>',
        r.camera_count,r.total_tracklets,C.schemeOf(r)==='b101'?'按机位分配':r.total_identities,C.schemeOf(r)==='b101'?r.paired_candidates+' 对推荐':r.total_links,C.schemeOf(r)==='b101'?'—':n(r.similarity_threshold),
        tag(r.has_video?'有视频':'仅统计',r.has_video?'good':'muted'),
        btn('打开','openRun','plain','right',`data-id="${esc(r.run_id)}"`)])):empty('暂无已保存的结果');
  }
  C.updateHistory=()=>{if($('history')){historyList();validatePlan();renderQueue()}};
  async function pollTasks(){
    const seq=++tasksToken;
    clearTimeout(pollTimer);
    try{
      const r=await api('/api/tasks');
      if(seq!==tasksToken)return;
      const previous=s.tasks;
      s.tasks=r.tasks.filter(t=>!(s.demoAlias&&t.run_id==='local_demo'&&t.status==='completed'));
      if(s.tasks.some(t=>t.status==='completed'&&(
        previous.some(x=>x.job_id===t.job_id&&active(x))||!s.runs.some(x=>x.run_id===t.run_id)))){
        await C.loadRuns(s.selected,true);
      }
      if(seq!==tasksToken)return;
      if(notice==='连接中断，等待重新读取任务状态。')notice='';
      renderQueue();historyList();
    }catch{
      if(seq!==tasksToken)return;
      notice='连接中断，等待重新读取任务状态。';renderQueue();
    }finally{
      if(seq===tasksToken)pollTimer=setTimeout(pollTasks,s.tasks.some(active)?1200:8000);
    }
  }
  C.pollTasks=pollTasks;
  function cfgInfo(){
    const cfg=s.configs.find(c=>c.filename===$('cfg-select').value);
    previewTask();
    $('config-note').innerHTML=!cfg?'':!cfg.available?note(cfg.availability_note||'请先检查输入。','warn'):
      `<div class="row">${tag('输入可读','good')}<span class="dim">${cfg.camera_count} 个机位 · ${cfg.topology_count} 条拓扑规则 · ${cfg.fps} FPS</span></div>`;
  }
  async function configs(){
    if(!$('cfg-select'))return;
    clearTimeout(delayed);
    const token=++configToken,sel=$('cfg-select'),old=sel.value,max=$('max-frames-input').value;
    busy=true;$('submit-task-btn').disabled=true;
    $('config-note').textContent='正在检查输入源…';
    try{
      const {configs,presets}=await api('/api/configs'+(max&&Number.isInteger(+max)&&+max>0?'?max_frames='+max:''));
      if(sel!==$('cfg-select')||token!==configToken)return;
      const wanted=sel.value||old;
      s.configs=configs;
      s.presets=Array.isArray(presets)?presets:[];
      sel.innerHTML=configs.map(c=>`<option value="${esc(c.filename)}">${esc(names[c.filename]||c.filename)} · ${c.available?'输入可读':'缺少输入'}</option>`).join('');
      sel.value=configs.find(c=>c.filename===(wanted||'demo_cameras.yaml'))?.filename||configs.find(c=>c.available)?.filename||configs[0]?.filename||'';
      renderPresets();
      busy=false;cfgInfo();
      if(!configs.length)$('config-note').innerHTML=note('没有可用配置，请检查 configs 目录。','warn');
    }catch(e){if(sel===$('cfg-select')&&token===configToken){busy=false;$('config-note').innerHTML=note(e.message,'warn');sel.innerHTML='';previewTask()}}
  }
  async function submit(e){
    e.preventDefault();
    if(busy||submitting||$('submit-task-btn').disabled)return;
    const flag=id=>$(id).checked;
    const form={cameras_config:$('cfg-select').value,run_name:$('run-name-input').value.trim(),
      param_preset:$('preset-select')?.value||'default',
      similarity_threshold:+$('sim-thresh-input').value,pooling:$('pooling-select').value,
      max_frames:+$('max-frames-input').value||null,blur_head:flag('blur-head-input'),
      save_video:flag('save-video-input'),flip_tta:flag('flip-tta-input'),retain_raw_crops:flag('retain-crops-input')};
    submitting=true;$('submit-task-btn').disabled=true;
    notice='';$('task-banner').innerHTML=tag('正在提交…');
    try{
      const {task}=await api('/api/tasks/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(form)});
      watching=task.job_id;
      try{sessionStorage.setItem('courseWatch',watching)}catch{}
      s.tasks=[task,...s.tasks.filter(t=>t.job_id!==task.job_id)];
      if($('run-name-input'))$('run-name-input').value=suggest();
      renderQueue();pollTasks();
    }catch(err){notice=err.message;renderQueue()}
    finally{submitting=false;if($('cfg-select'))cfgInfo()}
  }
  function privacyNote(){
    const msgs=[];
    if(!$('blur-head-input').checked)msgs.push('未勾选头部模糊，真实画面可能包含可识别信息。');
    if($('retain-crops-input').checked)msgs.push('已选择保留原始裁剪，一般演示建议关闭。');
    if(!$('save-video-input').checked)msgs.push('不保存视频时仍会生成分析数据，无法逐帧回看。');
    $('privacy-note').innerHTML=msgs.length?note(msgs.join(''),'warn'):'';
  }
  renderers.overview=()=>{
    notice='';
    $('content').innerHTML=`<div class="stack" id="tab-overview">
      <div class="two-col work">
        <section class="card"><div class="section-head"><h2 id="build-heading">新建双镜分析</h2><div class="row">
          <button id="b101-legacy" type="button" class="plain">旧版预设 ${icon('right',14)}</button>
          <button id="b101-new" type="button" class="plain" hidden>${icon('left',14)} 返回双镜分析</button>
          ${btn('检查输入','configs','compact','refresh')}</div></div>
          <form id="task-form" class="stack">
            <div class="field"><label for="cfg-select">视频来源</label><select id="cfg-select" required></select><div id="config-note" aria-live="polite"></div></div>
            <div class="field"><label for="preset-select">检测与跟踪参数预设</label><select id="preset-select"><option value="default">默认基础预设 (base_config.yaml)</option></select><div id="preset-note" aria-live="polite"></div></div>
            <div class="field"><label for="run-name-input">任务名称</label>
            <div class="row nowrap"><input id="run-name-input" value="${suggest()}" aria-describedby="task-name-rule task-name-reason" title="以字母或数字开头，最多 64 位" maxlength="64" required>
              ${btn('生成新名称','suggest','compact','refresh')}</div><small class="dim" id="task-name-rule">最多 64 位，英文字母或数字开头，可含下划线、短横线和句点。已有结果不会覆盖。</small><small id="task-name-reason" aria-live="polite"></small></div>
            <div class="field-grid"><div class="field"><label for="pooling-select">特征聚合</label>
              <select id="pooling-select">${Object.entries(labels).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')}</select></div>
              <div class="field"><label for="max-frames-input">每路帧数上限</label><input id="max-frames-input" type="number" step="1" min="1" placeholder="留空处理全部帧"></div></div>
            <div class="field"><label for="sim-thresh-input">外观相似度阈值 <output id="sim-thresh-val">0.65</output></label>
            <input id="sim-thresh-input" type="range" min="0" max="1" step="0.01" value="0.65"></div>
            <div class="field-grid">${[['blur-head','头部模糊',true],['save-video','保存视频',true],['flip-tta','水平翻转增强',false],['retain-crops','保留原始裁剪',false]]
              .map(([id,label,on])=>`<label class="check"><input type="checkbox" id="${id}-input"${on?' checked':''}>${label}</label>`).join('')}</div>
            <div id="privacy-note"></div>
            <button class="primary" id="submit-task-btn" type="submit" disabled>${icon('play',16)}开始分析</button>
            <small class="dim">默认使用基础配置。B7 仅适用于四个已训练机位的双路组合，任务不会改动历史评分。</small>
          </form></section>
        <section class="card" id="queue-panel"><div class="section-head"><h2>最近任务</h2><span class="tag" id="queue-count"></span></div>
          <div id="task-banner" aria-live="polite"></div><div id="task-list"></div><div id="plan"></div></section>
      </div><section class="card" id="history-panel"><div class="section-head"><h2>已保存结果</h2><div class="row">
        <select id="history-scope" aria-label="筛选已保存的任务"><option value="b101">双镜分析</option><option value="all">全部版本</option></select>
        ${btn('刷新列表','listHistory','compact','refresh')}</div></div><div id="history"></div></section>
    </div>`;
    $('task-form').onsubmit=submit;
    $('history-scope').onchange=historyList;
    C.b101.mount(task=>{
      watching=task.job_id;notice='';
      try{sessionStorage.setItem('courseWatch',watching)}catch{}
      s.tasks=[task,...s.tasks.filter(t=>t.job_id!==task.job_id)];
      renderQueue();pollTasks();
    });
    $('cfg-select').onchange=cfgInfo;
    $('preset-select').onchange=()=>{applyPresetDefaults();presetNote();previewTask()};
    $('sim-thresh-input').oninput=e=>$('sim-thresh-val').textContent=n(e.target.value);
    $('max-frames-input').oninput=()=>{clearTimeout(delayed);++configToken;busy=true;$('submit-task-btn').disabled=true;delayed=setTimeout(configs,300)};
    $('task-form').oninput=previewTask;
    $('task-form').onchange=()=>{privacyNote();presetNote();previewTask()};
    renderQueue();historyList();configs();pollTasks();
  };
  function renderExport(){
    const d=s.detail,a=d.summary,p=d.privacy_status;
    const types={tables:'数据表 · CSV',json:'结构化结果 · JSON',charts:'分析图 · PNG',videos:'逐路视频 · MP4'};
    const catalogs=Object.entries(types).map(([key,title])=>{
      const files=d.downloads[key]||[];
      return `<section class="card"><div class="section-head"><h2>${title}</h2>${tag(files.length+' 项')}</div>
        ${files.length?files.map(f=>`<a class="file" href="${esc(f.url)}" download data-run="${esc(d.run_id)}">
          ${icon('file',19)}<span>${esc(f.label.replace(/^cam_(\d+) /,'$1 号机位 · '))}<small>${esc(f.rel_path.split('/').at(-1))}</small></span><small>${f.size_kb>1024?n(f.size_kb/1024,1)+' MB':f.size_kb+' KB'}</small>${icon('down',17)}</a>`).join(''):
          empty(key==='videos'?'该任务没有保存视频':'没有保存此类文件')}</section>`;
    }).join('');
    $('content').innerHTML=`<div id="tab-export" class="stack">
      <section class="card export-head">
        <div><small class="dim">导出当前任务 · ${esc(d.run_id)}</small><h2 id="export-id" data-run="${esc(d.run_id)}">${esc(C.runName(d))}</h2>
          <p class="dim">${a.total_identities} 个匿名身份 · ${a.total_links} 条关联 · 输出目录 ${esc(p.storage_root)}</p></div>
        <a class="primary" id="zip-download-btn" href="${esc(d.export_zip_url)}" data-run="${esc(d.run_id)}" download>${icon('down')}下载报告 ZIP</a>
      </section>
      <section id="privacy-panel" class="card">
        <div class="section-head"><h2>隐私与使用范围</h2><div class="row">${tag('匿名 ID','good')}
          ${C.hasVideo(d)?tag(p.blur_head?'回放启用头部模糊':'回放未启用头部模糊',p.blur_head?'good':'amber'):tag('仅统计，无视频')}
          ${tag(p.retain_raw_crops?'保留原始裁剪':'未留存原始裁剪图',p.retain_raw_crops?'amber':'good')}</div></div>
        <p>报告 ZIP 是实验附件，含本任务的 JSON、CSV 和可用分析图，不含视频、独立裁剪文件和特征矩阵。图表可能含场景底图或行人图像，单文件可能含本机路径。仅限已获授权的课程组使用。</p>
        <p class="dim">本页仅导出当前任务。<button class="plain" data-tab="review">人工评测表</button>与<button class="plain" data-tab="evidence">B5 实验表</button>请到对应页面下载。</p>
      </section>
      <div id="download-catalog-grid" class="catalogs">${catalogs}</div></div>`;
  }
  document.addEventListener('click',e=>{
    const a=e.target.closest('a[data-run]');
    if(a&&(!C.valid()||a.dataset.run!==s.selected||!a.getAttribute('href').startsWith('/api/runs/'+s.selected+'/'))){
      e.preventDefault();C.alert('任务已切换，请在数据加载完成后重新下载。');
    }
  });
  Object.assign(actions,{
    configs,suggest:()=>{$('run-name-input').value=suggest();notice='';renderQueue()},
    historyJump:()=>$('history')?.closest('section')?.scrollIntoView({block:'start'}),
    listHistory:async()=>{await C.loadRuns(s.selected,true);historyList()},
    openRun:async el=>{
      const id=el.dataset.id;
      if(!s.runs.some(r=>r.run_id===id))await C.loadRuns(s.selected,true);
      if(!s.runs.some(r=>r.run_id===id)){C.alert('该结果暂时无法读取，请刷新列表。');return}
      const saved=s.runs.find(r=>r.run_id===id);
      C.selectRun(id);C.tab(saved.has_video?'sync':'analytics');
    }
  });
  renderers.export=renderExport;
})();
