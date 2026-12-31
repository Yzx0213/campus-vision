'use strict';
(()=>{
  const C=window.Campus, B=C.b101,{$,esc,state:s,tag,icon,btn,api,actions,renderers,n,table}=C;
  const fixed={auto:'自动判断',overlap:'同时拍到同一区域',transit:'依次经过两个区域',unspecified:'时差未知，仅比外观',selfmap:'无标定自动对齐',epipolar:'同步极线约束'};
  const gait={compare:'仅作对照',rerank:'尝试调整排序',off:'关闭步态'};
  const detector={detail:'远景增强',adaptive:'自动选取',standard:'标准'};
  const options=dict=>Object.entries(dict).map(([v,text])=>`<option value="${v}">${text}</option>`).join('');
  const input=(id,label,attrs)=>`<label class="field">${label}<input id="b101-${id}" ${attrs}></label>`;
  const select=(id,label,dict)=>`<label class="field">${label}<select id="b101-${id}">${options(dict)}</select></label>`;
  const peek=id=>$('b101-'+id);
  let submitting=false,capabilities=null,statusError=false;
  function name(){
    const dt=new Date(),id='b101_'+[dt.getMonth()+1,dt.getDate(),dt.getHours(),dt.getMinutes(),dt.getSeconds()].map(C.pad).join('');
    let v=id,i=1;
    while([...s.runs,...s.tasks].some(t=>t.run_id===v))v=id+'_'+i++;
    return v;
  }
  function fields(){
    const source=peek('source').value,mode=peek('mode').value;
    return {source,mode,detector:peek('detector').value,ranking:peek('ranking').value,gait:peek('gait').value,
      start_a:+peek('start-a').value,start_b:+peek('start-b').value,seconds:+peek('seconds').value,
      privacy:peek('privacy').value,sample_calibration:source==='sample'&&peek('cal').checked};
  }
  // Each problem names the control that can resolve it, even in a closed section.
  function validate(f){
    if(statusError)return ['', '无法检查本机分析环境，请重新读取。'];
    if(!capabilities)return ['', '正在检查本机分析环境…'];
    if(capabilities.cuda===false)return ['', '新分析需要 NVIDIA 显卡和 CUDA，已保存结果仍可回放。'];
    if(!capabilities.ready)return ['', '运行目录未接入。用更新包中的 03 连接 09_B101_Runtime 后再启动。'];
    const sample=f.source==='sample';
    if(sample&&!capabilities.sample)return ['source','本机没有内置样片，请选择本地视频。'];
    if(!sample){
      for(const k of ['a','b']){
        const file=peek(k).files[0];
        if(!file)return [k,(!peek('a').files.length&&!peek('b').files.length)?'请为 A、B 各选一段录像。':'请选择摄像头 '+k.toUpperCase()+' 的录像。'];
        if(!file.size||!/\.(mp4|avi|mov|m4v|webm|mkv)$/i.test(file.name))return [k,'摄像头 '+k.toUpperCase()+' 请选非空的 MP4、AVI、MOV、M4V、WebM 或 MKV 文件。'];
      }
    }
    if(!peek('seconds').validity.valid)return ['seconds','每路分析时长应为 0.1 至 300 秒。'];
    for(const k of ['a','b']){
      const input=peek('start-'+k);
      if(!input.validity.valid)return ['start-'+k,'摄像头 '+k.toUpperCase()+' 的开始时间不能留空或小于零。'];
      if(sample&&+input.value>=36)return ['start-'+k,'内置样片共 36 秒，开始时间必须小于 36 秒。'];
    }
    if(!sample){
      for(const k of ['calib_a','calib_b']){
        const f=peek(k).files[0];
        if(f&&(!/\.json$/i.test(f.name)||!f.size||f.size>1024*1024))return [k,'相机标定须为非空 JSON 文件，每份不超过 1 MB。'];
      }
      if(peek('calib_a').files.length!==peek('calib_b').files.length)return [peek('calib_a').files.length?'calib_b':'calib_a','请补齐两份相机标定，或点「清除标定」。'];
    }
    const calibrated=sample?f.sample_calibration:!!peek('calib_a').files.length;
    const calField=sample?'cal':'calib_a';
    if(calibrated&&['unspecified','selfmap'].includes(f.mode))return [calField,'当前的机位关系不使用标定，请取消标定或改为自动判断。'];
    if(f.mode==='epipolar'&&!calibrated)return [sample&&!capabilities.calibrated?'mode':calField,'同步极线约束需要成对的标定。没有标定时请选择自动判断。'];
    if(['overlap','transit'].includes(f.mode)&&f.ranking==='trained'&&!calibrated)return ['mode','该组合需要两路标定。无标定时可选择自动判断或固定规则。'];
    const id=peek('name').value.trim();
    if(!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(id)||id.includes('..')||id.endsWith('.'))return ['name','任务名称须以英文字母或数字开头，最多 64 位，可含短横线、下划线和单个非结尾的点。'];
    if(/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(id))return ['name','这个名称由系统保留，请换一个。'];
    if([...s.runs,...s.tasks.filter(t=>['queued','running'].includes(t.status))].some(t=>t.run_id.toLowerCase()===id.toLowerCase()))return ['name','已有同名任务，请点「换一个」生成新名称。'];
    return null;
  }
  function focusIssue(){
    const issue=validate(fields());
    if(!issue?.[0])return;
    const input=peek(issue[0]);
    if(peek('advanced').contains(input))peek('advanced').open=true;
    input.focus({preventScroll:true});input.scrollIntoView({block:'center'});
  }
  function plan(){
    if(!peek('form')||peek('form').hidden)return;
    const f=fields(),issue=validate(f),sample=f.source==='sample';
    const field=issue?.[0],warning=peek('warning');
    const last=peek('form').querySelector('[aria-invalid=true]');
    if(last&&last!==peek(field)){last.removeAttribute('aria-invalid');last.removeAttribute('aria-describedby')}
    if(field){
      peek(field).setAttribute('aria-invalid','true');
      peek(field).setAttribute('aria-describedby','b101-issue');
    }
    const message=issue?.[1]||'';
    if(peek('issue').textContent!==message)peek('issue').textContent=message;
    warning.hidden=!issue;peek('locate').hidden=!field;peek('retry').hidden=!statusError;
    const awaitingFile=['a','b'].includes(field)&&!peek(field).files.length;
    warning.classList.toggle('warn',!!issue&&!awaitingFile);
    peek('send').disabled=!!issue||submitting;
    const calibrated=sample?f.sample_calibration:!!(peek('calib_a').files.length&&peek('calib_b').files.length);
    const trim=sample&&Math.max(f.start_a,f.start_b)+f.seconds>36;
    const seconds=trim?Math.max(0,36-Math.max(f.start_a,f.start_b)):f.seconds;
    const time=peek('seconds').validity.valid?'每路 '+(+seconds.toFixed(3))+' 秒':'待填写';
    peek('trim').hidden=!trim;
    if(trim)peek('trim').textContent='内置样片共 36 秒，按两路共同可用的时长截取。';
    const adjusted=f.mode!=='auto'||f.detector!=='detail'||f.gait!=='compare'||f.ranking!=='trained'||f.start_a||f.start_b||calibrated;
    peek('advanced-label').textContent=adjusted?'已调整':'推荐设置';
    // The saved 10-second replay includes a masked scene. Do not offer it in track-only mode.
    peek('saved').hidden=!sample||f.privacy!=='masked'||!s.runs.some(r=>r.run_id==='b101_demo10'&&r.has_video&&C.schemeOf(r)==='b101');
    const rows=[['clock','分析范围',time+' · 最多 10 帧/秒'],
      ['cam','机位关系',fixed[f.mode]+(calibrated?' · 已选标定':'')],
      ['layers','匹配方式',detector[f.detector]+' · '+(f.ranking==='trained'?'模型排序':'固定规则')],
      ['track','步态',gait[f.gait]]];
    $('plan').innerHTML=`<div class="row between"><b>本次设置</b>${tag('本机处理','good')}</div><dl>${rows.map(([ic,k,v])=>`<div><dt>${icon(ic,15)} ${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
      <p class="dim">任务结束后自动删除输入副本。高置信配对自动合并，点人框即可双镜跟随。只需核对有疑点的候选。</p>`;
  }
  function mount(accepted){
    const classic=$('task-form'),owner=classic.parentElement;
    owner.id='build-tasks';
    classic.insertAdjacentHTML('beforebegin',`<form class="stack" id="b101-form" novalidate>
        <div class="field-grid b-input-head">
          ${select('source','视频来源',{sample:'内置样片 · 摄像头 6 和 7（各 36 秒）',upload:'选择两路本地视频'})}
          ${input('seconds','每路时长（秒）','type="number" min="0.1" step="any" max="300" value="10" required')}
        </div>
        <div id="b101-uploads" class="field-grid" hidden>${['a','b'].map(v=>input(v,'摄像头 '+v.toUpperCase(),'type="file" accept=".mp4,.avi,.mov,.m4v,.webm,.mkv"')).join('')}</div>
        <small class="dim" id="b101-trim" hidden></small>
        <div class="b-privacy">${select('privacy','回放隐私',{masked:'保留场景，遮挡行人头部',tracks:'仅显示轨迹和检测框，隐藏场景'})}
          <small class="dim" id="b101-privacy-note"></small>
        </div>
        <details id="b101-advanced">
          <summary>高级设置 <span id="b101-advanced-label"></span></summary>
          <div class="stack">
            <div class="field-grid">${input('start-a','A 开始时间（秒）','type="number" min="0" step="any" value="0" required')+input('start-b','B 开始时间（秒）','type="number" min="0" step="any" value="0" required')}</div>
            <div class="field-grid">${select('detector','行人检测',detector)+select('gait','步态参考',gait)}</div>
            <small id="b101-hint" class="dim"></small>
            <div class="field-grid b-rank-config">${select('mode','机位关系',fixed)+select('ranking','候选排序',{trained:'模型排序（学习权重）',fixed:'固定规则'})}</div>
            <small id="b101-mode-note" class="dim"></small>
            <div id="b101-example-cal"><label class="check"><input type="checkbox" id="b101-cal"> 使用样片配套标定</label></div>
            <div id="b101-cal-files" hidden><div class="row between"><b>相机标定（选填）</b><button type="button" id="b101-clear-cal" class="plain">清除标定</button></div>
              <div class="field-grid">${['a','b'].map(v=>input('calib_'+v,'标定 '+v.toUpperCase(),'type="file" accept=".json"')).join('')}</div>
              <small class="dim">两路起点要对齐。如有标定，请选择同一米制世界坐标系下包含 K、R、T、dist 的两份 JSON。没有则留空。</small></div>
            <div class="field"><label for="b101-name">任务名称</label><div class="row nowrap"><input id="b101-name" maxlength="64" value="${name()}" required><button type="button" class="compact" id="b101-suggest">${icon('refresh',15)} 换一个</button></div></div>
            <div class="row between"><button type="button" id="b101-defaults" class="plain">${icon('refresh',15)} 恢复推荐设置</button><button type="button" class="compact" id="b101-collapse">收起设置</button></div>
          </div>
        </details>
        <div id="b101-warning" class="note" hidden><span id="b101-issue" role="status"></span><button type="button" class="plain" id="b101-locate">定位</button><button type="button" class="plain" id="b101-retry">重新读取</button></div>
        <button class="primary" type="submit" id="b101-send" disabled>${icon('play',16)} 开始双镜分析</button>
        <div id="b101-saved" hidden>
          <div><b>已保存的双镜样片</b><small>前 10 秒带框回放，无需重新分析。</small></div>
          <button type="button" class="compact" data-action="openRun" data-id="b101_demo10">${icon('screen',15)} 直接回放</button>
        </div>
      </form>`);
    const form=peek('form'),refresh=owner.querySelector('[data-action="configs"]');
    let userRanking='trained';
    function active(use){
      classic.hidden=use;form.hidden=!use;refresh.hidden=use;
      peek('new').hidden=use;peek('legacy').hidden=!use;
      $('build-heading').textContent=use?'新建双镜分析':'旧版分析预设';
      if(use)update();else classic.dispatchEvent(new Event('input'));
    }
    peek('new').onclick=()=>active(true);peek('legacy').onclick=()=>active(false);
    peek('suggest').onclick=()=>{peek('name').value=name();plan()};
    peek('locate').onclick=focusIssue;
    peek('collapse').onclick=()=>{peek('advanced').open=false;peek('advanced').querySelector('summary').focus()};
    function clearCalibration(){
      peek('calib_a').value='';peek('calib_b').value='';
    }
    peek('clear-cal').onclick=()=>{clearCalibration();update()};
    peek('defaults').onclick=()=>{
      peek('start-a').value=peek('start-b').value='0';
      peek('detector').value='detail';peek('gait').value='compare';
      peek('mode').value='auto';userRanking=peek('ranking').value='trained';
      if(peek('source').value==='sample')peek('cal').checked=false;else clearCalibration();
      update();
    };
    function update(){
      const sample=peek('source').value==='sample';
      peek('uploads').hidden=peek('cal-files').hidden=sample;peek('example-cal').hidden=!sample;
      for(const v of ['a','b','calib_a','calib_b'])peek(v).disabled=sample;
      const mode=peek('mode').value,transit=mode==='transit';
      const calibrated=sample?peek('cal').checked:!!(peek('calib_a').files.length&&peek('calib_b').files.length);
      const ranking=peek('ranking'),lock=['unspecified','epipolar'].includes(mode)||transit&&!calibrated;
      if(!ranking.disabled)userRanking=ranking.value;
      ranking.disabled=lock;ranking.value=lock?'fixed':userRanking;
      peek('cal').disabled=!sample||!capabilities?.calibrated;
      peek('privacy-note').textContent=peek('privacy').value==='tracks'?'回放只保留编号、框和路径。请使用已获授权的录像。':'仅遮挡已跟踪目标的头部，仍可能漏检。请使用已获授权的录像。';
      peek('hint').textContent=peek('gait').value==='compare'?'默认只对照走路特征。采样不足 24 帧或每秒不足 10 帧时跳过。':
        peek('gait').value==='rerank'?'只对步态证据充足的候选调整排序。请核对调整前后的首选。':'本次跳过步态比较。';
      peek('mode-note').textContent=transit?
        (calibrated?'将结合标定比较轨迹端点和方向。':'未提供双路标定，已选择固定规则，按外观和时间查找。')+
        '两段录像应覆盖同一段实际时间，留足通行时间。时差未知时请选择「时差未知，仅比外观」。':
        lock?'当前机位关系只支持固定规则。切回自动判断即可选择其他排序方式。':
        mode==='auto'&&calibrated?'带标定的自动模式按视野重叠处理。若是前后经过两处，请改选「依次经过两个区域」。':
        '自动判断无需标定。若行人先后经过两处，可选「依次经过两个区域」。';
      peek('clear-cal').disabled=!peek('calib_a').files.length&&!peek('calib_b').files.length;
      plan();
    }
    form.oninput=update;form.onchange=update;active(true);
    async function checkStatus(){
      statusError=false;capabilities=null;plan();
      try{
        const data=await api('/api/b101/status');
        if(!form.isConnected)return;
        capabilities=data;
        if(!data.sample)peek('source').value='upload';
        if(!data.calibrated)peek('cal').checked=false;
        update();
      }catch{if(form.isConnected){statusError=true;plan()}}
    }
    peek('retry').onclick=checkStatus;checkStatus();
    form.onsubmit=async e=>{
      e.preventDefault();
      if(submitting||!form.isConnected)return;
      if(validate(fields())){plan();focusIssue();return}
      const config=fields(),data=new FormData();
      data.set('settings',JSON.stringify(config));data.set('run_name',peek('name').value.trim());
      if(config.source==='upload')for(const k of ['a','b','calib_a','calib_b'])if(peek(k).files.length)data.set(k,peek(k).files[0]);
      submitting=true;peek('send').disabled=true;peek('send').textContent='正在提交到本机…';C.alert();
      try{
        const {task}=await api('/api/tasks/b101',{method:'POST',body:data});
        if(form.isConnected){const next=name();peek('name').value=next===task.run_id?next+'_1':next}
        accepted(task);
        $('task-banner')?.scrollIntoView({block:'nearest'});
      }catch(err){C.alert(err.message)}
      finally{
        submitting=false;
        if(form.isConnected)peek('send').innerHTML=icon('play',16)+' 开始双镜分析';
        plan()
      }
    };
  }
  function stats(d){
    const {meta:m,proposals:p}=d.b101,compared=p.filter(o=>['same','different'].includes(o.state)).length;
    const edited=B.markers?.prepare(d),reviewed=edited&&(edited.cuts.size||edited.marks.size);
    const q=B.decisions(B.book(d)),totals=reviewed?B.markers.packet(d).zones.map(z=>z.tracks[9]):m.track_counts;
    return C.metrics([
      ['双路视频',n(m.seconds,1)+' 秒',m.frames*2+' 帧合计 · '+n(m.sample_rate,1)+' 帧/秒','cam'],
      ['单镜轨迹',totals.join(' / '),reviewed?'机位 A / B · 含人工修正':'机位 A / B · 各自编号','track'],
      ['跨镜匹配',q.matched.length+' 组','自动 '+q.automatic.length+' · 人工 '+q.good.length+' · 待核对 '+q.review.length,'link'],
      ['步态可比较',compared+' 次',gait[m.gait],'layers']]);
  }
  function controls(d){
    return `<button type="button" data-action="b101Quality" title="查看跟踪与步态质量">${icon('chart',15)} 输入质量</button><button type="button" data-tab="matches">${icon('link',15)} 双镜对比</button><button type="button" id="b-pick-toggle" data-action="b101Pick" aria-pressed="false" title="在两路画面各选一人，确认或更正配对">${icon('review',15)} 画面纠错</button>`
  }
  function help(id){
    const name={sync:'跟踪与匹配',matches:'跨镜匹配与复核',analytics:'区域人数与停留',export:'任务与复核结果',overview:'新视频分析',b101:'评测口径'};
    C.modal(name[id],`<section class="page-notes"><p>B10.1 · 本地双镜分析</p><dl>
      <div><dt>新任务</dt><dd>把视频来源切换为「选择两路本地视频」，分别选择两个摄像头的录像，设置时长和回放隐私，点「开始双镜分析」。默认从两段录像开头开始。高级设置可调整起始时间、机位关系、标定和任务名。</dd></div>
        <div><dt>回放</dt><dd>点 A 或 B 的人框，从当前时刻联动另一机位。同一 G 编号表示已匹配，青色为自动匹配，绿色为人工确认。蓝色和橙色为候选预览，不合并身份。拖动进度条会暂停并保留跟随，目标重新出现时自动高亮。点画面内的时间按钮可跳到观测帧，点「退出跟随」取消选中。空格播放或暂停，左右键切换观测帧，F 进入专注回放。</dd></div>
        <div><dt>跟错人</dt><dd>选中行人，点「拆分轨迹」，核对换人后的第一帧。人工确认保留在前段，原自动匹配失效，回放自动跟随后段的新编号。点「重新匹配」按片段外观查另一机位，核对后再确认。选中任一段可撤销拆分。换电脑时先导入单镜修正表，再导入复核表。下载的原版视频保留分析时的标注。</dd></div>
      <div><dt>步态</dt><dd>默认仅对照走路特征，不调整候选顺序。选择「尝试调整排序」后，证据充分时才会调整。帧率过低、片段过短或遮挡时可能跳过。</dd></div>
      <div><dt>画面纠错</dt><dd>点「画面纠错」，在两路各选一个人框。可拖动时间轴寻找另一路的人，也能从全部轨迹中改选。已有配对时请先核对替换范围。按 Esc 退出。</dd></div>
        <div><dt>补框</dt><dd>在「补框」中选编号或新建行人，拖框后保存。点「向后试跟」预览最多 2 秒，核对终点再保存，也能自己画终点。勾选后按两端估算中间位置，仅用于回放。点「重新匹配」查另一机位。可从「已补画面」重画、删除或撤销，刷新后仍可重画和删除。换电脑可导出单镜修正表。</dd></div>
      <div><dt>双镜对比</dt><dd>「同时可见」按各自分析起点的相对时间对齐。「各自全程」按进度对照。「离开与到达」比较左侧轨迹末段与右侧开头。后两种模式两边时间可能不同。点击摄像头名称可跳至首次出现。</dd></div>
      <div><dt>自动匹配</dt><dd>两路须互为原始首选。系统检查外观、轨迹连续性和相近候选。共同出现时，会结合连续观测和移动情况。接力时，会核对离开与到达的间隔。有可靠标定时还可比较地面位置或通行方向。双镜对比下方可展开「查看匹配依据」。相似度不代表概率，步态对照不改选。误配可排除或改配。</dd></div>
      <div><dt>人工确认</dt><dd>判断保存在本浏览器，交换左右机位后仍有效。本页会话可撤销最近 50 步，刷新后可清除单对判断。人工判断优先，排除或暂不确定会暂停该对自动匹配，清除判断后重新计算。用复核表 CSV 交接，原模型输出保留。</dd></div>
      <div><dt>统计</dt><dd>各机位独立统计，插值框不计入。1 人停留 10 秒即为 10 人秒。远处目标可能漏检。62 题盲审来自独立的固定样本，不能用来估计新视频准确率。</dd></div></dl></section>`);
  }
  function legacyHint(tab){
    const host=$('content');
    const node=document.createElement('div');node.className='b-history-hint';
    node.innerHTML=`<span>${tab==='review'?'此页是历史广场评测。':'此页保留历史基线。'}</span><button class="plain" data-tab="b101">查看 B10.1 评测与 62 题盲审 ${icon('right',14)}</button>`;
    host.prepend(node);
  }
  Object.assign(B,{fields,plan,mount,stats,controls,help,legacyHint,gait,detector,fixed});
})();
