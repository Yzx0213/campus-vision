'use strict';
(() => {
  const C=window.Campus, {$,state:s,esc,icon,btn,empty,api,alert,actions,renderers}=C;
  const tabs={
    sync:['多路回放','screen','回放'],matches:['跨镜关联与纠错','link','关联'],
    analytics:['轨迹与客流','track','轨迹'],review:['历史评测 · 52 对','review','评测'],
    evidence:['基线实验指标','chart','指标'],b101:['B10.1 实验与盲审','layers','实验'],overview:['分析任务','tasks','任务'],
    export:['结果导出','down','导出']
  };
  const primary=['overview','sync','matches','analytics','export'],archive=['b101','evidence'];
  const nav=[...primary,...archive],independent=['overview',...archive];
  const narrow=matchMedia('(max-width:760px)');
  let controller;
  function navItem(id){
    const [name,ic,short]=tabs[id];
    return `<button type="button" data-tab="${id}" aria-label="${name}" title="${name}">${icon(ic,18)}<span class="long">${name}</span><span class="short">${short}</span></button>`;
  }
  function showArchive(open){
    $('nav-archive-toggle').setAttribute('aria-expanded',String(open));
    $('nav-archive').hidden=!open;
  }
  function showMore(open){
    $('nav-more').setAttribute('aria-expanded',String(open));
    $('nav-extras').hidden=narrow.matches&&!open;
  }
  function syncLayout(){
    showMore(false);
    showArchive(narrow.matches||archive.includes(s.tab));
  }
  function menu(){
    const guide=document.querySelector('button.guide'),diagnosis=document.querySelector('.b9link');
    $('navigation').innerHTML=`<span class="nav-label">视频分析</span>${primary.map(navItem).join('')}
      <button type="button" id="nav-more" aria-expanded="false" aria-controls="nav-extras" aria-label="更多功能">${icon('layers',18)}更多</button>
      <div id="nav-extras">
        <span class="nav-label">演示与实验</span>
        <button type="button" id="nav-demo" data-action="demoPair" hidden>${icon('split',18)}<span></span></button>
        <button type="button" id="nav-relay" data-action="demoRelay" title="16、17 号机位 · 查看先后出现的跨镜候选" hidden>${icon('track',18)}<span>接力案例</span></button>
        <button type="button" id="nav-archive-toggle" aria-expanded="false" aria-controls="nav-archive" aria-label="实验与历史" title="实验与历史">${icon('chart',18)}<span>实验与历史</span>${icon('right',14)}</button>
        <div id="nav-archive" hidden>${archive.map(navItem).join('')}</div>
      </div>`;
    $('nav-demo').before(guide);
    if(diagnosis)$('nav-archive').append(diagnosis);
    $('nav-more').onclick=()=>showMore($('nav-extras').hidden);
    $('nav-archive-toggle').onclick=()=>showArchive($('nav-archive').hidden);
    syncLayout();
    narrow.addEventListener('change',syncLayout);
    document.addEventListener('click',e=>{
      if(narrow.matches&&!e.target.closest('#nav-more'))showMore(false);
    });
    document.addEventListener('focusin',e=>{
      if(narrow.matches&&!e.target.closest('#navigation'))showMore(false);
    });
    const pick=document.querySelector('.switcher');
    pick.innerHTML=icon('search',17)+'<span>快速跳转</span><kbd>Ctrl K</kbd>';pick.title='快速跳转 (Ctrl+K)';
    document.querySelector('.jump-mini').innerHTML=icon('search');
    guide.innerHTML=icon('guide')+'<span>演示指引</span>';
    guide.title='课堂演示指引';
    document.querySelector('.picker-label').innerHTML=icon('layers',16)+'<span>任务</span>';
    reflect();
    $('modal-close').innerHTML=icon('close');
    $('page-help').innerHTML=icon('guide',16)+'<span>本页说明</span>';
    $('refresh-btn').innerHTML=icon('refresh');
    $('export-shortcut').innerHTML=icon('down',16)+'<span>导出</span>';
  }

  const doc=document.documentElement;
  function savePref(name,value){try{localStorage.setItem('cv11.'+name,value)}catch{}}
  function reflect(){
    const folded=doc.classList.contains('fold'),dark=doc.dataset.theme==='dark';
    const themeText=dark?'切换至浅色':'切换至深色',railText=folded?'展开侧栏':'收起侧栏';
    const b=$('rail-toggle');
    b.setAttribute('aria-expanded',String(!folded));b.title=railText;
    b.setAttribute('aria-label',railText);b.innerHTML=icon('collapse',18);
    for(const theme of document.querySelectorAll('[data-action="theme"]')){
      theme.setAttribute('aria-label',themeText+'模式');theme.title=themeText+'模式';
      theme.innerHTML=icon(dark?'sun':'moon')+(theme.classList.contains('theme')?'<span>'+themeText+'</span>':'');
    }
  }
  matchMedia('(max-width: 1099px)').addEventListener('change',e=>{
    try{if(localStorage.getItem('cv11.fold'))return}catch{}
    doc.classList.toggle('fold',e.matches);reflect();
  });
  function chooser(onlyHistory=false){
    C.pause();C.b101?.stop();
    const runs=onlyHistory?s.runs.filter(r=>C.schemeOf(r)!=='b101'):s.runs;
    const list=onlyHistory?[]:[
      ...nav.map(id=>({label:tabs[id][0],detail:'功能',ic:tabs[id][1],tab:id})),
      {label:'课堂演示指引',ic:'guide',detail:'帮助',guide:true},
    ];
    if(!onlyHistory&&demoPair())list.push({label:demoPair().label,ic:'split',detail:'演示',example:true});
    list.push(...runs.map(r=>({label:C.runName(r),detail:r.has_video?'视频回放':'仅统计',ic:r.has_video?'cam':'chart',run:r.run_id,media:r.has_video})));
    C.modal(onlyHistory?'历史任务':'快速跳转',`<div class="chooser"><label class="quick-input">${icon('search')}<input aria-label="搜索页面或任务" id="quick-search" type="search" autocomplete="off" placeholder="${onlyHistory?'搜索历史任务或机位':'输入页面名称或任务名'}"></label>
      <div id="quick-result" role="group" aria-label="可跳转页面与任务"></div>
      <div class="quick-hint"><span>↑ ↓ 选择　↵ 打开</span><span>Esc 关闭</span></div></div>`);
    const search=$('quick-search'),result=$('quick-result');
    let items=[],index=0;
    function go(i){
      const item=items[i];
      if(!item)return;
      $('modal').close();
      if(item.guide){actions.guide();return}
      if(item.example){actions.demoPair();return}
      if(item.tab){switchTab(item.tab);return}
      if(item.run){
        if(!s.runs.find(r=>r.run_id===item.run))return;
        if(!C.valid()||item.run!==s.selected)C.selectRun(item.run);
        switchTab(onlyHistory&&(item.media||s.tab!=='sync')?s.tab:item.media?'sync':'analytics');
      }
    }
    function highlight(i){
      if(!items.length)return;
      index=(i+items.length)%items.length;
      [...result.children].forEach((el,n)=>el.classList.toggle('current',n===index));
      result.children[index]?.scrollIntoView({block:'nearest'});
    }
    function filter(){
      const q=search.value.trim().toLowerCase();
      items=list.filter(e=>[e.label,e.detail,e.tab||'',e.run||'',e.run&&e.run===s.demoAlias?'local_demo':''].some(a=>a.toLowerCase().includes(q)));
      result.innerHTML=items.length?items.map((e,i)=>`<button type="button" data-pos="${i}">${icon(e.ic,17)}<span>${esc(e.label)}</span><small>${e.detail}</small></button>`).join(''):empty('没找到匹配项','可尝试“评测”或“走廊”。');
      highlight(0);
    }
    search.oninput=filter;
    search.onkeydown=e=>{
      if(!items.length||e.isComposing)return;
      if(e.key==='Enter'){e.preventDefault();go(index)}
      if(e.key==='ArrowUp'||e.key==='ArrowDown'){
        e.preventDefault();highlight(index+(e.key==='ArrowDown'?1:-1));
      }
    };
    result.onclick=e=>{const target=e.target.closest('[data-pos]');if(target)go(+target.dataset.pos)};
    result.onfocusin=e=>{if(e.target?.dataset.pos!=null)highlight(+e.target.dataset.pos)};
    filter();search.focus();
  }
  Object.assign(actions,{
    switcher:()=>chooser(),
    rail:()=>{const yes=doc.classList.toggle('fold');savePref('fold',yes?'yes':'no');reflect()},
    theme:()=>{doc.dataset.theme=doc.dataset.theme==='dark'?'light':'dark';savePref('theme',doc.dataset.theme);reflect()}
  });
  function valid(){
    return !!s.detail && !s.loading && !s.error && s.detail.run_id===s.selected &&
      $('run-select').value===s.selected;
  }
  C.valid=valid;
  function header(){
    const name=s.detail?.b101?'跨镜关联与纠错':'跨镜关联';
    const link=$('navigation').querySelector('[data-tab="matches"]');
    link.querySelector('.long').textContent=link.title=name;link.setAttribute('aria-label',name);
    for(const node of document.querySelectorAll('nav [data-tab]')){
      if(node.dataset.tab===s.tab)node.setAttribute('aria-current','page');
      else node.removeAttribute('aria-current');
    }
    const archived=archive.includes(s.tab);
    if(archived)showArchive(true);
    $('nav-more').classList.toggle('on-archive',archived);
    $('nav-archive-toggle').classList.toggle('on-archive',archived);
    const assessment=['review','evidence'].includes(s.tab);
    $('title').textContent=s.tab==='matches'&&!s.detail?.b101?'跨镜关联':tabs[s.tab][0];
    $('page-help').title=$('title').textContent+'使用说明（?）';
    document.title=$('title').textContent+' · 校园视迹';
    $('run-tools').hidden=independent.includes(s.tab);
    $('review-tools').hidden=!assessment;
    $('dataset-badge').textContent=assessment?(s.tab==='review'?'SCOUT · 广场测试':'SCOUT · B5 / B6 / B7'):
      s.tab==='overview'?'本机队列':s.tab==='b101'?'封存评测':valid()?C.scene(s.detail):s.loading?'读取中':'尚未选择';
    $('export-shortcut').hidden=s.tab==='export';
    $('export-shortcut').disabled=!valid();
    $('refresh-btn').classList.toggle('loading',s.loading);
  }
  function draw(){
    C.b101?.stop();
    C.disposePlayer();
    s.page++;
    header();
    if(!independent.includes(s.tab)&&!valid()){
      $('content').innerHTML=s.loading?'<div class="loading-view"><i></i>正在读取任务…</div>':
        empty(s.error?'任务读取失败':'暂无可用结果',s.error||'打开「分析任务」，选择内置样片或两段本地视频。',
        s.error?btn('重新读取','refresh','primary','refresh'):'<button data-tab="overview" class="primary">创建任务</button>');
      return;
    }
    renderers[s.tab]();
  }
  function switchTab(id,top=true){
    if(id==='review')id='b101';
    if(!Object.hasOwn(tabs,id))id='sync';
    if(narrow.matches)showMore(false);
    if(archive.includes(s.tab)&&!archive.includes(id)&&!narrow.matches)showArchive(false);
    if(id!=='sync')C.setFocus?.(false);
    document.body.dataset.view=id;
    if($('modal').open)$('modal').close();
    s.tab=id;alert();
    if(location.hash!=='#'+id)history.replaceState(null,'','#'+id);
    draw();
    if(top)window.scrollTo(0,0);
  }
  C.tab=switchTab;
  function invalidate(){
    controller?.abort();
    s.request++;
    C.setFocus?.(false);
    s.loading=true;s.detail=null;s.error='';s.frame=0;s.mode='global';s.epoch++;
    if(!independent.includes(s.tab)){
      if($('modal').open)$('modal').close();
      alert();draw();
    }else header();
  }
  // History remains selectable by deep link or by ID. Only the current legacy task
  // stays in the compact menu. The full list is searchable from its last entry.
  function reflectOptions(active){
    const hidden=$('run-older');
    if(!hidden)return;
    const current=[...hidden.children].find(o=>o.value===active);
    hidden.hidden=!current;
    for(const option of hidden.children)option.hidden=option!==current;
  }
  function setOptions(preferred){
    const list=s.runs;
    const active=list.find(r=>r.run_id===preferred)||C.preferredReplay(list)||list[0];
    const options=rows=>rows.map(r=>'<option value="'+esc(r.run_id)+'">'+esc(C.runLabel(r))+'</option>').join('');
    const modern=list.filter(r=>C.schemeOf(r)==='b101'),older=list.filter(r=>C.schemeOf(r)!=='b101');
    $('run-select').innerHTML=!list.length?'<option value="">暂无结果</option>':
      modern.length&&older.length>5?`<optgroup label="双镜分析">${options(modern)}</optgroup>
      <optgroup id="run-older" label="当前历史任务">${options(older)}</optgroup>
      <option value="">查看历史任务（${older.length}）…</option>`:options(list);
    reflectOptions(active?.run_id);
    const example=demoPair();
    $('nav-demo').hidden=!example;
    $('nav-relay').hidden=!hasRelay();
    if(example){
      $('nav-demo').querySelector('span').textContent=example.label;
      $('nav-demo').title=example.tip;
      $('nav-demo').setAttribute('aria-label',example.label);
    }
    $('run-select').disabled=!list.length;
    $('run-select').value=active?.run_id||'';
    C.updateHistory?.();
    return $('run-select').value;
  }
  // A copied link must reopen this result. Bare URLs always use the available default.
  function rememberRun(id){
    const url=new URL(location.href);
    // A frame bookmark belongs to one run. Do not transfer it to a fallback scene.
    const frame=url.searchParams.get('frame');
    if(frame!==null){
      const within=Object.values(s.detail.cameras).some(cam=>cam.media[s.mode]&&
        Number(frame)<(cam.frame_timestamps_sec?.length||cam.processed_frames||0));
      if(url.searchParams.get('run')===id&&/^(0|[1-9][0-9]*)$/.test(frame)&&within)s.frame=Number(frame);
      else url.searchParams.delete('frame');
    }
    if(url.searchParams.get('run')!==id){
      for(const k of ['pair','follow','query','peer'])url.searchParams.delete(k);
    }
    if(id)url.searchParams.set('run',id);
    else url.searchParams.delete('run');
    if(url.href!==location.href)history.replaceState(history.state,'',url);
  }
  async function selectRun(id){
    ++s.listing;
    invalidate();
    const seq=s.request;
    s.selected=id;
    reflectOptions(id);
    $('run-select').value=id;
    $('run-select').title=$('run-select').selectedOptions[0]?.textContent||'';
    if(!id){
      s.loading=false;
      if(!independent.includes(s.tab))draw();else header();
      return;
    }
    controller=new AbortController();
    try{
      const detail=await api('/api/runs/'+encodeURIComponent(id),{signal:controller.signal});
      if(seq!==s.request||id!==s.selected||$('run-select').value!==id)return;
      if(detail.run_id!==id)throw Error('结果与所选任务不一致，已阻止显示和导出。');
      s.detail=detail;
      const cams=Object.values(detail.cameras);
      s.mode=cams.some(x=>x.media.global)?'global':'local';
      if(!cams.some(x=>x.media[s.mode]))s.mode='global';
      const first=cams[0];
      if(C.scene(detail)==='合成演示'&&first?.processed_frames>40)s.frame=30;
      rememberRun(id);
    }catch(e){
      if(seq!==s.request||e.name==='AbortError')return;
      s.error=e.message;s.detail=null;
    }finally{
      if(seq===s.request){
        s.loading=false;
        if(!independent.includes(s.tab))draw();else header();
      }
    }
  }
  async function loadRuns(preferred,background=false){
    if(background&&s.loading)return;
    const token=++s.listing;
    if(!background)invalidate();
    try{
      const data=await api('/api/runs');
      if(token!==s.listing)return;
      const catalog=C.replayList(data.runs);
      s.runs=catalog.runs;
      s.demoAlias=catalog.alias;
      const wanted=background?s.selected:preferred;
      const requested=wanted==='local_demo'&&catalog.alias?catalog.alias:wanted;
      const id=setOptions(requested);
      if(background&&id===s.selected&&s.detail)return;
      const initial=!!openReplayBookmark;
      openReplayBookmark=false;
      await selectRun(id);
      if(initial&&!background&&valid()&&id===s.selected)C.followUI.openBookmark(s.detail);
      if(!background&&requested&&id!==requested&&valid()&&id===s.selected){
        alert('当前电脑没有所选任务。已打开“'+C.runLabel(s.runs.find(r=>r.run_id===id))+'”。');
      }
    }catch(e){
      if(token!==s.listing||background)return;
      s.loading=false;s.error=e.message;s.detail=null;
      if(!independent.includes(s.tab))draw();else header();
    }
  }
  Object.assign(C,{selectRun,loadRuns});
  async function health(){
    try{
      const h=await api('/api/health');
      $('service').textContent='本机服务正常';
      $('service').previousElementSibling.className='led';
      $('health-pill').textContent=h.gpu?.cuda_available?h.gpu.name.replace('NVIDIA GeForce ','')+' · CUDA '+h.gpu.cuda_version:'CPU 模式';
      $('health-pill').title=h.gpu?.name||'CPU';
    }catch{
      $('service').textContent='服务连接中断';$('health-pill').textContent='请重新启动课程版';
      $('service').previousElementSibling.className='led off';
    }
  }
  function hasRelay(){
    return s.runs.some(r=>r.run_id==='b101_relay1617'&&r.has_video&&C.schemeOf(r)==='b101');
  }
  function demoPair(){
    const playable=id=>s.runs.some(r=>r.run_id===id&&r.has_video&&C.schemeOf(r)==='b101');
    if(playable('b101_new34_15s'))return {
      run:'b101_new34_15s',id:'A015',target:'B015',label:'纠错案例',
      tip:'3、4 号机位 · A015 的原首选为 B015，可核对第 2 名 B008。'
    };
    if(playable('b101_demo10'))return {
      run:'b101_demo10',id:'A003',target:'B004',label:'双镜示例',
      tip:'6、7 号机位 · 在双镜画面中对比 A003 与 B004。'
    };
    return null;
  }
  Object.assign(actions,{
    demoRelay:async()=>{
      if(!hasRelay())return alert('当前电脑没有 16、17 号机位回放。');
      const run='b101_relay1617',from=s.tab;
      C.pause();C.b101?.stop();
      if($('modal').open)$('modal').close();
      if(!valid()||s.selected!==run)await selectRun(run);
      if(!valid()||s.selected!==run||s.tab!==from)return;
      // Bookmark only the source observation. Normal decisions, including
      // any existing rejections, determine the opposite camera and the rank.
      if(s.detail.b101?.packet!=='1d6a3b6ac4d5ee27f7b919b1'){
        switchTab('sync');return alert('这份回放已更新，请点画面中的行人查看候选。');
      }
      s.frame=600;switchTab('sync');
      C.followUI.start('A020',{frame:600,playing:false});
    },
    demoPair:async()=>{
      const pair=demoPair();
      if(!pair){alert('本机未找到演示样片。请在「分析任务」选择现有结果。');return}
      C.pause();C.b101?.stop();
      if($('modal').open)$('modal').close();
      const from=s.tab;
      if(!valid()||s.selected!==pair.run)await selectRun(pair.run);
      if(!valid()||s.selected!==pair.run||s.tab!==from)return;
      const d=s.detail;
      if(![pair.id,pair.target].every(id=>d.b101?.tracks.some(t=>t.id===id))){
        alert('当前任务没有示例中的轨迹，请选择其他行人。');return
      }
      // A direct demo request may reopen the original pair after rejection.
      // This is an inspection, never a vote or an automated assignment.
      C.b101.selection={run:pair.run,packet:d.b101.packet,id:pair.id,target:pair.target,explicit:true};
      switchTab('matches');
    },
    refresh:()=>{loadRuns(s.selected);health()},
    close:()=>$('modal').close(),dismiss:()=>alert(),
    guide:()=>{
      C.pause();C.b101?.stop();
      const example=demoPair();
      const steps=[
          ['sync','跟随一名行人','双镜任务中，高置信配对自动共享 G 编号。点人框直接跟随，疑点可核对，误配可解除或更换。'],
          ...(hasRelay()?[['demoRelay','接力案例','在 16 号机位查看 A020，点另一画面的时间按钮，跳到 17 号机位有记录的时刻。两镜之间不补画轨迹。']]:[]),
        example?['demoPair',example.label,example.tip+' 打开案例只切换画面，保留已做的判断。']:
          ['matches','跨镜核对','对比两路画面，核对人物外观和出现时间。'],
        ['analytics','查看区域人数','选机位和区域，查看人数曲线与停留分布。不同机位分别统计。'],
        ['b101','解释识别效果','查看新机位测试、步态对照和 62 对盲审。实验结果独立于当前任务。'],
        ['export','导出当前任务','B10.1 的人工判断和跨镜轨迹需单独下载，报告 ZIP 只含模型结果。'],
        ['overview','分析新视频','打开已有结果或选择两段获授权的视频，设置分析时长后提交。']
      ];
      C.modal('课堂演示指引','<div class="guide-list">'+steps.map(([key,title,text],i)=>
          `<button ${['demoPair','demoRelay'].includes(key)?'data-action':'data-tab'}="${key}"><i>${C.pad(i+1)}</i><span><b>${esc(title)}</b><small>${esc(text)}</small></span>${icon('right')}</button>`
      ).join('')+'</div>');
    }
  });
  document.querySelector('.skip').onclick=e=>{
    e.preventDefault();$('content').focus();$('content').scrollIntoView({block:'start'});
  };
  $('run-select').onchange=e=>{
    if(e.target.value)return selectRun(e.target.value);
    e.target.value=s.selected||'';
    chooser(true);
  };
  document.addEventListener('click',e=>{
    const el=e.target.closest('[data-tab],[data-action]');
    if(!el||el.disabled)return;
    if(el.dataset.tab){switchTab(el.dataset.tab);return}
    const handler=actions[el.dataset.action];
    if(handler)Promise.resolve().then(()=>handler(el,e)).catch(err=>alert(err.message));
  });
  $('modal').addEventListener('close',()=>{if(!$('modal').open)$('modal-body').replaceChildren()});
  document.addEventListener('keydown',e=>{
    if(e.isComposing)return;
    if(e.key==='Escape'&&narrow.matches&&!$('nav-extras').hidden){
      e.preventDefault();showMore(false);$('nav-more').focus();return;
    }
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!e.altKey){
      if(!$('modal').open){e.preventDefault();chooser()}
      return;
    }
    if(e.ctrlKey||e.altKey||e.metaKey)return;
    if((e.key==='?'||e.key==='？'||(e.shiftKey&&e.code==='Slash'))&&!$('modal').open&&!e.target.closest('input,textarea,select,[contenteditable]')){
      e.preventDefault();if(!e.repeat)actions.pageHelp();return;
    }
    if(e.key==='Escape'&&!$('modal').open&&C.b101?.picking?.()){e.preventDefault();C.b101.finishPick();return}
    if(e.key==='Escape'&&!$('modal').open&&doc.classList.contains('cinema')){
      e.preventDefault();C.setFocus(false);return;
    }
    if(!$('modal').open&&e.key.toLowerCase()==='f'&&s.tab==='sync'&&valid()&&!e.target.closest('input:not([type=range]),textarea,select,[contenteditable]')){
      e.preventDefault();if(!e.repeat)C.setFocus(!doc.classList.contains('cinema'));return;
    }
    if($('modal').open){C.modalKey?.(e);return}
    if(e.target.closest('select,input,textarea,button,a,[contenteditable]'))return;
    if(s.tab==='matches'&&valid()&&s.detail.b101){
      const action={ArrowRight:'b-next',ArrowLeft:'b-prev',' ':'b-play'}[e.key];
      if(action&&$(action)){e.preventDefault();if(action!=='b-play'||!e.repeat)$(action).click()}
    }
    if(s.tab==='sync'&&valid()){
      const name={ArrowRight:'next',ArrowLeft:'prev',' ':'play'}[e.key];
      if(name){e.preventDefault();if(name!=='play'||!e.repeat)actions[name]()}
    }
  });
  document.addEventListener('error',e=>{
    const img=e.target;
    if(img.tagName==='IMG'&&img.closest('#modal-body,.association')){
      const msg=document.createElement('p');msg.className='note warn';msg.textContent='图片暂时无法读取，请检查任务资源。';
      img.parentElement.querySelector('.track-point')?.remove();
      img.replaceWith(msg);
    }
  },true);
  window.addEventListener('hashchange',()=>switchTab(location.hash.slice(1)));
  document.addEventListener('visibilitychange',()=>{if(document.hidden){C.pause();C.story.stop()}});
  menu();
  s.loading=true;
  switchTab(location.hash.slice(1),false);
  const requested=new URLSearchParams(location.search).get('run');
  let openReplayBookmark=true;
  loadRuns(requested);health();C.pollTasks();
  setInterval(()=>{if(!document.hidden)health()},30000);
})();
