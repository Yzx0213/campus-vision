'use strict';
(() => {
  const C=window.Campus, {$,esc,state:s,n,time,icon,tag,btn,empty,note,table,camNo,camLabel,camName,renderers,actions}=C;
  let pending=null,timer,urls=[],ref=[],streams=[],status='idle',nextAt=0;
  let journey=null;
  const R=C.replay, UI=C.followUI;
  const ready=()=>C.valid()&&s.tab==='sync'&&ref.length>0;
  const currentMode=cam=>!!cam?.media?.[s.mode];
  const hasVideo=d=>Object.values(d.cameras).some(cam=>cam.media.global||cam.media.local);
  Object.assign(C,{hasVideo});
  function findNearestFrameByTime(ts,target){
    let lo=0, hi=ts.length-1;
    while(lo<hi){
      const mid=(lo+hi)>>1;
      if(ts[mid]<target)lo=mid+1;else hi=mid;
    }
    return lo>0 && target-ts[lo-1]<=ts[lo]-target ? lo-1:lo;
  }
  function times(cam){
    return cam?.frame_timestamps_sec?.length ? cam.frame_timestamps_sec :
      Array.from({length:cam?.processed_frames||0},(_,i)=>i/(cam.fps||10));
  }
  function frameURL(d,id,f,mode){
    if(d.b101)mode=(mode==='clean'?d.cameras[id]?.media?.global:C.b101.reviewBackground(d,id))?'global':'local';
    return `/api/runs/${encodeURIComponent(d.run_id)}/cameras/${encodeURIComponent(id)}/frame/${f}?mode=${mode}`;
  }
  function release(){urls.forEach(u=>URL.revokeObjectURL(u));urls=[]}
  function cancelRead(){
    pending?.controller.abort();
    pending=null;
  }
  function pause(){
    clearTimeout(timer);s.playing=false;
    // Keep explicit seeks and the first frame, but freeze both cameras before any auto-advance can commit.
    if(pending?.automatic)cancelRead();
    if($('play-toggle-btn'))showStatus();
  }
  function disposePlayer(){
    C.b101?.finishRepair?.();
    C.b101?.finishPick?.();
    cancelRead();pause();release();UI.clean();C.timeline.clean();journey=null;
    streams=[];ref=[];status='idle';
  }
  function showStatus(){
    const button=$('play-toggle-btn');
    if(!button)return;
    const running=s.playing,label=running?'暂停':'播放';
    // Replacing the pressed SVG between pointerdown and pointerup can swallow a click.
    if(button.getAttribute('aria-label')!==label){
      button.innerHTML=icon(running?'pause':'play',19);
      button.setAttribute('aria-label',label);
    }
    const hint=label+' (空格)';
    if(button.title!==hint)button.title=hint;
    const pill=$('sync-status-pill'),message=!ref.length?'无回放':status==='error'?'读取失败':
      running?(journey?'跟随回放中':'同步播放中'):status==='loading'?'读取中':(journey?journey.cursor===journey.ticks.length-1:s.frame===ref.length-1)?'已结束':'已暂停';
    if(pill.textContent!==message)pill.textContent=message;
    const classes=running?'play-state on':'play-state';
    if(pill.className!==classes)pill.className=classes;
  }
  function planNext(){
    if(!s.playing||!ready())return;
    if(journey){
      const gap=R.nextBreak(journey.ticks,journey.cursor,journey.point);
      if(!gap){pause();return}
      // Hold the last observation briefly instead of inventing frames in the gap.
      const ms=gap.skip?800:Math.max(16,gap.delta*1000/s.speed);
      nextAt=gap.skip?performance.now()+ms:Math.max(performance.now(),nextAt+ms);
      clearTimeout(timer);
      timer=setTimeout(()=>{if(s.playing&&journey)showTick(journey.cursor+1,true)},Math.max(0,nextAt-performance.now()));
      return;
    }
    const delta=ref[s.frame+1]-ref[s.frame];
    if(!Number.isFinite(delta)){pause();return}
    nextAt=Math.max(performance.now(),nextAt+Math.max(10,1000*delta/s.speed));
    clearTimeout(timer);
    timer=setTimeout(()=>{if(s.playing)seek(s.frame+1,{automatic:true})},Math.max(0,nextAt-performance.now()));
  }
  async function fetchCameraFrame(d,cam,f,mode,signal){
    const response=await fetch(frameURL(d,cam.camera_id,f,mode),{signal});
    if(!response.ok)throw Error('读取失败');
    const url=URL.createObjectURL(await response.blob());
    try{
      const img=new Image();
      img.src=url;img.alt=camLabel(cam.camera_id)+' 第 '+f+' 帧';
      await img.decode();
      return {img,url,cam,f};
    }catch(e){URL.revokeObjectURL(url);throw e}
  }
  function leaveFollow(redraw=true){
    if(!journey)return;
    pause();journey=null;UI.session(null);
    if(redraw&&ready())seek(s.frame);
  }
  function showTick(index,automatic=false){
    if(!journey||!ready())return;
    const point=journey.ticks[index];
    if(point)return seek(findNearestFrameByTime(ref,point.sec),{point,cursor:index,automatic});
  }
  // A slider seek changes the clock, not the selected identity. Never snap
  // an empty frame to a nearby detection or write it into the recorded ticks.
  function scrub(frame){
    if(!ready())return;
    if(!journey)return seek(frame);
    const f=Math.max(0,Math.min(Math.round(frame)||0,ref.length-1));
    return seek(f,R.locate(journey.ticks,ref[f]));
  }
  function retryFrame(){
    return journey&&!journey.point?.gap?showTick(journey.cursor):scrub(s.frame);
  }
  function commitFollow(point,cursor){
    if(!journey||!point)return;
    journey.cursor=cursor;
    journey.point=point;
    UI.update(journey,point);
  }
  function beginFollow(person,{frame,playing=true,exact=false}={}){
    if(!ready())return;
    const ticks=R.steps(s.detail,person,s.mode);
    if(!ticks.length){C.alert('该编号在当前模式下没有可播放的轨迹。');return}
    const target=ref[frame];
    const cursor=target==null?0:findNearestFrameByTime(ticks.map(p=>p.sec),target);
    const keepGap=exact||journey?.point?.gap&&frame===s.frame;
    pause();
    journey={person,ticks,cursor};
    UI.session(journey);
    $('player').scrollIntoView({block:'nearest'});
    s.playing=playing;nextAt=performance.now();showStatus();
    if(keepGap)scrub(frame);else showTick(cursor);
  }
  C.beginFollow=beginFollow;
  actions.followSeen=el=>{
    if(!ready()||!journey?.person.reviewPair||!el.isConnected)return;
    delete el.dataset.resume;
    const i=Number(el.dataset.tick);
    if(!Number.isInteger(i)||!journey.ticks[i])return;
    pause();showTick(i);
  };
  async function seek(value,{point=null,cursor=0,anchor=null,automatic=false}={}){
    if(!ready())return;
    if(!point)leaveFollow(false);
    clearTimeout(timer);
    cancelRead();
    const d=s.detail;
    const f=Math.max(0,Math.min(Math.round(value)||0,ref.length-1)),t=point?.sec??anchor?.sec??ref[f];
    const frameSet=streams.map(cam=>({cam,
      f:cam===anchor?.cam?anchor.frame:point?.byCam.get(cam.camera_id)?.f??findNearestFrameByTime(times(cam),t)}));
    // Highlight and review a displayed B10.1 frame synchronously. A stale
    // candidate label must never linger under an already-confirmed heading.
    if(d.b101&&status==='ok'&&point&&journey&&s.frame===f&&frameSet.every(({cam,f:idx})=>{
      const host=$('frame-'+cam.camera_id);
      return host?.dataset.mode===s.mode&&host.dataset.frame===String(idx)&&host.querySelector('img');
    })){
      commitFollow(point,cursor);
      for(const {cam,f:idx} of frameSet)UI.decorate($('frame-'+cam.camera_id),d,cam,idx,journey,s.mode,Math.abs(times(cam)[idx]-t)>.18);
      showStatus();planNext();return;
    }
    const request={controller:new AbortController(),automatic};
    pending=request;
    const sig=request.controller.signal;
    if(status!=='ok'){status='loading';showStatus()}
    const result=await Promise.allSettled(frameSet.map(o=>fetchCameraFrame(d,o.cam,o.f,s.mode,sig)));
    // An image decode may finish after abort or after the user has resumed playback.
    const current=request===pending;
    if(current)pending=null;
    if(!current||sig.aborted||d!==s.detail||!ready()){
      result.forEach(o=>{if(o.value)URL.revokeObjectURL(o.value.url)});
      return;
    }
    release();
    s.frame=f;
    commitFollow(point,cursor);
    const errors=[];
    result.forEach((r,i)=>{
      const {cam,f:idx}=frameSet[i],id=cam.camera_id,box=$('frame-'+id),badge=$('count-'+id);
      if(r.status==='rejected'){
        delete box.dataset.frame;badge.disabled=true;box.classList.remove('person-muted','person-chosen');
        errors.push(id);box.innerHTML=empty('帧读取失败','请重试或刷新任务资源。');badge.textContent='—';return;
      }
      urls.push(r.value.url);
      box.replaceChildren(r.value.img);
      const count=d.occupancy_timeseries.cameras?.[id]?.[idx];
      UI.counter(cam,d,idx,count);
      box.dataset.frame=idx;
      box.dataset.mode=s.mode;
      UI.decorate(box,d,cam,idx,journey,s.mode,Math.abs(times(cam)[idx]-t)>.18);
    });
    C.timeline.update(f,t,ref);
    $('frame-readout').textContent=time(t);
    $('frame-index').textContent='帧 '+f+' / '+(ref.length-1);
    $('retry').hidden=!errors.length;
    if(errors.length){
      status='error';pause();
      $('retry').innerHTML=note(errors.join('、')+' 读取失败，已暂停同步回放。','warn')+btn('重试','retry','compact','refresh');
      return;
    }
    status='ok';showStatus();planNext();
  }
  function step(delta){
    if(!ready())return;
    pause();
    if(journey){
      const pos=journey.cursor+(delta<0&&journey.point?.gap?0:delta);
      if(pos>=0&&pos<journey.ticks.length)showTick(pos);
      return; // At the first or last observation, keep the selected person.
    }
    seek(s.frame+delta);
  }
  function bindPlayIntent(){
    const button=$('play-toggle-btn');
    let wasPlaying=null;
    const reset=()=>{wasPlaying=null};
    button.onpointerdown=e=>{if(e.button===0)wasPlaying=s.playing};
    button.onpointercancel=button.onblur=reset;
    button.onkeydown=e=>{
      if(e.key!==' '&&e.key!=='Enter')return;
      if(!e.repeat)wasPlaying=s.playing;
      else if(e.key==='Enter')e.preventDefault();
    };
    button.onclick=e=>{
      // The last frame or a read error can stop playback before release.
      // In that case the requested state is already reached. Skip the delegated toggle.
      if(wasPlaying!==null&&wasPlaying!==s.playing)e.stopPropagation();
      reset();
    };
  }
  function play(){
    if(!ready())return;
    if(s.playing){pause();return}
    s.playing=true;nextAt=performance.now();showStatus();
    // The explicit read already in progress will schedule the next frame when it lands.
    if(pending)return;
    if(journey){
      if(status==='error')retryFrame();
      else if(journey.cursor===journey.ticks.length-1)showTick(0);
      else planNext();
      return;
    }
    if(status!=='ok'||s.frame>=ref.length-1)seek(s.frame>=ref.length-1?0:s.frame);
    else planNext();
  }
  function jump(id,f){
    const cam=s.detail?.cameras[id];
    if(!cam||!hasVideo({cameras:{[id]:cam}}))return;
    if(!currentMode(cam))s.mode=cam.media.global?'global':'local';
    const t=times(cam)[f]??0;
    if(s.tab!=='sync'||!streams.includes(cam))C.tab('sync');
    pause();seek(findNearestFrameByTime(ref,t),{anchor:{cam,frame:f,sec:t}});
    $('player')?.scrollIntoView({block:'nearest'});
  }
  Object.assign(C,{pause,disposePlayer,jump,findNearestFrameByTime,frameURL});
  function plazaCompareBar(d){
    const pair=C.plazaPair(s.runs);
    const isPlaza=d.run_id==='scout_plaza_replay'||d.run_id==='scout_plaza_a3';
    const isA3=C.schemeOf(d)==='a3';
    if(!isPlaza&&!isA3)return '';
    const btns=[];
    if(pair.a0)btns.push(btn('A0 外观基线','switchRun','compact','','data-id="'+esc(pair.a0.run_id)+'" aria-pressed="'+(d.run_id===pair.a0.run_id)+'"'));
    if(pair.a3)btns.push(btn('A3 3D 几何','switchRun','compact','','data-id="'+esc(pair.a3.run_id)+'" aria-pressed="'+(d.run_id===pair.a3.run_id)+'"'));
    const schemeBadge=isA3?tag('A3 · 冻结 Stage 1 qa_r2 (soft_full)','good'):tag('A0 · 外观与时序基线（未启 3D 几何）');
    const switcher=btns.length>1?`<div class="seg" role="group" aria-label="广场回放方案切换">${btns.join('')}</div>`:'';
    return `<section class="card scheme-bar" aria-label="广场方案切换与评分适用范围">
      <div class="row between"><div class="row">${schemeBadge}${switcher}</div>
      <button type="button" class="plain" data-tab="review">查看冻结实验评测 ${icon('right',15)}</button></div>
      <p class="dim">A3 的 52 对人工复核分数仅适用于冻结实验（Stage 1 qa_r2 候选池），不直接等同于当前完整回放视频或新建任务的通用准确率。${isA3?'本回放复用 scout_plaza_replay 单镜轨迹与特征，在 CPU 按 A3 重新求解并全新渲染头部模糊视频。':''}</p>
    </section>`;
  }
  function stats(d){
    if(d.b101)return C.b101.stats(d);
    const a=d.summary,st=C.schemeTag(d);
    return C.metrics([
      ['机位数',Object.keys(d.cameras).length,(a.cameras||[]).reduce((x,c)=>x+(c.processed_frames||0),0)+' 帧合计','cam'],
      ['拼接后轨迹',a.total_tracklets,'原始片段 '+(a.raw_tracklets_count??Object.values(d.cameras).reduce((x,c)=>x+c.tracklets_count,0)),'track'],
      ['匿名 ID',a.total_identities,'跨镜 ID '+a.cross_camera_identities,'user'],
      ['跨镜关联',a.total_links,(st?st+' · ':'')+'相似度阈值 '+n(a.similarity_threshold),'link']
    ]);
  }
  function panel(cam){
    const id=esc(cam.camera_id),ok=currentMode(cam);
    const source=s.detail.summary?.excerpt?.cameras?.[id==='cam_A'?0:1];
    const cameraTitle='摄像头 '+esc(camNo(cam.camera_id))+(source?' · '+esc(String(source))+' 号':'');
    return `<article class="camera" style="--co:${C.timeline.camColor(cam.camera_id)}">
        <div class="camera-head"><strong><i class="cam-dot"></i>${s.detail.b101?cameraTitle:'<span class="mono">CAM '+esc(camNo(cam.camera_id))+'</span>'+esc(camName(cam.camera_id))}</strong>
        <button type="button" id="count-${id}" data-action="pickPerson" data-cam="${id}" class="counter" disabled>${ok?'同步中':'无视频'}</button>
        ${ok&&s.detail.b101?C.b101.repairButton?.(s.detail,id)||'':''}
        ${ok?btn('','full','mini','full',`data-cam="${id}" aria-label="放大 ${id}" title="放大画面"`):''}
      </div>
      <div class="screen" id="frame-${id}">${ok?'<span>加载画面…</span>':empty('未提供此路视频',cam.media.global||cam.media.local?'可切换跟踪模式。':'仍可查看统计与关联。')}</div>
    </article>`;
  }
  function disabled(ok){return ok?'':' disabled'}
  function setFocus(enabled){
    const btn=$('focus-btn'),target=!!enabled&&ready()&&!!btn;
    const root=document.documentElement;
    const change=root.classList.contains('cinema')!==target;
    root.classList.toggle('cinema',target);
    if(btn){
      btn.innerHTML=icon(target?'normal':'focus',19)+(target?'<span>退出专注</span>':'');
      btn.setAttribute('aria-pressed',String(target));
      btn.setAttribute('aria-label',target?'退出专注回放':'专注回放');
      btn.title=target?'退出专注回放 (Esc)':'专注回放 (F)';
    }
    if(change)window.scrollTo(0,0);
  }
  C.setFocus=setFocus;
  function jumpButtons(d,l,i){
    const available=id=>Object.values(d.cameras[id]?.media||{}).some(Boolean);
    const camera=(id,f)=>{
      const label='摄像头 '+camNo(id), stamp=time(d.cameras[id]?.frame_timestamps_sec?.[f]??f/(d.cameras[id]?.fps||10));
      const hint=label+'，跳到该行人首次出现的画面（'+stamp+'）';
      return btn(label,'jump','compact','play',`title="${esc(hint)}" aria-label="${esc(hint)}" data-cam="${esc(id)}" data-f="${f}"`+disabled(available(id)));
    };
    return `<div class="jump-buttons">
      ${camera(l.src_cam,l.src_start_frame)}
      ${camera(l.dst_cam,l.dst_start_frame)}
      ${btn('双镜对比','pair','compact soft','split',`data-i="${i}"`+disabled(available(l.src_cam)&&available(l.dst_cam)))}
    </div>`;
  }
  function color(d,id){
    const tr=Object.values(d.trajectories).flat().find(t=>t.anon_id===id);
    return /^#[a-f0-9]{6}$/i.test(tr?.color)?tr.color:'#3468f6';
  }
  function renderPlayer(){
    const d=s.detail, cams=Object.values(d.cameras);
    streams=cams.filter(c=>currentMode(c)&&times(c).length);
    ref=streams.map(times).sort((a,b)=>b.length-a.length)[0]||[];
    const ok=!!ref.length,rows=C.timeline.dataSeries(d,streams,times);
    const duration=Math.max(.001,...cams.map(cam=>times(cam).at(-1)||0));
    s.frame=Math.max(0,Math.min(s.frame,ref.length-1));
    const mode=d.b101?C.b101.controls(d):[['global','全局匿名 ID'],['local','单镜跟踪 ID']].map(([m,t])=>
      btn(t,'mode','','',`aria-pressed="${m===s.mode}" data-mode="${m}" title="${m==='global'?'同任务中，模型关联的轨迹共用 Anon 编号':'各机位独立分配 T 编号，跨机位同号不表示同一人'}"`+disabled(cams.some(c=>c.media[m])))).join('');
    const replay=C.preferredReplay(s.runs);
    const playable=l=>ok&&[l.src_cam,l.dst_cam].every(id=>Object.values(d.cameras[id]?.media||{}).some(Boolean))&&R.pair(d,l);
    const example=d.links.findIndex(l=>l.src_track_id!==l.dst_track_id&&playable(l));
    const featured=example>=0?example:d.links.findIndex(playable);
    const demoButton=featured>=0?btn('跨镜演示','showStory','compact soft','split','data-i="'+featured+'"'):'';
    const missing=empty('此任务没有可回放视频',
      '当前保留了轨迹、跨镜匹配和统计结果。选择带视频的演示，或在新建任务时启用“保存视频”。',
      '<div class="row">'+(replay?btn(C.realScene(replay)?'打开'+C.realScene(replay).split(' · ')[0]:C.isDemo(replay)?'打开合成演示':'打开回放','demo','primary','play'):'')+
      '<button data-tab="analytics">查看轨迹</button></div>');
    $('content').innerHTML=`<section id="tab-sync" class="stack">${plazaCompareBar(d)}${stats(d)}
      <section class="card player${ok?'':' missing'}" id="player" aria-label="同步画面">
        <div id="sync-cams-grid" class="${ok?'camera-grid count-'+cams.length:'no-media'}">${ok?cams.map(panel).join(''):missing}</div>
        <div id="follow-session" hidden></div>
      ${C.timeline.controls(rows,ref,mode)}
      </section>
      <section class="card links">
        <div class="section-head path-head">
          <div class="row path-title"><h2>跨镜轨迹</h2>${tag((d.links.length>3?'前 3 / ':'')+d.links.length+' 条')}</div>
          ${C.timeline.legend(d,ok)}
          <span class="dim track-hint">${ok&&d.links.length?'点行人跟随 · 悬停看时长':''}</span>
          <div class="row story-entries">${demoButton}<button class="plain" data-tab="matches">全部关联 ${icon('right',15)}</button></div></div>
        <div id="jump-pills" data-duration="${duration}">${d.links.slice(0,3).map((l,i)=>C.timeline.linkRow(d,l,i,duration,ok,color(d,l.anon_id))).join('')||empty('此任务没有跨镜关联','可在轨迹与客流页查看各机位的单镜轨迹。')}</div>
      </section>
      <div class="meta-row">${icon('shield',15)}${C.schemeTag(d)?esc(C.schemeTag(d))+' · ':''}匿名 ID · ${!ok?'仅统计，无回放视频':d.privacy_status.blur_head?'回放已启用头部模糊':'未开启头部模糊'} · ${d.privacy_status.retain_raw_crops?'允许保留原始裁剪':'未留存原始裁剪图'}<span>任务 <b id="overview-run-tag" data-run="${esc(d.run_id)}">${esc(C.runName(d))}</b></span></div>
    </section>`;
    if(d.b101)C.b101.player(d);
    C.timeline.bind(rows,ref,scrub,pause);
    bindPlayIntent();
    setFocus(document.documentElement.classList.contains('cinema'));
    $('speed-select').onchange=e=>{s.speed=+e.target.value};
    showStatus();
    if(ok&&journey){UI.session(journey);retryFrame()}
    else if(ok)seek(s.frame);
  }
  function sample(d,l,key){
    const id=l[key+'_cam'],track=l[key+'_key'],meta=d.tracklet_info[track]||{};
    const observations=R.observedPoints(d,track);
    const pt=observations[Math.floor(observations.length/2)];
    const f=pt?.[0] ??
      Math.round(((meta.start_frame??l[key+'_start_frame'])+(meta.end_frame??l[key+'_start_frame']))/2);
    const mode=d.cameras[id].media.global?'global':'local';
    const {width:w,height:h}=d.cameras[id];
    const ratio=w>0&&h>0?w/h:16/9;
    const marker=pt&&pt[2]>=0&&pt[2]<=w&&pt[3]>=0&&pt[3]<=h&&w>0&&h>0?
      `<i class="track-point" aria-hidden="true" style="left:${n(100*pt[2]/w)}%;top:${n(100*pt[3]/h)}%;--dot:${color(d,l.anon_id)}"></i>`:'';
    return {id,f,mode,url:frameURL(d,id,f,mode),stamp:time(times(d.cameras[id])[f]),ratio,marker};
  }
  // Only the bundled synthetic scene can preview clear global frames.
  function preview(d,l,i){
    if((!d.privacy_status.blur_head&&!C.isDemo(d))||![l.src_cam,l.dst_cam].every(id=>d.cameras[id]?.media.global))return '';
    const shots=['src','dst'].map(key=>{
      const {id,url,stamp,ratio,marker}=sample(d,l,key);
      return `<span class="still" style="aspect-ratio:${ratio}"><img src="${url}" loading="lazy" decoding="async" alt="${esc(camLabel(id))} 轨迹中段">${marker}<span>${stamp}</span></span>`;
    }).join('');
    return `<button type="button" class="stills" data-action="pair" data-i="${i}" aria-label="放大查看 ${esc(l.anon_id)} 的两段轨迹中点" title="放大配对画面，时刻可不同">${shots}</button>`;
  }
  function pair(i){
    pause();
    const d=s.detail,l=d.links[i];
    if(!l)return;
    if(C.story.open(i,false))return;
    const frame=key=>{
      const {id,f,mode,url,stamp,ratio,marker}=sample(d,l,key);
      return `<div><div class="row between"><b>${esc(camLabel(id))} · T${esc(l[key+'_track_id'])}</b>${tag(stamp)}</div>
        <div class="screen" style="aspect-ratio:${ratio}"><img src="${url}" alt="${esc(id)} 轨迹中段">${marker}</div>
        <div class="row between"><span class="dim">第 ${f} 帧 · ${mode==='global'?'全局匿名':'单镜跟踪'} ID</span>
        ${btn('定位到此帧','jump','compact','play',`data-cam="${esc(id)}" data-f="${f}"`)}</div></div>`;
    };
    C.modal('双镜对比 · '+l.anon_id,
      `<div class="stack"><div class="row">${tag(l.overlap?'视野重叠':'非重叠视野','good')} 余弦相似度 ${n(l.cosine_sim,4)} · 轨迹间隔 ${n(l.dt_sec)} 秒</div>
      <div class="pair-grid">${frame('src')}${frame('dst')}</div>
      ${note('两侧为各自的轨迹中间帧，拍摄时刻可不同。圆点标记当前轨迹的观测位置。框上编号由算法给出，余弦相似度不代表身份正确概率。')}</div>`,true);
  }
  function renderCropTile(url,key){
    if(url)return `<img class="crop" src="${esc(url)}" alt="${esc(key)}">`;
    return '<span class="dim">未留存原始裁剪图</span>';
  }
  function matchCards(){
    const d=s.detail,query=$('match-search').value.trim().toLowerCase(),mode=$('id-filter-switch').value;
    const keep=l=>{
      if(!query)return true;
      const keys=(l.tracklet_keys||[l.src_key,l.dst_key]).filter(Boolean)
        .flatMap(k=>R.sourceKeys(d,k)).map(k=>k.toLowerCase());
      // Match a complete local track number, so T1 does not also match T10 or T11.
      if(/^(cam_\d+:)?t\d+$/.test(query))return keys.some(k=>k===query||k.endsWith(':'+query));
      return [l.anon_id,...keys,...(l.cameras||[])].some(k=>k&&k.toLowerCase().includes(query));
    };
    const links=d.links.map((l,i)=>({l,i})).filter(x=>keep(x.l));
    $('match-summary-pill').textContent=links.length+' 条关联';
    $('match-cards').innerHTML=links.map(({l,i})=>{
      const a=R.meta(d,l.src_key),b=R.meta(d,l.dst_key);
      return `<article class="association">
        <div class="row between"><b class="anon"><i style="--id-color:${color(d,l.anon_id)}"></i>${esc(l.anon_id)}</b>
          ${tag(l.overlap?'视野重叠':'间隔 '+n(l.dt_sec,3)+' 秒','good')}</div>
        ${preview(d,l,i)}
        <div class="pair-flow">
          <div><b><i class="cam-dot" style="--co:${C.timeline.camColor(l.src_cam)}"></i> ${esc(camLabel(l.src_cam))}</b><span>${esc(a?.label||'T'+l.src_track_id)} · ${time(a?.start_time_sec)} – ${time(a?.end_time_sec)}</span></div>
          ${icon(l.overlap?'cross':'arrow',21)}
          <div><b><i class="cam-dot" style="--co:${C.timeline.camColor(l.dst_cam)}"></i> ${esc(camLabel(l.dst_cam))}</b><span>${esc(b?.label||'T'+l.dst_track_id)} · ${time(b?.start_time_sec)} – ${time(b?.end_time_sec)}</span></div>
        </div>
        <div class="row score">余弦相似度<div class="bar"><i style="width:${Math.max(0,Math.min(100,l.cosine_sim*100))}%"></i></div><b>${n(l.cosine_sim,4)}</b></div>
        ${l.src_crop_url||l.dst_crop_url?'<div class="row">'+renderCropTile(l.src_crop_url,l.src_key)+renderCropTile(l.dst_crop_url,l.dst_key)+'</div>':''}
        ${hasVideo(d)?jumpButtons(d,l,i):btn('查看关联轨迹','toTrack','compact soft','track',`data-cam="${esc(l.src_cam)}" data-id="${esc(l.anon_id)}"`)}
      </article>`;
    }).join('')||empty(query?'没有符合条件的关联':'没有跨镜关联','可在下方浏览匿名身份。');
    const list=d.identities.filter(g=>keep(g)&&(mode==='all'||(g.is_cross_camera?'cross':'single')===mode));
    $('id-scope').textContent=list.length+' 个编号 · 类型仅筛选此表';
    $('identities-table-wrap').innerHTML=list.length?table(['匿名 ID','类型','轨迹编号（同镜用 + 连接）','首次出现','最后出现','查看'],
      list.map(g=>[`<b class="anon"><i style="--id-color:${color(d,g.anon_id)}"></i>${esc(g.anon_id)}</b>`,
        tag(g.is_cross_camera?'跨镜':'单镜',g.is_cross_camera?'good':'muted'),esc(g.tracklet_keys.map(k=>R.sourceKeys(d,k).join(' + ')).join('  /  ')),
        time(g.first_seen_sec),time(g.last_seen_sec),
        btn('轨迹','toTrack','plain','track',`data-id="${esc(g.anon_id)}" data-cam="${esc(g.cameras[0])}"`)])):empty('没有符合条件的身份');
  }
  function renderMatrix(){
    const el=$('similarity-matrix-wrap');
    if(el.childElementCount)return;
    const {tracklet_keys:keys,matrix}=s.detail.similarity_matrix||{};
    if(!keys?.length){el.innerHTML=empty('该记录没有保留相似度矩阵，已选配对的分数见上方明细');return}
    el.innerHTML=table(['轨迹',...keys],matrix.map((r,i)=>[esc(keys[i]),...r.map((v,j)=>
      `<span class="matrix-cell" title="${esc(keys[i])} × ${esc(keys[j])}" style="--value:${i===j?0:Math.max(0,v)**3}">${n(v,3)}</span>`)]),'matrix');
  }
  renderers.sync=renderPlayer;
  renderers.matches=()=>{
    const d=s.detail;
    $('content').innerHTML=`<div id="tab-matches" class="stack">${plazaCompareBar(d)}
      <section class="card"><div class="section-head"><div class="row"><h2>关联明细</h2><span class="tag" id="match-summary-pill"></span></div>
        <input type="search" id="match-search" placeholder="搜索匿名 ID 或轨迹编号" aria-label="查找匿名轨迹"></div>
        <p class="dim">同一匿名 ID 可包含多段轨迹。本任务的外观阈值为 ${n(d.summary.similarity_threshold)}。相似度不代表正确率。${(d.privacy_status.blur_head||C.isDemo(d))&&hasVideo(d)?'预览取自各自的轨迹中间帧，圆点标记当前目标。':''}${d.privacy_status.retain_raw_crops?'':'未留存原始裁剪图。'}</p>
        <div class="scope-note">${hasVideo(d)?'点击摄像头编号，跳到该行人在这一路首次出现的画面。点击「双镜对比」核对两路轨迹。':'当前任务仅有统计，可点「查看关联轨迹」。'} 搜索同时筛选关联卡片和身份索引。</div>
        <div id="match-cards" class="match-grid"></div></section>
      <section class="card"><div class="section-head"><div class="row"><h2>匿名身份索引</h2><span class="alias" id="id-scope"></span></div><select id="id-filter-switch" aria-label="身份类型"><option value="all">全部身份</option><option value="cross">仅跨镜</option><option value="single">仅单镜</option></select></div>
        <div id="identities-table-wrap"></div></section>
      <details class="card" id="matrix-card"><summary>轨迹余弦相似度矩阵</summary><small class="scope-note">全任务原始矩阵，不随搜索变化。颜色越深表示相似度越高。对角线为自身比较，不代表已配对。</small><div id="similarity-matrix-wrap"></div></details>
    </div>`;
    $('match-search').oninput=matchCards;$('id-filter-switch').onchange=matchCards;
    $('matrix-card').ontoggle=e=>{if(e.target.open&&$('similarity-matrix-wrap'))renderMatrix()};
    matchCards();
  };
  Object.assign(actions,{
    focus:()=>setFocus(!document.documentElement.classList.contains('cinema')),
    play,prev:()=>step(-1),next:()=>step(1),retry:retryFrame,
    followRestart:()=>{if(journey)beginFollow(journey.person)},
    followLeave:()=>leaveFollow(),
    showStory:el=>C.story.open(+el.dataset.i,true),
    mode:el=>{
      const mode=el.dataset.mode;
      if(mode===s.mode)return;
      const saved=journey,at=saved?.point?.sec??ref[s.frame];
      disposePlayer();s.mode=mode;
      if(saved){
        const ticks=R.steps(s.detail,saved.person,mode);
        if(ticks.length)journey={person:saved.person,ticks,...R.locate(ticks,at)};
      }
      renderPlayer();
    },
    jump:el=>{$('modal').close();jump(el.dataset.cam,+el.dataset.f)},
    pair:el=>pair(+el.dataset.i),
    demo:()=>{const r=C.preferredReplay(s.runs);if(r)C.selectRun(r.run_id)},
    switchRun:el=>{const id=el.dataset.id;if(id&&id!==s.selected&&s.runs.some(r=>r.run_id===id))C.selectRun(id)},
    full:el=>{
      pause();const id=el.dataset.cam,f=$('frame-'+id).dataset.frame;
      if(f==null||!$('frame-'+id).querySelector('img'))return;
      UI.full(id,+f,s.mode,frameURL(s.detail,id,+f,s.mode));
    }
  });
})();
