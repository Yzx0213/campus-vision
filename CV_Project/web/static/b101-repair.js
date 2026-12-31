'use strict';
(() => {
  const C=window.Campus,B=C.b101,M=B.markers,{$,state:s,n,esc,btn,icon,actions}=C;
  let session=null;
  const repairing=()=>!!session&&session.d===s.detail&&$('modal').open;
  function finishRepair(){
    if(!session)return;
    session=null;
    if($('mr-editor')&&$('modal').open)$('modal').close();
  }
  function button(d,cam){
    if(d.summary.settings.privacy==='tracks')return '';
    const count=[...M.prepare(d).marks.values()].filter(r=>r.id[0]===cam.slice(-1)).length;
    return btn('补框'+(count?' '+count:''),'repairOpen','mr-enter','plus',
      `data-cam="${esc(cam)}" title="暂停并给漏检的行人补框" aria-label="摄像头 ${esc(cam.slice(-1))}，手动补框"`)+
      btn('拆分','splitOpen','mr-enter mr-cut','',`id="cut-${esc(cam)}" data-cam="${esc(cam)}" hidden`);
  }
  // Show only the action belonging to the followed segment in this camera.
  function splitButton(d,cam,journey,row){
    const el=$('cut-'+cam);
    if(!el)return;
    const m=M.prepare(d);
    const selected=row?.t.id||journey?.person.tracks.find(t=>t.cam===cam&&m.cuts.has(M.baseId(m,t.id)))?.id;
    const id=selected&&M.baseId(m,selected);
    el.hidden=!id||!m.original.has(id)||B.picking();
    if(el.hidden)return;
    const undo=m.cuts.has(id);
    el.dataset.id=id;
    el.dataset.single=journey.person.reviewPair?'0':'1';
    const label=undo?'撤销拆分':'拆分轨迹';
    if(el.textContent!==label)el.textContent=label;
    el.title=undo?'撤销 '+id+' 在 '+n(m.cuts.get(id)/m.hz,1)+' 秒的拆分':'跟错人时，将 '+id+' 从这里分成两段';
  }
  B.splitButton=splitButton;
  actions.splitOpen=el=>{
    const d=s.detail,{cam,id,single}=el.dataset;
    if(!C.valid()||!d?.b101||s.tab!=='sync'||el.hidden||!el.isConnected||B.picking())return;
    openSplit(d,cam,id,single,Number($('frame-'+cam)?.dataset.frame),false);
  };
  actions.b101CheckMoment=el=>{
    const d=s.detail;
    if(!C.valid()||!d?.b101||s.tab!=='matches'||!el.isConnected||el.hidden||$('modal').open)return;
    const b=B.book(d),info=B.decisions(b).held.get(el.dataset.pair);
    if(!info?.pin||info.channel||b.votes.has(info.key)||![info.id,info.peer].includes(info.pin.id))return;
    const {id,frame}=info.pin,cam='cam_'+id[0],m=M.prepare(d);
    if(m.cuts.has(id)||!M.canSplit(m,id,frame))return;
    B.stop();
    openSplit(d,cam,id,'1',frame,true);
  };
  function openSplit(d,cam,id,single,frame,inspect){
    const m=M.prepare(d),origin=inspect?'matches':'sync';
    if(!m.allowed||!Number.isInteger(frame)||!m.original.has(id))return;
    C.pause();C.alert();
    const points=m.original.get(id).points.filter(p=>!p[5]),tail=M.tailId(m,id);
    const at=p=>Math.round(p[0]*m.hz),time=p=>n(at(p)/m.hz,1)+' 秒';
    const apply=f=>{
      if(!C.valid()||d!==s.detail||s.tab!==origin)return;
      M.setSplit(d,id,f);
      $('modal').close();B.selection=null;
      // Rebuild the current follow session using the reviewed trajectories.
      // Put the new segment under the cursor. Never imply it has an old pairing.
      s.frame=f??frame;
      C.tab('sync',false);
      C.followUI.start(f==null?id:tail,{frame:s.frame,playing:false,single:f!=null||single==='1',exact:true});
      if(!m.local)C.alert('浏览器保存失败，请及时在「结果导出」下载单镜修正表。');
    };
    if(m.cuts.has(id)){apply(null);return}
    if(points.length<2)return C.alert('这条轨迹只有一个实测点，无法拆分。');
    let pos=points.findIndex(p=>at(p)>=frame);
    pos=Math.max(1,pos<0?points.length-1:pos);
    C.modal((inspect?'检查疑点':'拆分轨迹')+' · 摄像头 '+id[0]+' · '+id,`<div id="cut-dialog">
      <p>${inspect?'先对照前后画面。若仍是同一人，请取消。确认换人后，':''}把滑块移到<strong>换人后的第一帧</strong>。前段保留人工确认，自动匹配失效。后段独立跟随。</p>
      <div class="cut-views">${[id,tail].map((name,i)=>`<div><strong>${i?'后段 · ':'前段 · '}${esc(name)}</strong>
        <canvas width="410" height="258" id="cut-view-${i}" aria-label="${i?'后段':'前段'}画面"></canvas>
        <small id="cut-caption-${i}"></small></div>`).join('')}</div>
      <div class="cut-controls"><button id="cut-back" aria-label="前一个实测点">‹</button>
        <input id="cut-position" type="range" min="1" max="${points.length-1}" value="${pos}" aria-label="后段开始帧">
        <button id="cut-forward" aria-label="后一个实测点">›</button></div>
      <div class="row between">
        <button id="cut-context" type="button" class="compact" aria-pressed="false">对照稍远画面</button>
        <small class="dim" id="cut-when"></small>
      </div>
      <p id="cut-info" role="status"></p>
      <div class="row between"><small class="dim">${d.cameras[cam].media.global?'回放按新编号重画，原视频不变。':'此旧任务无底图，原视频的编号和线条仍会显示。'}</small>
        <div class="row"><button id="cut-cancel">取消</button><button id="cut-apply" class="primary" disabled>确认拆分</button></div></div>
    </div>`);
    const dlg=$('cut-dialog'),slider=$('cut-position'),save=$('cut-apply'),info=$('cut-info');
    const context=$('cut-context');
    let version=0,wider=false;
    function show(i){
      pos=Math.min(points.length-1,Math.max(1,i));slider.value=pos;
      $('cut-back').disabled=pos<=1;$('cut-forward').disabled=pos>=points.length-1;
      const v=++version,cut=at(points[pos]);
      slider.setAttribute('aria-valuetext',time(points[pos])+'，帧 '+cut);
      info.textContent='正在读取拆分前后的画面…';save.disabled=true;
      const boundary=[points[pos-1],points[pos]];
      const span=Math.max(1,Math.round(.8*m.hz));
      let left=pos-1,right=pos;
      while(left>0&&at(points[left-1])>=at(boundary[0])-span)left--;
      while(right+1<points.length&&at(points[right+1])<=cut+span)right++;
      context.disabled=left===pos-1&&right===pos;
      if(context.disabled)wider=false;
      context.setAttribute('aria-pressed',String(wider));
      context.textContent=wider?'回到拆分处':'对照稍远画面';
      $('cut-when').textContent='后段起点 '+time(boundary[1])+' · 帧 '+cut;
      const pair=wider?[points[left],points[right]]:boundary;
      const requests=pair.map((p,j)=>{
        const canvas=$('cut-view-'+j);
        canvas.style.visibility='hidden';
        $('cut-caption-'+j).textContent=(wider?'参考画面 ':j?'从 ':'截至 ')+time(p)+' · 帧 '+at(p);
        const img=new Image();img.src=C.frameURL(d,cam,at(p),'clean');
        return img.decode().then(()=>img);
      });
      Promise.all(requests).then(images=>{
        if(version!==v||!dlg.isConnected||d!==s.detail)return;
        images.forEach((img,j)=>{
          const canvas=$('cut-view-'+j);
          B.cropReplay(canvas,img,pair[j],true,j?'#ffc564':'#56ebcc');
          canvas.style.visibility='visible';
        });
        save.disabled=wider;
        info.textContent=wider?'仅供核对人物，拆分位置未变。请回到拆分处再确认。':'确认拆分后，从 '+time(boundary[1])+' 起改用 '+tail+'，可单独重新匹配。';
      }).catch(()=>{if(version===v&&dlg.isConnected)info.textContent='画面读取失败，请调整时刻或重新打开。'});
    }
    context.onclick=()=>{wider=!wider;show(pos)};
    slider.oninput=()=>{wider=false;show(+slider.value)};
    $('cut-back').onclick=()=>{wider=false;show(pos-1)};$('cut-forward').onclick=()=>{wider=false;show(pos+1)};
    $('cut-cancel').onclick=()=>$('modal').close();
    save.onclick=()=>{
      if(save.disabled||!dlg.isConnected)return;
      try{apply(at(points[pos]))}catch(err){info.textContent=err.message}
    };
    show(pos);
  };
  function editor(camId){
    if(!C.valid()||s.tab!=='sync'||!s.detail?.b101||repairing())return;
    const d=s.detail,m=M.prepare(d),cam=d.cameras[camId],shown=$('frame-'+camId);
    if(!m.allowed||!cam||shown?.dataset.frame==null)return C.alert('当前没有可以补框的场景画面。');
    C.pause();B.finishPick?.();actions.followLeave?.();C.alert();
    const token=session={d},first=+shown.dataset.frame,revision=m.revision;
    const side=camId.slice(-1),total=d.b101.meta.frames,w=cam.width,h=cam.height;
    const label=f=>'帧 '+f+' · '+n(f/m.hz,2)+' 秒';
    let f=first,track='',draft=null,drag=null,ready=false,generation=0,warned=false,gap=null;
    let running=false,prediction=null,matchAfter=null;
    const current=()=>session===token&&d===s.detail&&$('modal').open&&!!$('mr-editor');
    const id=()=>track||M.nextId(d,camId);
    const get=()=>m.marks.get(M.key(id(),f));
    const part=(name,at=f)=>m.cuts.get(name)<=at?m.aliases.get(name):name;
    const here=()=>M.derive(d).rows.filter(r=>r.id[0]===side&&r.frame===f);
    const measured=t=>m.seen.has(M.key(t,f));
    const history=()=>[...m.marks.values()].filter(r=>r.id[0]===side).sort((a,b)=>a.frame-b.frame||a.id.localeCompare(b.id));
    const from=()=>{
      const a=history().filter(r=>r.id===id()&&r.frame<f).at(-1);
      if(!a||f-a.frame<2||f-a.frame>m.maxGap||part(a.id,a.frame)!==part(a.id))return null;
      for(let i=a.frame+1;i<f;i++)if(m.seen.has(M.key(id(),i)))return null;
      return a.frame;
    };
    C.modal('手动补框 · 摄像头 '+side,`<section id="mr-editor" class="mr-editor">
      <div class="mr-top">
        <label>补给谁<select id="mr-id" aria-label="选择补框对象"></select></label>
        <div class="row"><select id="mr-gaps" aria-label="查找轨迹短时中断" title="只列出前后都有记录且相距不超过两秒的轨迹缺口"></select>
        <select id="mr-list" aria-label="查看已补的画面"></select>
        <button id="mr-undo" class="compact">撤销补框</button></div>
      </div>
      <div class="mr-scene"><div id="mr-stage" style="--mr-ratio:${w/h}" aria-label="在遗漏的行人周围拖动鼠标画框">
        <img id="mr-picture" alt="当前回放画面" draggable="false"><div id="mr-ink"></div>
        <span id="mr-loading" role="status">读取画面…</span></div></div>
      <div class="mr-timeline">
        <button id="mr-prev" class="compact" title="上一帧" aria-label="上一帧">‹</button>
        <span id="mr-frame"></span>
        <button id="mr-next" class="compact" title="下一帧" aria-label="下一帧">›</button>
        <input type="range" id="mr-seek" min="0" max="${total-1}" value="${first}" step="1" aria-label="补框时刻">
      </div>
      <div class="mr-bottom">
        <div class="mr-copy"><span id="mr-message" role="status"></span>
          <label id="mr-between" hidden><input type="checkbox" id="mr-join"> <span id="mr-hint"></span></label>
          <small id="mr-policy">仅保存在本浏览器，可在「结果导出」下载单镜修正表。估算框只供回放。</small>
        </div>
        <div class="row">
          <button id="mr-extend" hidden title="从已保存的框向后试跟最多两秒，核对后再保存">向后试跟</button>
          <button id="mr-match" hidden title="只在点击时，用手补画面查找另一机位">重新匹配</button>
          <button id="mr-remove" class="plain" hidden>删除此框</button>
          <button id="mr-reset" class="plain" hidden>放弃重画</button>
          <button id="mr-save" class="primary" disabled>保存补框</button>
          <button id="mr-done">返回回放</button>
        </div>
      </div>
    </section>`,true);
    const stage=$('mr-stage'),choice=$('mr-id'),bookmarks=$('mr-list'),modal=$('modal');
    function finish(){
      if(session!==token)return;
      session=null;
      if(s.detail!==d||s.tab!=='sync'||modal.open)return;
      if(m.revision!==revision||f!==first){
        s.frame=f;C.tab('sync',false);
        if(!m.local)C.alert('本次补框尚未保存到浏览器，请先从「结果导出」下载补框表。');
      }
      if(matchAfter&&B.canRematch(d,matchAfter)){
        C.followUI.start(matchAfter,{frame:f,single:true,playing:false,exact:true});
        B.segmentMatch(matchAfter);
      }
    }
    modal.addEventListener('close',finish,{once:true});
    function say(text,bad=false){
      const line=$('mr-message');line.textContent=text;line.classList.toggle('mr-warning',bad);
    }
    function options(){
      const live=[...B.book(d).tracks.values()].filter(t=>t.id[0]===side&&!t.splitFrom);
      const ids=new Set(live.map(t=>t.id));
      if(!ids.has(track)||measured(track))track='';
      const row=t=>{
        const pts=t.points.filter(p=>!p[5]);
        const range=m.cuts.has(t.id)?' · 含拆分后段，按时间归属':pts.length?' · '+n(pts[0][0],1)+'–'+n(pts.at(-1)[0],1)+' 秒':'';
        return `<option value="${esc(t.id)}" ${measured(t.id)?'disabled':''}>${esc(t.id)}${range}${measured(t.id)?' · 本帧已有框':''}</option>`;
      };
      const group=(title,subset)=>subset.length?' <optgroup label="'+title+'">'+subset.map(row).join('')+'</optgroup>':'';
      choice.innerHTML='<option value="">新建行人 '+esc(M.nextId(d,camId))+'</option>'+
        group('手工新增',live.filter(t=>M.manualId(t.id)))+group('补入已有轨迹',live.filter(t=>!M.manualId(t.id)));
      choice.value=track;
      const gaps=M.gaps(d,side);
      $('mr-gaps').innerHTML='<option value="">查找轨迹缺口（'+gaps.length+'）</option>'+gaps.map((r,i)=>
        `<option value="${i}">${esc(r.id)} · 帧 ${r.start}${r.end!==r.start?'–'+r.end:''} · ${n(r.frame/m.hz,1)} 秒</option>`).join('');
      if(gap&&gaps.includes(gap))$('mr-gaps').value=String(gaps.indexOf(gap));
      else gap=null;
      const saved=history();
      bookmarks.innerHTML='<option value="">已补画面（'+saved.length+'）</option>'+saved.map(r=>
         `<option value="${esc(M.key(r.id,r.frame))}">${esc(part(r.id,r.frame))} · ${label(r.frame)}</option>`).join('');
      bookmarks.disabled=!saved.length;
    }
    function controls(){
      const existing=get(),busy=!!draft||!!drag||running,prior=from();
      choice.disabled=running||!!prediction;
      $('mr-frame').textContent=label(f);$('mr-seek').value=f;
      $('mr-prev').disabled=busy||!f;$('mr-next').disabled=busy||f>=total-1;
      $('mr-seek').disabled=busy;$('mr-undo').disabled=busy||!m.history.length;
      bookmarks.disabled=busy||bookmarks.options.length===1;
      $('mr-gaps').disabled=busy||$('mr-gaps').options.length===1;
      $('mr-save').disabled=!draft||!!drag||!ready;
      $('mr-save').hidden=!!existing&&!draft&&!drag;
      $('mr-save').textContent=prediction?'确认终点':existing?'更新此框':'保存补框';
      $('mr-reset').hidden=!busy||running;$('mr-remove').hidden=!existing||busy;
      $('mr-reset').textContent=prediction?'放弃试跟':'放弃重画';
      $('mr-extend').hidden=!d.review_media||!existing||!!draft||!!drag||f+1>=total;
      $('mr-extend').disabled=running||!ready;$('mr-extend').textContent=running?'试跟中…':'向后试跟';
      $('mr-match').hidden=busy||!existing||!B.canRematch(d,part(id()));
      $('mr-match').disabled=!ready;
      $('mr-between').hidden=!draft||prior==null;
      if(prior!=null)$('mr-hint').textContent='从第 '+prior+' 帧到这里估算中间 '+(f-prior-1)+' 帧';
      if(prior==null)$('mr-join').checked=false;
      $('mr-policy').textContent=!m.local?'无法自动保存，请在关闭页面前导出补框表。':prediction?'确认终点后才会写入。中间帧按两端直线估算，只供回放。':
        existing&&d.review_media?'可拖动重画，或向后试跟最多 2 秒。匹配只用已保存的实框。':'同一编号在 2 秒内补两帧，可勾选估算中间位置。估算框只供回放。';
      $('mr-done').disabled=!!drag;
    }
    function draw(){
      const mark=(box,title,type)=>{
        const [x,y,u,v]=box;
        return `<span class="mr-rect ${type}" style="left:${100*x/w}%;top:${100*y/h}%;width:${100*(u-x)/w}%;height:${100*(v-y)/h}%"><b style="${y<h*.08?'top:0':'bottom:100%'}">${esc(title)}</b></span>`;
      };
      const context=B.reviewBackground(d,camId)?C.replay.rowsAt(d,camId,f).filter(p=>!p.source)
        .map(p=>mark([p.x,p.y,p.x+p.w,p.y+p.h],p.t.id,'context')).join(''):'';
      $('mr-ink').innerHTML=context+(gap&&!draft?mark(gap.box,gap.id+' 参考位置','suggested'):'')+
       here().filter(r=>!draft||r.id!==id()).map(r=>mark(r.box,part(r.id)+(r.source==='linear'?' 估':' 补'),r.id===id()?'active':r.source)).join('')+
       (draft?mark(draft,part(id())+(prediction?' 试跟终点':' 草稿'),'draft'):'');
    }
    function refresh(message=''){
      options();draw();controls();
      const hint=track?get()?'拖动可重画 '+part(track)+'，也可以删除此框。':'拖出 '+part(track)+' 的行人框。':'在漏检的行人周围拖出矩形，或先选已有编号。';
      say(message||(gap?'虚线是前后帧推测的位置。仅在看清行人时拖框，遮挡时请跳过。':hint));
    }
    function load(frame,wanted=track,msg='',suggestion=null,proposal=null){
      if(!current())return;
      gap=suggestion;
      const request=++generation;
      f=Math.min(total-1,Math.max(0,frame));track=wanted;draft=null;drag=null;warned=false;
      prediction=proposal;running=false;
      if(proposal)draft=proposal.box;
      ready=false;$('mr-join').checked=false;
      $('mr-loading').hidden=false;$('mr-loading').textContent='读取画面…';
      $('mr-picture').style.visibility='hidden';$('mr-ink').style.visibility='hidden';
      refresh(msg);if(proposal&&from()!=null)$('mr-join').checked=true;
      const img=new Image();
      img.onload=()=>{
        if(!current()||request!==generation)return;
        img.id='mr-picture';img.alt='摄像头 '+side+' · '+label(f);img.draggable=false;
        $('mr-picture').replaceWith(img);$('mr-loading').hidden=true;$('mr-ink').style.visibility='visible';
        ready=true;stage.dataset.frame=f;controls();
      };
      img.onerror=()=>{if(current()&&request===generation)$('mr-loading').textContent='此帧无法读取，请切换到相邻画面。'};
      img.src=C.frameURL(d,camId,f,s.mode);
    }
    function locate(e){
      const a=stage.getBoundingClientRect(),bounded=(v,len)=>Math.round(len*Math.max(0,Math.min(1,v)));
      return [bounded((e.clientX-a.left)/a.width,w),bounded((e.clientY-a.top)/a.height,h)];
    }
    function rect(start,end){
      return [Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];
    }
    function edit(cb,msg){
      try{
        cb();draft=null;drag=null;warned=false;gap=null;prediction=null;$('mr-join').checked=false;
        refresh(msg);
      }catch(e){say(e.message,true)}
    }
    stage.onpointerdown=e=>{
      if(!ready||drag||running||!e.isPrimary||e.button!==0)return;
      e.preventDefault();stage.setPointerCapture(e.pointerId);
      drag={start:locate(e),id:e.pointerId,before:draft};warned=false;
    };
    stage.onpointermove=e=>{
      if(e.pointerId!==drag?.id)return;
      draft=rect(drag.start,locate(e));draw();
    };
    stage.onpointerup=e=>{
      if(e.pointerId!==drag?.id)return;
      const end=locate(e),box=rect(drag.start,end),before=drag.before;
      drag=null;
      if(stage.hasPointerCapture(e.pointerId))stage.releasePointerCapture(e.pointerId);
      if(box[2]-box[0]<2||box[3]-box[1]<2){
        const hit=here().find(r=>end[0]>=r.box[0]&&end[1]>=r.box[1]&&end[0]<=r.box[2]&&end[1]<=r.box[3]);
        if(hit&&!before){track=hit.id;draft=null;refresh();return}
        draft=before;draw();controls();say('请拖动鼠标或手指，框住漏检的行人。',true);return;
      }
      draft=box;draw();controls();
      if(!prediction)$('mr-join').checked=get()?.from!=null;
      say('将补给 '+part(id())+' · '+(box[2]-box[0])+' × '+(box[3]-box[1])+' 像素，请核对后保存。');
    };
    stage.onlostpointercapture=stage.onpointercancel=e=>{
      if(e.pointerId!==drag?.id)return;
      draft=drag.before;drag=null;draw();controls();
    };
    function overlap(a,b){
      const area=r=>(r[2]-r[0])*(r[3]-r[1]);
      const w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]));
      const h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
      return w*h/(area(a)+area(b)-w*h);
    }
    $('mr-match').onclick=()=>{
      if(draft||drag||running||!get()||!current()||!B.canRematch(d,part(id())))return;
      matchAfter=part(id());modal.close();
    };
    $('mr-extend').onclick=async()=>{
      if(!current()||!get()||!ready||draft||drag||running)return;
      const start=f,name=id(),request=generation,limit=Math.min(total-1,start+m.maxGap);
      let end=start;
      for(let i=start+1;i<=limit;i++){
        if(m.seen.has(M.key(name,i))||m.marks.has(M.key(name,i))||part(name,i)!==part(name,start))break;
        end=i;
      }
      if(end===start)return say('下一帧已有记录、已换人或到达末尾，未追加。');
      running=true;controls();say('正在检查后续画面，尚未写入。');
      try{
        const data=await B.reviewRequest(d,'motion',{camera:side,frame:start,box:get().box,steps:end-start});
        if(!current()||generation!==request)return;
        let last=null,reason=data.reason;
        const intersects=(box,i)=>C.replay.rowsAt(d,camId,i).find(r=>r.t.id!==part(name,i)&&
          overlap(box,[r.x,r.y,r.x+r.w,r.y+r.h])>.65);
        const previous=intersects(get().box,start);
        for(const point of data.frames){
          const collision=intersects(point.box,point.frame);
          if(collision&&collision.t.id!==previous?.t.id){reason='接近 '+collision.t.id;break}
          last=point;
        }
        if(!last)return say(reason+'，请手动选择下一处清晰画面。未写入。',true);
        const distance=last.frame-start;
        const stop=last.frame<end?reason+'。':'';
        load(last.frame,name,stop+'向后试跟 '+distance+' 帧。核对终点，可拖动重画或放弃。',null,{start,box:last.box});
      }catch(err){
        if(current()&&generation===request)say('试跟未完成，已保留原框。可手动补下一帧。',true);
      }finally{
        if(current()&&generation===request){running=false;controls()}
      }
    };
    $('mr-save').onclick=()=>{
      if(!draft||drag||!ready||!current())return;
      const next=id(),prior=from(),join=$('mr-join').checked&&prior!=null;
      const collision=C.replay.rowsAt(d,camId,f).find(r=>r.t.id!==part(next)&&overlap(draft,[r.x,r.y,r.x+r.w,r.y+r.h])>.65);
      if(collision&&!warned){
        warned=true;say('与 '+collision.t.id+' 大幅重叠。确认是不同人时，请再次点保存。',true);return;
      }
      edit(()=>{
        M.put(d,next,f,draft,join?prior:null);track=next;
      },'已保存 '+part(next)+' · '+label(f)+(join?'，估算 '+(f-prior-1)+' 帧':'')+'。可切换帧继续补同一人。');
    };
    $('mr-reset').onclick=()=>{
      if(prediction)return load(prediction.start,track,'已放弃试跟，原框不变。');
      draft=null;drag=null;warned=false;refresh()
    };
    $('mr-remove').onclick=()=>{if(get())edit(()=>M.remove(d,track,f),'已删除本帧的人工框，可撤销。')};
    $('mr-undo').onclick=()=>edit(()=>M.undo(d),'已撤销上一次补框操作。');
    choice.onchange=()=>{
      track=choice.value;gap=null;warned=false;$('mr-join').checked=false;refresh(draft?'草稿将补给 '+id()+'，请确认后保存。':'');
    };
    $('mr-gaps').onchange=e=>{
      if(!e.target.value){gap=null;refresh();return}
      const selected=M.gaps(d,side)[Number(e.target.value)];
      if(selected)load(selected.frame,selected.id,'',selected);
    };
    bookmarks.onchange=()=>{const r=m.marks.get(bookmarks.value);if(r)load(r.frame,r.id)};
    $('mr-prev').onclick=()=>load(f-1);$('mr-next').onclick=()=>load(f+1);
    $('mr-seek').oninput=e=>load(+e.target.value);
    $('mr-done').onclick=()=>{
      if(draft){say('还有未保存的框。请先保存或放弃重画。',true);return}
      modal.close();
    };
    $('mr-editor').onkeydown=e=>{
      if(!current()||e.target.closest('input,select'))return;
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();$(e.key==='ArrowLeft'?'mr-prev':'mr-next').click()}
    };
    load(f);
  }
  function attachExport(d){
    const panel=$('privacy-panel'),m=M.prepare(d);
    if(!panel||!m.allowed)return;
    panel.insertAdjacentHTML('afterend',`<section class="card mr-export"><div class="section-head">
      <div class="row"><h2>单镜修正</h2><span id="mr-export-count" class="dim"></span></div>
      <div class="row">
        <button id="mr-import" class="compact">导入单镜修正表</button><input id="mr-file" type="file" accept=".csv" hidden>
        ${btn('单镜修正 CSV','repairCsv','compact','down','id="mr-export"')}
        ${btn('修正人数 CSV','repairCounts','compact','down','id="mr-counts"')}
      </div></div>
      <p id="mr-export-msg" class="dim" role="status">换电脑时先导入单镜修正表（拆分和补框，兼容旧补框表），再导入复核表。拆分只改变轨迹归属，不改逐帧人数。</p>
    </section>`);
    function status(){
      $('mr-export-count').textContent=m.cuts.size+' 处拆分 · '+m.marks.size+' 个手工框';
      $('mr-export').disabled=!m.marks.size&&!m.cuts.size;
      $('mr-counts').disabled=!m.marks.size;
    }
    status();
    $('mr-import').onclick=()=>$('mr-file').click();
    $('mr-file').onchange=async e=>{
      const input=e.target,file=input.files[0];input.value='';if(!file)return;
      try{
        if(file.size>5242880)throw Error('补框表超过 5 MB，请检查文件。');
        const text=await file.text();
        if(d!==s.detail||!input.isConnected)return;
        const previous=m.cuts.size,count=M.importMarks(d,text);
        status();
        $('mr-export-msg').textContent='新导入 '+(m.cuts.size-previous)+' 处拆分、'+count+' 个手工框。'+(m.local?'可到回放中核对。':'浏览器存储失败，请保留导出的修正表。');
        $('mr-export-msg').classList.remove('mr-warning');
      }catch(e){
        if(!input.isConnected)return;
        $('mr-export-msg').textContent=e.message;$('mr-export-msg').classList.add('mr-warning');
      }
    };
  }
  actions.repairOpen=el=>editor(el.dataset.cam);
  Object.assign(B,{repairing,finishRepair,repairButton:button,attachRepairExport:attachExport});
})();
