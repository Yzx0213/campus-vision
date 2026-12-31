'use strict';
(() => {
  const C=window.Campus,B=C.b101,{$,state:s,esc,n,btn,icon,tag,actions,renderers}=C;
  const legacy=renderers.matches;
  let timer,playing=false,epoch=0;
  function stop(discard=true){
    clearTimeout(timer);playing=false;if(discard)epoch++;
    if($('b-play'))$('b-play').innerHTML=icon('play',15)+' 播放';
  }
  B.stop=stop;
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
  // Project the tracked footpoint and box into a clipped view of the saved replay.
  function crop(canvas,img,point,zoom,color){
    const w=img.naturalWidth,h=img.naturalHeight,c=canvas.getContext('2d');
    const [sec,x,y,bw,bh]=point,W=canvas.width,H=canvas.height;
    const scale=zoom?Math.min(H*.77/(bh*h),W*.78/(bw*w),6):Math.min(W/w,H/h);
    const dx=(size,frame,center)=>size<=frame?(frame-size)*.5:Math.min(0,Math.max(frame-size,frame*.5-center*size));
    const ox=dx(w*scale,W,x),oy=dx(h*scale,H,y-bh*.50);
    c.fillStyle='#10181c';c.fillRect(0,0,W,H);
    c.drawImage(img,ox,oy,w*scale,h*scale);
    const left=ox+w*scale*(x-bw/2),top=oy+h*scale*(y-bh),sw=bw*w*scale,sh=bh*h*scale;
    c.fillStyle='#08151c66';c.beginPath();c.rect(0,0,W,H);c.rect(left-3,top-3,sw+6,sh+6);c.fill('evenodd');
    c.lineWidth=3;c.strokeStyle=color;c.strokeRect(left-3,top-3,sw+6,sh+6);
    canvas.dataset.time=String(sec);
  }
  B.cropReplay=crop;
  function show(d){
    stop();
    const packet=d.b101,m=packet.meta,b=B.book(d),byId=new Map(packet.proposals.map(o=>[o.query,o]));
    const available=[...b.tracks.values()];
    const rows=available.map(t=>byId.get(t.id)||{query:t.id,display:'',candidates:'',base:'',manual:true});
    if(![0,1].every(side=>available.some(t=>t.side===side))){
      $('content').innerHTML=C.empty('至少一路没有行人轨迹','检查两路视频的起点和画面，或延长分析时长。',btn('输入质量','b101Quality')+' <button data-tab="overview" class="primary">分析其他视频</button>');return;
    }
    const params=new URLSearchParams(location.search);
    const selected=B.selection?.run===d.run_id&&B.selection.packet===packet.packet?B.selection:
      params.get('run')===d.run_id?{id:params.get('query'),target:params.get('peer')}:{};
    const rank=(q,r)=>q.priority.get(r.query)??rows.length;
    const q0=B.decisions(b);
    rows.sort((a,b)=>rank(q0,a)-rank(q0,b)||a.query.localeCompare(b.query));
    const overview=q=>[...q.matched,...q.disputes].map(g=>g.ids[0]).concat(q.review.map(r=>r.id));
    const preferredRow=overview(q0)[0];
    const initial=rows.find(r=>r.query===selected.id);
    let row=initial||rows.find(r=>r.query===preferredRow)||rows[0],target=initial?selected.target:'';
    // Human decisions override stale bookmarks; explicit visits to review history
    // can still open either side of a rejected pair for inspection or undo.
    if(!selected.explicit&&target){
      const known=q0.byId.get(row.query),k=B.pair(row.query,target);
      if(known?.peer!==target&&(b.votes.has(k)||q0.occupied.has(target)||q0.occupied.has(row.query)))target='';
    }
    let zoom=true,seq=[],tick=0,tracks=[],joint=[],pristine=true,preferred='auto';
    const key=()=>B.pair(row.query,target);
    const host=$('content');
    host.innerHTML=`<div class="stack" id="b-review">
      <div class="section-head"><div class="row">${tag('B10.1','good')}<h2>双镜对比</h2><span class="dim" id="b-counts"></span></div>
        <div class="row">${btn('输入质量','b101Quality','compact','chart')}<button class="compact" data-tab="sync">${icon('screen',16)} 多路回放</button></div></div>
      <div class="b-compare">
        <aside class="card b-queue"><div class="b-filter"><select id="b-filter" aria-label="筛选轨迹">
          <option value="pairs">配对概览</option><option value="focus">优先核对</option>
          <option value="review">全部待核对</option><option value="matched">已匹配</option><option value="auto">自动匹配</option>
          <option value="">全部轨迹</option>
          <option value="confirmed">人工确认</option><option value="checked">有人工判断</option><option value="gait">可比较步态</option>
          <option value="diff">步态对照有变化</option><option value="A">机位 A → B</option><option value="B">机位 B → A</option></select>
          <input id="b-find" aria-label="查找单镜编号" type="search" placeholder="搜索编号，如 A015" autocomplete="off"></div><div id="b-list" aria-label="查询轨迹"></div></aside>
        <section class="card b-compare-main">
          <div id="b-choice"></div>
          <div class="b-twins">${[0,1].map(i=>`<figure><figcaption id="b-label-${i}"></figcaption><div><canvas width="720" height="410" id="b-view-${i}" aria-label="${i?'候选':'查询'}轨迹"></canvas>
            <span id="b-time-${i}"></span><span class="b-read" id="b-read-${i}">读取画面…</span></div></figure>`).join('')}</div>
          <div class="b-scrub">
            <div class="row b-steps"><button class="compact" id="b-prev" aria-label="上一个画面" title="上一个画面">‹</button>
            <button class="compact" id="b-play">${icon('play',15)} 播放</button><button class="compact" id="b-next" aria-label="下一个画面" title="下一个画面">›</button></div>
            <input type="range" id="b-seek" min="0" step="1" aria-label="实测画面位置"><span id="b-clock" class="dim"></span>
            <div class="row b-tuning"><select id="b-alignment" aria-label="双镜对齐方式"><option value="joint">同时可见</option><option value="full">各自全程</option><option value="edge">离开与到达</option></select>
            <select id="b-speed" aria-label="播放速度"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
            <button id="b-zoom" class="compact">看全景</button></div>
          </div>
          <div id="b-mode-info" class="dim"></div>
          <div class="b-votes"><div id="b-vote-label" aria-live="polite"></div><div class="row">${Object.entries({same:'同一人',different:'不同人',uncertain:'不确定'}).map(([k,v])=>`<button data-vote="${k}">${v}</button>`).join('')}
          <button class="plain" id="b-undo">清除此对</button><button class="compact" id="b-undo-last">撤销上一步</button></div></div>
          <p hidden role="status" id="b-message" class="note"></p>
          <div id="b-explain"></div>
          <div class="row between"><small id="b-local" class="dim"></small><div class="row">
          <button id="b-import" class="plain">导入复核表</button><input type="file" hidden id="b-file" accept=".csv">
          ${btn('导出复核表','b101ReviewCsv','compact','down','id="b-export"')}</div></div>
        </section>
      </div>
      <section class="card" id="b-groups"></section></div>`;
    const selector=$('b-filter');
    // Count a link once whichever direction the comparison was opened in.
    const represented=(q,ids,id,peer)=>ids.includes(id)||ids.some(k=>{
      const e=q.byId.get(k);
      return e?.peer===id&&(!peer?k===q.byId.get(id)?.peer:k===peer);
    });
    selector.value=selected.filter??(preferredRow&&(!initial||represented(q0,overview(q0),row.query,target))?'pairs':'');
    const option=k=>selector.querySelector('option[value="'+k+'"]');
    function relevant(){
      const f=$('b-filter').value,search=$('b-find').value.trim().toUpperCase(),q=B.decisions(b);
      const entries=f==='pairs'?overview(q):f==='focus'?q.focus.map(t=>t.id):null;
      if(entries){
        const byQuery=new Map(rows.map(r=>[r.query,r]));
        const visible=entries.map(id=>byQuery.get(id)).filter(Boolean);
        if(!search)return visible;
        return visible.filter(r=>r.query.includes(search)||q.byId.get(r.query)?.peer?.includes(search));
      }
      const filter=r=>{
        const entry=q.byId.get(r.query);
        if(f==='review')return q.priority.has(r.query);
        if(f==='auto'||f==='matched')return (f==='matched'||entry?.kind==='auto')&&q.groupBy.get(r.query)?.ids[0]===r.query;
        return ({gait:['same','different'].includes(r.state),diff:r.state==='different',A:r.query[0]==='A',B:r.query[0]==='B',
          checked:q.touched.has(r.query),confirmed:entry?.kind==='confirmed'})[f]??true;
      };
      return rows.filter(r=>filter(r)&&(r.query.includes(search)||
        (['auto','matched','review'].includes(f)&&q.byId.get(r.query)?.peer?.includes(search))));
    }
    function list(reveal=false){
      const q=B.decisions(b),box=$('b-list'),scroll=[box.scrollTop,box.scrollLeft];
      const counts={pairs:['配对概览',overview(q).length],focus:['优先核对',q.focus.length],
        review:['全部待核对',q.review.length],matched:['已匹配',q.matched.length],auto:['自动匹配',q.automatic.length],'':['全部轨迹',rows.length]};
      for(const [k,[title,total]] of Object.entries(counts))option(k).textContent=title+' · '+total;
      option('focus').hidden=!q.focus.length||q.focus.length===q.review.length;
      if(selector.value==='focus'&&option('focus').hidden)selector.value='review';
      const visible=relevant(),active=visible.includes(row)?row:
        ['pairs','focus','matched','auto','review'].includes(selector.value)?
        visible.find(r=>r.query===target&&q.byId.get(r.query)?.peer===row.query):null;
      box.innerHTML=visible.map(r=>{
        const entry=q.byId.get(r.query),peer=entry?.peer||'',accepted=entry?.kind==='confirmed';
        const hint=accepted?(peer===r.display?'人工确认':'人工改配'):entry?.kind==='conflict'?'人工判断冲突':
          entry?entry.short:q.touched.has(r.query)?'已复核 · 暂无其它建议':'可手动配对';
        return `<button class="b-item" data-id="${esc(r.query)}" data-kind="${entry?.kind||'manual'}" title="${esc(entry?.reason||hint)}" aria-pressed="${r===active}"><span><b>${esc(r.query)}</b> → ${esc(peer||'待选')}</span>
          <small>${esc(hint)}</small></button>`;
      }).join('')||'<p class="dim">当前筛选下没有对应结果。</p>'+(selector.value!==''?'<button type="button" class="plain" id="b-find-all">在全部轨迹中查找</button>':'');
      if($('b-find-all'))$('b-find-all').onclick=()=>{selector.value='';list(true);$('b-find').focus()};
      box.scrollTop=scroll[0];box.scrollLeft=scroll[1];
      if(reveal){
        const el=box.querySelector('[aria-pressed=true]');
        if(el){box.scrollTop=el.offsetTop-box.clientHeight/2+el.clientHeight/2;box.scrollLeft=el.offsetLeft-box.clientWidth/2+el.clientWidth/2}
      }
    }
    $('b-list').onclick=e=>{const el=e.target.closest('button');if(el)choose(rows.find(r=>r.query===el.dataset.id))};
    $('b-filter').onchange=()=>{const item=relevant()[0];if(item)choose(item);list(true)};
    $('b-find').oninput=()=>list();
    function feedback(text,err=false){
      const msg=$('b-message');msg.hidden=!text;msg.textContent=text;msg.classList.toggle('warn',err);
    }
    function counts(){
      const q=B.decisions(b),vote=b.votes.get(key()),groups=[...q.matched,...q.disputes],good=q.matched,linked=good.find(g=>g.pairs.includes(key()));
      $('b-counts').textContent=`自动匹配 ${q.automatic.length} 组 · 人工确认 ${q.good.length} 组 · 待核对 ${q.review.length} 对`;
      if(q.focus.length&&q.focus.length<q.review.length){
        const pick=document.createElement('button');
        pick.type='button';pick.id='b-focus-first';pick.className='plain';pick.textContent='优先看 '+q.focus.length+' 对';
        pick.title='先检查模型推荐、分数高但有疑点或需要改配的轨迹。其余仍保留在全部待核对中。';
        pick.onclick=()=>{selector.value='focus';$('b-find').value='';selector.onchange()};
        $('b-counts').append('，其中',pick);
      }
      for(const el of host.querySelectorAll('[data-vote]'))el.setAttribute('aria-pressed',String(vote===el.dataset.vote));
      const accept=host.querySelector('[data-vote=same]');
      accept.textContent=linked?.automatic?'标为人工确认':'同一人';
      accept.title=linked?.automatic?'该组已自动生效，无需再次确认。亲自核对后可选此项。':'人工确认两条轨迹属于同一人';
      $('b-undo').disabled=!vote;$('b-undo-last').disabled=!b.history.length;$('b-export').disabled=!b.votes.size;
      $('b-vote-label').innerHTML=`<b>${esc(row.query)} ↔ ${esc(target)}</b> ${tag(B.labels[vote]||(linked?.automatic?'自动匹配':q.review.some(c=>c.key===key())?'待核对':'未匹配'),linked?'good':'')}`;
      if(!vote&&!linked)$('b-vote-label').insertAdjacentHTML('beforeend',btn('预览跟随','b101Preview','compact','track','title="临时跟随这两条轨迹，不会写入人工判断" data-query="'+esc(row.query)+'" data-other="'+esc(target)+'"'));
      $('b-local').textContent=`已记录 ${b.votes.size} 对 · ${b.local?'保存在本浏览器，反向共用':'无法持久保存，请先导出复核表'}`;
      const detailsOpen=$('b-groups').querySelector('details')?.open;
      const visit=(k,label)=>{const [x,y]=k.split(',');return btn(label||x+' ↔ '+y,'b101Query','compact','','data-query="'+esc(x)+'" data-other="'+esc(y)+'"')};
      $('b-groups').innerHTML=`<div class="section-head"><div class="row"><h2>已匹配的跨镜轨迹</h2>${tag(good.length+' 组','good')}</div>
        ${btn('导出轨迹 CSV','b101JourneyCsv','compact','down',good.length?'':'disabled')}</div>
        ${groups.map(g=>`<div class="b-group"><strong>${g.tips.length?'待排查':esc(g.label)+(g.automatic?' · 自动':' · 人工')}</strong><div class="row">${g.pairs.map(k=>visit(k)).join('')}</div>
        <span class="${g.tips.length?'b-warn':'dim'}">${g.tips.length?esc(g.tips.join('，'))+'，已暂停合并':`可见 ${n(g.unique/m.sample_rate,2)} 秒 · 同时可见 ${n(g.overlap/m.sample_rate,2)} 秒`}</span>${!g.tips.length?B.followButton(g,'双镜跟随'):''}</div>`).join('')}
        <p class="dim">高置信配对自动成组，人工判断优先。可选择「不同人」解除误配，或改选另一人后确认。预览不成组。两路按分析起点对齐，时长不重复计算。存在冲突的组暂停跟随和导出。</p>
        ${b.votes.size?`<details ${detailsOpen?'open':''}><summary>全部人工判断（${b.votes.size} 对）</summary><div class="row">${[...b.votes].map(([k,v])=>visit(k,k.replace(',',' ↔ ')+' · '+B.labels[v])).join('')}</div></details>`:''}`;

      if(linked)$('b-vote-label').insertAdjacentHTML('beforeend',btn('双镜跟随','b101Group','compact','track','data-group="'+esc(linked.label)+'" data-pair="'+esc(key())+'"'));
      const issue=groups.find(g=>g.pairs.includes(key())&&g.tips.length);
      if(issue)feedback(issue.tips.join('，')+'。请先排查该组的配对。',true);
      choices();explain(row);list();
    }
    function refresh(msg){feedback(msg);counts()}
    for(const el of host.querySelectorAll('[data-vote]'))el.onclick=()=>B.judge(d,row.query,target,el.dataset.vote,refresh);
    $('b-undo').onclick=()=>B.judge(d,row.query,target,null,refresh);
    $('b-undo-last').onclick=()=>{stop(false);if(B.undo(b))refresh('已撤销上一步。')};
    $('b-import').onclick=()=>$('b-file').click();
    $('b-file').onchange=async event=>{
      const f=event.target.files[0];event.target.value='';if(!f)return;
      try{
        if(f.size>5*1024*1024)throw Error('复核表超过 5 MB，请检查文件。');
        const text=await f.text();if(!event.target.isConnected)return;
        const size=B.importVotes(d,text);feedback('已核对并载入 '+size+' 对记录。');counts();
      }catch(e){if(event.target.isConnected)feedback(e.message,true)}
    };
    const frame=p=>Math.round(p[0]*m.sample_rate);
    function renderFrame(){
      const current=++epoch,points=seq[tick],started=performance.now();
      $('b-seek').value=tick;
      $('b-clock').textContent=(points?tick+1:0)+' / '+seq.length;
      $('b-prev').disabled=tick<=0;$('b-next').disabled=tick>=seq.length-1;
      if(!points)return;
      const loading=points.map((p,i)=>new Promise(resolve=>{
        const id=i?target:row.query,img=new Image();
        img.onload=()=>resolve(img);img.onerror=()=>resolve(null);
        img.src=C.frameURL(d,'cam_'+id[0],frame(p),'local');
      }));
      // Commit both frames together. A late response must never paint a prior pair.
      Promise.all(loading).then(images=>{
        if(current!==epoch||!$('b-view-0'))return;
        images.forEach((img,i)=>{
          const canvas=$('b-view-'+i),msg=$('b-read-'+i),label=$('b-time-'+i),point=points[i];
          if(!img){
            msg.textContent='画面暂不可用';msg.hidden=false;canvas.style.visibility='hidden';label.textContent='';delete canvas.dataset.time;
            return;
          }
          crop(canvas,img,point,zoom,i?'#ffc564':'#56ebcc');
          msg.hidden=true;label.textContent=n(point[0],2)+' s'+(point[6]==='manual'?' · 人工补框':'');canvas.style.visibility='visible';
        });
        if(playing){
          if(tick>=seq.length-1){stop();return}
          const interval=1000/m.sample_rate/Number($('b-speed').value);
          timer=setTimeout(()=>{tick++;renderFrame()},Math.max(0,interval-(performance.now()-started)));
        }
      });
    }
    // Determine chronology from observed endpoints, not from which side
    // initiated a query. Reversing the query must not reverse the trip.
    function transition(){
      if(m.mode==='unspecified'||tracks.length!==2||tracks.some(t=>!t.length))return null;
      for(const i of [0,1]){
        const end=tracks[i].at(-1)[0],start=tracks[1-i][0][0];
        if(start>end)return {early:i,end,start};
      }
      return null;
    }
    function align(){
      stop();
      const mode=$('b-alignment').value,edge=mode==='edge',count=Math.max(1,Math.round(2*m.sample_rate));
      const travel=transition(),early=travel?.early??0;
      const sides=edge?tracks.map((t,i)=>i===early?t.slice(-count):t.slice(0,count)):tracks;
      const len=Math.max(...sides.map(r=>r.length));
      seq=mode==='joint'?joint:sides.every(r=>r.length)?Array.from({length:len},(_,i)=>sides.map(t=>t[Math.round(i*(t.length-1)/Math.max(1,len-1))])):[];
      const ids=[row.query,target];
      $('b-mode-info').textContent=edge&&travel?
        ids[early]+' 末次观测 '+n(travel.end,1)+' 秒 → '+ids[1-early]+' 首次观测 '+n(travel.start,1)+' 秒，间隔 '+n(travel.start-travel.end,1)+' 秒。两侧分时对照，时间从各自分析起点算起。':
        (mode==='joint'?'按两路分析起点对齐，仅播放同时有实测框的画面。':
        (joint.length?'':'无共同实测时刻。')+(edge?'左侧末段与右侧开头各取最多 '+count+' 个实测点，两边时间独立。':'按两条轨迹各自的进度对照，两边时间独立。'))+' 点击摄像头名称跳到首次出现。';
      pristine=true;tick=edge?0:Math.floor(seq.length/2);
      $('b-seek').max=Math.max(0,seq.length-1);$('b-play').disabled=$('b-seek').disabled=seq.length<2;
      if(!seq.length)for(const i of [0,1])$('b-read-'+i).textContent='没有实测帧';
      renderFrame();
    }
    function choices(){
      const r=row,rev=rows.find(o=>o.query===target),main=r.display===target,alts=B.candidates(r);
      const q=B.decisions(b),next=q.byId.get(r.query),v=b.votes.get(key()),issue=next?.kind==='conflict';
      const manual=B.resolve(b,r.query),isNext=next?.peer===target;
      const state=issue&&v==='same'?'判断冲突':manual.includes(target)?(main?'人工已确认':'人工已改配'):
        v?B.labels[v]:isNext?(next.kind==='auto'?'自动匹配':next.kind==='weak'?next.short:'需核对'):alts.includes(target)?'备选对照':'手动选取';
      const human=[r.query,target].some(id=>b.tracks.get(id)?.manual);
      const evidence=q.held.get(key()),alternate=q.alternates.get(r.query)||q.alternates.get(target);
      const mark=evidence?.pin,mk=mark&&B.markers?.prepare(d);
      const checkMoment=mark&&!v&&!evidence.channel&&mk?.allowed&&!mk.cuts.has(mark.id)
        &&B.markers.canSplit(mk,mark.id,mark.frame);
      const cross=alternate?.key===key()?alternate:null;
      const compare=(id,peer,txt)=>`<button class="compact" data-rival="${esc(id)}" data-peer="${esc(peer)}">${esc(txt)}</button>`;
      const rivals=evidence?[...evidence.rivals,...evidence.duplicates].map(v=>{
        const repeat=evidence.duplicates.includes(v);
        const overlap=v.common>=10&&v.near>=.6*v.common?'两条同镜轨迹有 '+v.near+' 帧明显重叠，请留意重复框。':'';
        const scores=v.id+' 也指向 '+v.peer+'，外观相似度 '+v.score.toFixed(4)+'，本对 '+evidence.score.toFixed(4)+'。';
        const text=repeat?v.primary+' 与 '+v.id+' 同镜框持续重叠 '+v.common+' 帧'+(v.coherent?'，移动一致':'')+'，疑似重复检测。'+
          (v.coherent?scores:'保留两个原编号。'):v.fragment?v.primary+' 和 '+v.id+' 前后相隔 '+v.fragment.gap.toFixed(1)+' 秒，运动衔接。原编号保留，可对照核实。':scores+overlap;
        return `<div class="b-rival"><span>${esc(text)}</span>${compare(v.id,v.peer,'对比 '+v.id+' ↔ '+v.peer)}</div>`;
      }).join(''):cross?`<div class="b-rival">${compare(cross.primary,cross.peer,'返回主配对 '+cross.primary+' ↔ '+cross.peer)}</div>`:'';
      const why=issue?next.reason:v==='different'?'已排除这对轨迹，不再推荐。':v==='uncertain'?'已暂存，不再提示这对轨迹。':
        v==='same'?'已确认，可双镜跟随。':isNext?next.reason:[r.query,target].some(id=>q.groupBy.get(id)?.automatic)?'确认新配对后，将替换涉及的自动匹配。':q.occupied.has(target)?'另一条轨迹已有人工配对，确认时会检查冲突。':
        human?'包含人工新增轨迹，无自动匹配分数。请自行选择另一机位的轨迹。':'请对照两路画面。';
      const titleFor=a=>{
        const judged=b.votes.get(B.pair(r.query,a));
        if(judged)return B.labels[judged];
        if(next?.peer===a)return next.short||'需核对';
        return q.occupied.has(a)?'已与其它轨迹配对':'';
      };
      $('b-choice').innerHTML=`<div class="row between"><div class="row"><h2>${esc(r.query)} → ${esc(target)}</h2>
        ${tag(state,manual.includes(target)||state==='自动匹配'?'good':state==='需核对'||issue?'amber':'')}</div><div class="row">
        <button class="compact" id="b-reverse" title="交换左右机位，核对同一对轨迹">${icon('split',15)} 反向核对</button>
        <button class="compact" data-action="b101Pick" data-anchor="${esc(r.query)}" data-other="${esc(target)}">${icon('review',15)} 画面点选</button></div></div>
        <div class="b-decision-reason">${esc(why)}
          ${checkMoment?btn('检查 '+mark.id+' · '+n(mark.frame/b.rate,1)+' 秒','b101CheckMoment','compact b-moment','',
            'title="并排查看疑点前后画面，确认换人后可拆分" data-pair="'+esc(key())+'"'):''}
          ${next&&!isNext&&next.kind!=='conflict'?`<button class="plain" id="b-use-next">${next.kind==='confirmed'?'查看已确认':next.kind==='auto'?'查看自动匹配':'查看建议'} ${esc(next.peer)} ${icon('right',13)}</button>`:''}</div>
        ${rivals}
        <div class="b-candidates"><small>${alts.length?'原始排序':'无模型候选'}</small>${alts.map((a,i)=>{
          const vote=b.votes.get(B.pair(r.query,a));
          return `<button data-alt="${esc(a)}" data-result="${vote||''}" class="compact" aria-pressed="${target===a}" title="${esc(titleFor(a)||'未复核')}"><small>${i+1}</small> ${esc(a)}${vote?`<em class="b-mark">${({same:'✓',different:'×',uncertain:'?'})[vote]}</em>`:''}</button>`;
        }).join('')}
        <label class="b-other">全部轨迹<select id="b-other" aria-label="从另一机位全部轨迹中选择">${[...b.tracks.values()].filter(t=>t.side!==b.tracks.get(r.query).side).map(t=>B.option(t,titleFor(t.id))).join('')}</select></label></div>`;
      for(const el of $('b-choice').querySelectorAll('[data-rival]'))el.onclick=()=>{
        $('b-filter').value='';$('b-find').value='';
        choose(rows.find(r=>r.query===el.dataset.rival),el.dataset.peer);list(true);
      };
      for(const el of $('b-choice').querySelectorAll('[data-alt]'))el.onclick=()=>choose(row,el.dataset.alt);
      if($('b-use-next'))$('b-use-next').onclick=()=>choose(row,next.peer);
      $('b-other').value=target;
      $('b-other').onchange=e=>choose(row,e.target.value);
      $('b-reverse').onclick=()=>{
        if(!rev)return;
        const ids=relevant().map(r=>r.query);
        if(!(ids.includes(rev.query)||(['pairs','focus','auto','matched','review'].includes(selector.value)&&
            represented(q,ids,rev.query,row.query)))){
          selector.value=represented(q,overview(q),rev.query,row.query)?'pairs':'';
          $('b-find').value='';
        }
        choose(rev,row.query);list(true);
      };
    }
    function choose(r,id){
      if(!r)return;
      stop();row=r;target=id&&b.valid.has(B.pair(row.query,id))?id:B.targetFor(b,row);
      B.selection={run:d.run_id,packet:packet.packet,id:r.query,target,filter:selector.value};feedback('');
      const url=new URL(location.href);
      if(url.searchParams.get('run')===d.run_id){
        url.searchParams.set('query',row.query);url.searchParams.set('peer',target);
        history.replaceState(history.state,'',url);
      }
      tracks=[r.query,target].map((id,i)=>{
        const pts=b.tracks.get(id).points.filter(p=>!p[5]),cam='摄像头 '+id[0];
        $('b-label-'+i).innerHTML=`<span><button class="plain" data-first="${i}" aria-label="${cam}，跳到 ${esc(id)} 首次出现的画面" title="跳到首次出现" ${pts.length?'':'disabled'}>${cam}</button> <strong>${esc(id)}</strong></span>${btn('单镜跟随','followSingle','plain','track','data-side="'+i+'" data-person="'+esc(id)+'"')}`;
        $('b-label-'+i).querySelector('[data-first]').onclick=()=>{if(pts.length)C.jump('cam_'+id[0],frame(pts[0]))};
        $('b-time-'+i).textContent='';const msg=$('b-read-'+i);msg.textContent='读取画面…';msg.hidden=false;
        const canvas=$('b-view-'+i);canvas.style.visibility='hidden';delete canvas.dataset.time;
        return pts;
      });
      const [a,v]=tracks,other=new Map(v.map(x=>[frame(x),x]));
      joint=a.map(x=>[x,other.get(frame(x))]).filter(x=>x[1]);
      const aligner=$('b-alignment');
      aligner.options[0].disabled=!joint.length;
      aligner.value=preferred==='auto'||(preferred==='joint'&&!joint.length)?(joint.length>=5?'joint':transition()?'edge':'full'):preferred;
      counts();align();
    }
    function explain(r){
      const main=r.display===target,compared=['same','different'].includes(r.state);
      const changed=r.base!==r.display;
      const original=r.display&&b.votes.get(B.pair(r.query,r.display));
      const current=B.decisions(b).byId.get(r.query);
      const archived=original==='different'||original==='uncertain'||
        (r.display&&current&&current.peer!==r.display&&current.kind!=='conflict');
      const gaitText=r.state==='different'&&m.gait==='compare'?
        '步态仅作对照，加入后首选会变为 '+r.gait+'。实际排序未变，这不表示两人身份不同':
        r.state==='different'&&changed?'已启用步态调整，首选从 '+r.base+' 改为 '+r.display:B.stateText[r.state]||'无可用的模型排序';
      const facts=`<div class="b-facts${changed?'':' b-brief'}">
        ${changed?`<div><small>加入步态前</small><strong>${esc(r.base||'—')}</strong></div>`:''}
        <div><small>步态对照</small><strong>${compared?esc(r.gait):'—'}</strong></div>
        <div><small>模型原始首选</small><strong>${esc(r.display||'—')}</strong></div>
        <div title="仅模型原始结果提供相似度"><small>本对外观相似度</small><strong>${main?n(r.reid_similarity,4):'—'}</strong></div></div>
        <p class="dim">${esc(gaitText)}。${main?'外观相似度不代表同人概率。':'只显示原始结果的相似度。'}</p>`;
      const history=original==='different'?'原配对已排除':original==='uncertain'?'原配对已暂存':'已切换配对';
      const split=[row.query,target].some(id=>b.tracks.get(id)?.cutAt!=null);
      const privacy=d.summary.settings.privacy==='tracks'?'<p class="dim">本任务仅保留轨迹，无原始外观可供复核。</p>':
        split?'<p class="dim">已拆分轨迹。原模型分数按拆分前的整段计算，请按当前片段核对。</p>':'';
      const evidence=main&&!split&&B.decisions(b).held.get(key());
      let extra='';
      if(evidence){
        const v=evidence,data=v.data,h=v.routeHint;
        const details=[v.joint?'共同实测 '+v.joint+' 帧，覆盖较短轨迹的 '+Math.round(100*v.joint/v.small)+'%。最长连续观测 '+(v.sync.best||v.joint)+' 帧。':
          v.travel?v.travel.label+'，相隔 '+n(v.travel.gap,1)+' 秒。间隔按两段视频所选起点对齐。':'两路没有共同实测时刻。'];
        if(v.physics.detail)details.push(v.physics.detail);
        else if(v.joint)details.push('相同时间出现不能单独证明在同一位置。');
        if(h)details.push('同方向、出入口相近的 '+h.n+' 对候选间隔中位数为 '+n(h.median,1)+' 秒，仅供对比。');
        if(v.interval)details.push('两侧都能看到行人靠近画面下沿离开或从下沿进入。另有 '+v.interval.n+' 对相似进出轨迹，间隔中位数为 '+n(v.interval.median,1)+' 秒。');
        if(v.pin)details.push('定位点对应轨迹中断、运动突变或人框重叠，不能单凭这一帧判断换人。');
        if(data&&Number.isFinite(data.margin))details.push('两路基础匹配分相对其他候选的最小分差为 '+n(data.margin,3)+'。');
        if(data&&Number.isFinite(data.visual))details.push('辅助外观相似度 '+n(data.visual,3)+'。');
        extra=`<details class="b-evidence"><summary>查看匹配依据</summary>${details.map(line=>`<p>${esc(line)}</p>`).join('')}</details>`;
      }
      $('b-explain').innerHTML=(archived?`<details><summary>${history} · 查看原始模型依据</summary>${facts}</details>`:facts+extra)+privacy;
    }
    $('b-alignment').onchange=e=>{preferred=e.target.value;align()};
    $('b-play').onclick=()=>{
      if(playing){stop();renderFrame();return}
      if(pristine||tick>=seq.length-1)tick=0;
      pristine=false;playing=true;$('b-play').innerHTML=icon('pause',15)+' 暂停';renderFrame();
    };
    function seek(i){stop();pristine=false;tick=Math.max(0,Math.min(i,seq.length-1));renderFrame()}
    $('b-seek').oninput=e=>seek(+e.target.value);
    $('b-prev').onclick=()=>seek(tick-1);$('b-next').onclick=()=>seek(tick+1);
    $('b-zoom').onclick=e=>{zoom=!zoom;e.currentTarget.textContent=zoom?'看全景':'看局部';clearTimeout(timer);renderFrame()};
    choose(row,target);list(true);
  }
  renderers.matches=()=>s.detail?.b101?show(s.detail):legacy();
})();
