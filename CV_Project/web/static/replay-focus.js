'use strict';
(() => {
  const C=window.Campus,{$,esc,time,icon,btn,state:s,actions,camLabel,camNo,replay:R}=C;
  const cameraNo=cam=>'CAM '+camNo(cam);
  function fit(host){
    const layer=host.querySelector('.person-layer');
    if(!layer)return;
    const ratio=+layer.dataset.ratio;
    const w=Math.min(host.clientWidth,host.clientHeight*ratio);
    layer.style.width=w+'px';layer.style.height=w/ratio+'px';
  }
  const observer=new ResizeObserver(entries=>entries.forEach(o=>fit(o.target)));
  const clean=()=>observer.disconnect();
  const ratio=(value,n)=>100*value/n+'%';
  function position(row,camera){
    const {width:w,height:h}=camera;
    return `left:${ratio(row.x,w)};top:${ratio(row.y,h)};width:${ratio(row.w,w)};height:${ratio(row.h,h)}`;
  }
  function highlight(d,row,mode,person){
    const cam=d.cameras[row.t.cam],points=R.trail(d,row,mode,person.measured);
    const x=ratio(row.x+row.w/2,cam.width),y=ratio(row.y,cam.height);
    const tag=person.reviewPair?(person.preview?(person.kind==='weak'?'候选':'待核对'):person.id)+' · ':'';
    const estimated=row.source==='linear'?' · 估算':row.source==='manual'?' · 手补':'';
    return `<i class="person-emphasis" style="${position(row,cam)}"></i>
      <svg class="selected-path" aria-hidden="true" viewBox="0 0 ${+cam.width} ${+cam.height}" preserveAspectRatio="none">
        <polyline points="${points}" fill="none" vector-effect="non-scaling-stroke"/>
      </svg>
      <span class="person-label" style="--px:${x};--py:${y}">${esc(tag+row.t.id)}${d.b101?estimated:' · '+esc(row.t.local)}</span>`;
  }
  // Jump only to an actual observation. Never project a box into a blind spot.
  function away(journey,cam,desynced){
    const normal=desynced?'此刻缺帧 · 显示邻近帧':'此机位暂未观测到目标';
    const {person,ticks,cursor,point}=journey;
    if(person.reviewPair){
      for(const step of [1,-1]){
        const first=step<0&&point?.gap?cursor:cursor+step;
        for(let i=first;i>=0&&i<ticks.length;i+=step){
          const row=ticks[i].byCam.get(cam);
          if(!row||!person.measured.has(row.t.id+'/'+row.f))continue;
          const label=(step>0?'跳至 ':'回看 ')+row.t.id+' · '+C.n(row.sec,1)+' 秒';
          return `<div class="person-away cross-away"><span>${desynced?'该时刻缺帧':'此刻无目标观测'}</span>
            ${btn(label,'followSeen','compact','play','data-tick="'+i+'"')}</div>`;
        }
      }
    }
    return `<span class="person-away">${normal}</span>`;
  }
  function reviewedBoxes(d,cam,rows,selected,clean){
    const w=cam.width,h=cam.height,unit=w/1280,book=C.b101.book(d);
    const labelPositions=[],groups=C.b101.decisions(book).groupBy,paths=[];
    const boxes=rows.filter(p=>p!==selected&&p.source!=='manual'&&p.source!=='linear').map(p=>{
      const id=p.t.id,child=!!book.tracks.get(id)?.splitFrom;
      const g=groups.get(id);
      if(!clean&&!g)return '';
      const color=g?(g.automatic?'#55e4e2':'#77ef98'):child?'#a9f0ff':id[0]==='A'?'#96c6f3':'#ffca68';
      const label=(g?g.label+(clean?' '+id:''):id);
      const tw=(label.length*10.4+9)*unit,th=22*unit,x=Math.max(0,Math.min(w-tw,p.x));
      let y=Math.max(0,p.y-th*(clean?1:2));
      for(let i=0;i<3&&labelPositions.some(q=>q.x<x+tw&&x<q.r&&Math.abs(y-q.y)<th);i++)
        y=y>=th?y-th:Math.min(h-th,y+th);
      labelPositions.push({x,y,r:x+tw});
      if(clean)paths.push(`<polyline points="${R.trail(d,p,'local',null,24)}" fill="none" stroke="${color}" stroke-width="${unit*1.8}" opacity=".83"/>`);
      return `<g data-track="${esc(id)}" data-group="${esc(g?.label||'')}"><rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" fill="none" stroke="${color}" stroke-width="${unit*2}"/>
        <rect x="${x}" y="${y}" width="${tw}" height="${th}" rx="${unit*2}" fill="${color}"/>
        <text x="${x+4*unit}" y="${y+16.5*unit}" fill="#13272a" font-family="monospace" font-size="${17*unit}" font-weight="bold">${esc(label)}</text></g>`;
    });
    return `<svg class="review-boxes" aria-hidden="true" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${paths.join('')}${boxes.join('')}</svg>`;
  }
  function decorate(host,d,cam,f,journey,mode,desynced=false){
    const rows=R.rowsAt(d,cam.camera_id,f);
    const picked=journey&&rows.find(p=>journey.person.measured?
      journey.person.measured.has(p.t.id+'/'+p.f)||journey.person.anchor===p.t.id+'/'+p.f:p.t.id===journey.person.id);
    const show=picked&&!desynced;
    if(d.b101&&host.id==='frame-'+cam.camera_id)C.b101.splitButton?.(d,cam.camera_id,journey,show?picked:null);
    host.classList.toggle('person-muted',!!journey&&!show);
    host.classList.toggle('person-chosen',!!show);
    host.closest('.camera')?.classList.toggle('person-here',!!show);
    host.querySelector('.person-layer')?.remove();
    if(!cam.width||!cam.height||(!rows.length&&!journey))return;
    const layer=document.createElement('div');
    layer.className='person-layer';
    layer.dataset.ratio=cam.width/cam.height;
    const reviewed=d.b101&&C.b101.reviewBackground(d,cam.camera_id);
    // Smaller overlapping boxes sit on top. The camera menu also lists fully occluded buttons.
    const targets=[...rows].sort((a,b)=>b.w*b.h-a.w*a.h).map(row=>{
      const label=(d.b101?C.camName(row.t.cam):camLabel(row.t.cam)+' · '+row.t.local)+' · '+row.t.id+(C.b101?.picking?.()?'，选中此轨迹':d.b101?'，点击联动另一机位':'，从头跟随回放');
      const source=reviewed&&show&&row===picked?'':row.source==='manual'?'手补':row.source==='linear'?'估算':
        d.b101&&!reviewed&&C.b101.book(d).tracks.get(row.t.id)?.splitFrom&&(!show||row!==picked)?'已拆分':'';
      const title=(source?source+' · ':'')+label;
      return `<button type="button" class="person-hit" data-action="followId" data-person="${esc(row.t.id)}" data-key="${esc(row.t.key)}" style="${position(row,cam)}" aria-label="${esc(title)}" title="${esc(title)}"${source?' data-repair="'+source+'"':''}></button>`;
    }).join('');
    layer.innerHTML=(d.b101?reviewedBoxes(d,cam,rows,show?picked:null,reviewed):'')+
      (show?highlight(d,picked,mode,journey.person):journey?away(journey,cam.camera_id,desynced):'')+targets;
    host.append(layer);fit(host);observer.observe(host);
    C.b101?.markBoxes?.(host);
  }
  function counter(cam,d,f,count){
    const el=$('count-'+cam.camera_id);
    const rows=R.rowsAt(d,cam.camera_id,f);
    const added=rows.filter(row=>row.source==='manual').length;
    const label=count==null?'第 '+f+' 帧':(d.b101?'检出 ':'在场 ')+count+' 人'+(added?' + 补 '+added:'');
    el.innerHTML=esc(label)+(rows.length?'<i class="pick-caret" aria-hidden="true"></i>':'');
    el.disabled=!rows.length;
    el.title=rows.length?'选择此帧中的行人':label;
    el.setAttribute('aria-label',camLabel(cam.camera_id)+'，'+label+(rows.length?'，选择行人':''));
  }
  function session(journey){
    const bar=$('follow-session');
    if(!bar)return;
    const player=$('player');
    bar.hidden=!journey;player.classList.toggle('following',!!journey);
    if(journey?.person.kind)player.dataset.follow=journey.person.kind;
    else delete player.dataset.follow;
    if(!journey){
      bar.replaceChildren();delete bar.dataset.person;
      player.querySelectorAll('.mr-cut').forEach(button=>button.hidden=true);
      // Clear selection synchronously. Never wait for a network round-trip to remove an overlay.
      player.querySelectorAll('.person-emphasis,.person-label,.selected-path,.person-away').forEach(node=>node.remove());
      player.querySelectorAll('.person-muted,.person-chosen,.person-here').forEach(node=>{
        node.classList.remove('person-muted','person-chosen','person-here');
      });
      return;
    }
    const {person}=journey;
    const cams=[...new Set(person.tracks.map(t=>t.cam))];
    bar.innerHTML=`<div class="follow-caption"><b>${icon('track',16)} 跟随 ${esc(person.id)}</b>
      <span id="follow-now"></span></div><div class="follow-options">
      ${person.links.length?btn('双镜对比','pair','compact','split','data-i="'+person.links[0]+'"'):'<span class="single-view">'+(cams.length===1?'仅此机位':'未记录跨镜配对')+'</span>'}
      ${btn('从头播放','followRestart','compact','refresh')}${btn('退出跟随','followLeave','compact','close')}</div>`;
    bar.dataset.person=person.id;
    if(s.detail?.b101){
      if(person.reviewPair){
        const [from,to]=person.reviewPair;
        const attrs='data-query="'+esc(from)+'" data-other="'+esc(to)+'"';
        const caption=bar.querySelector('.follow-caption b');
        caption.textContent=person.preview?
          (person.kind==='weak'?'单向候选':'待核对')+' · '+from+' ↔ '+to+' · 仅预览':
          (person.kind==='auto'?'自动匹配':'人工已确认')+' · '+person.id+' · '+from+' ↔ '+to;
        caption.title=person.reason;
        bar.querySelector('.single-view').outerHTML=(person.preview?
          btn(person.replacing?'改配 '+person.replacing:'确认同一人','b101PreviewJudge','compact live-accept','',attrs+' data-verdict="same" title="'+(person.replacing?'确认同一人并替换原自动匹配':'确认这两条轨迹属于同一人')+'"'):'')+
          (person.preview||person.kind==='auto'?
          btn('排除这对','b101PreviewJudge','compact','',attrs+' data-verdict="different"'):'')+
          btn(person.preview?'更换候选':person.kind==='auto'?'查看或改配':'查看配对','b101Query','compact','split',attrs)+
          btn('单镜跟随','followSingle','compact','','data-person="'+esc(from)+'" title="只跟随 '+esc(from)+'，不修改判断"');
        return;
      }
      const hasOther=[...C.b101.book(s.detail).tracks.keys()].some(id=>id[0]!==person.id[0]);
      const hint=bar.querySelector('.single-view');
      const link=C.b101.decisions(C.b101.book(s.detail)).byId.get(person.id);
      const pair=link?'data-query="'+esc(person.id)+'" data-other="'+esc(link.peer)+'"':'';
      const fast=link&&link.kind!=='conflict'?btn('双镜联动','followId','compact','track','data-person="'+esc(person.id)+'"'):'';
      const rematch=C.b101.canRematch(s.detail,person.id);
      const why=link?.kind==='conflict'?'配对冲突，需人工核对':!link&&!rematch?'暂无可联动候选':'';
      const rerank=rematch?btn('重新匹配','segmentMatch','compact live-accept','', 'data-person="'+esc(person.id)+'" title="只按当前片段的外观查找另一机位"'):'';
      if(hasOther)hint.outerHTML=(why?'<span class="single-view">'+why+'</span>':'')+rerank+fast+btn('查另一机位','b101Query','compact','split',pair||'data-query="'+esc(person.id)+'"')+
        btn('选另一人纠错','b101Pick','compact','review','data-anchor="'+esc(person.id)+'"');
      else hint.textContent=s.detail.summary.settings.privacy==='tracks'?'另一机位暂无轨迹':'另一机位暂无轨迹，若有漏检可用「补框」';
    }
  }
  function update(journey,point){
    const line=$('follow-now');
    if(!line||!journey)return;
    const names=[...point.byCam.values()].sort((a,b)=>a.t.cam.localeCompare(b.t.cam))
      .map(p=>s.detail?.b101?C.camName(p.t.cam)+' · '+p.t.id:cameraNo(p.t.cam)+' · '+p.t.local);
    const info=R.nextBreak(journey.ticks,journey.cursor,point);
    let hint='';
    if(names.length>1)hint='双镜同时可见';
    if(info?.skip)hint=(info.switchCam?'跨镜间隔 ':'观测中断 ')+C.n(info.delta,1)+' 秒 · 播放时跳过';
    if(!info)hint='回放结束';
    if(point.gap){
      const next=journey.ticks[journey.cursor+1];
      const last=journey.ticks[journey.cursor];
      hint='此刻未观测到目标 · '+(next?'下次出现 '+C.n(next.sec,1):'上次出现 '+C.n(last.sec,1))+' 秒';
      if(s.detail?.b101){
        const m=C.b101.markers.prepare(s.detail);
        const part=journey.person.tracks.find(t=>m.cuts.get(t.id)<=s.frame);
        if(part)hint='后段已拆为 '+C.b101.markers.tailId(m,part.id)+' · 原编号未出现';
      }
    }
    const person=journey.person;
    if(person.reviewPair){
      const why=person.kind==='risk'?person.short:'';
      const single=$('follow-session').querySelector('[data-action="followSingle"]');
      if(single){
        const ids=[...point.byCam.values()].map(p=>p.t.id);
        single.dataset.person=ids.includes(person.reviewPair[0])||!ids.length?person.reviewPair[0]:ids[0];
        single.title='只跟随 '+single.dataset.person+'，不修改判断';
      }
      const here=point.gap?'':names.length>1?'双镜同时可见':person.crossing&&!info?.skip?person.crossing:names[0];
      line.textContent=[why,here,hint==='双镜同时可见'?'':hint].filter(Boolean).join(' · ');
      line.title=person.reason;
    }else line.textContent=[names.join(' ／ '),hint].filter(Boolean).join('　');
    line.dataset.cams=[...point.byCam.keys()].sort().join(' ');
    line.dataset.index=journey.cursor;
    line.dataset.length=journey.ticks.length;
    if(point.gap){$('follow-find')?.remove();return}
    const run=s.detail?.run_id||'';
    if(!/^scout_(corridor|plaza)_b(8|9|9s)$/.test(run))return;
    const options=$('follow-session')?.querySelector('.follow-options');
    if(!options)return;
    const index=window.B9_RECOVERY?.[run]||{};
    const tracks=[...point.byCam.values()].map(r=>r.t);
    const t=tracks.sort((a,b)=>(index[b.key]?.n||0)-(index[a.key]?.n||0))[0];
    if(!t)return;
    let a=$('follow-find');
    if(!a){
      a=document.createElement('a');a.id='follow-find';a.target='_blank';a.rel='noopener';
      a.className='follow-find';a.onclick=()=>C.pause();options.prepend(a);
    }
    const entry=index[t.key],n=entry?.n||0;
    const suffix=n?'续轨候选 '+n+' 条':'无同镜候选 · 查跨镜';
    a.textContent=(!info?'片段结束 · ':'')+t.local+' '+suffix+' ↗';
    a.classList.toggle('at-end',!info);
    a.title=n?'仅供复核，查看下一段的间隔、外观、运动与原预测':'查看当前片段与另一机位候选';
    a.href='/static/b9.html?v='+run.split('_')[2].toUpperCase().replace('B9S','B9-S')+'&scene='+run.split('_')[1]+'&track='+encodeURIComponent(t.key)+'#find';
  }
  function roster(id){
    C.pause();
    const d=s.detail,frame=$('frame-'+id);
    if(!frame?.querySelector('img'))return;
    const f=+frame.dataset.frame,rows=R.rowsAt(d,id,f);
    if(!rows.length)return;
    const choices=d.b101?C.b101.decisions(C.b101.book(d)).byId:null;
    C.modal('选择行人 · '+(d.b101?C.camName(id):camLabel(id)),
      `<div class="pick-summary">第 ${f} 帧 · ${time(d.cameras[id].frame_timestamps_sec[f])}　${C.b101?.picking?.()?'点击编号选择纠错对象':d.b101?'点击编号，在当前时刻联动另一机位':'从首次出现开始回放'}</div>
       <div class="pick-list">${rows.map(({t,source})=>{
         const p=R.index(d).people.get(t.id);
         const pick=choices?.get(t.id);
         const status=choices?({auto:'自动匹配',confirmed:'人工确认',conflict:'有冲突',suggest:'待核对',risk:'待核对',weak:'单向候选'}[pick?.kind]||'仅此机位'):(p.links.length?'跨镜关联':'仅此机位');
         const detail=choices?(source==='manual'?'手补':source==='linear'?'估算':''):t.local;
         return `<button type="button" data-action="followId" data-person="${esc(t.id)}">
           <b>${esc(t.id)}</b><span>${esc(detail)}</span><span class="pick-kind">${status}</span>${icon('play',14)}</button>`;
       }).join('')}</div>`);
  }
  function full(id,f,mode,url){
    const d=s.detail,cam=d.cameras[id];
    C.modal(camLabel(id)+' · 第 '+f+' 帧',
      `<div id="follow-full" class="screen" style="aspect-ratio:${+cam.width||16}/${+cam.height||9}"><img alt="当前帧" src="${esc(url)}"></div>
      <div class="dim follow-full-note">${C.b101?.picking?.()?'点击行人框，选为纠错对象。':d.b101?'点击人框，在当前时刻联动另一机位。':'点击行人框，从首次出现开始跟随回放。'}</div>`,true);
    const host=$('follow-full');
    decorate(host,d,cam,f,null,mode);
    $('modal').addEventListener('close',()=>observer.unobserve(host),{once:true});
  }
  function start(id,{frame=s.frame,playing=s.playing,single=false,exact=false}={}){
    if(!C.valid())return;
    if(C.b101?.picking?.())return C.b101.pickId(id);
    const person=R.index(s.detail).people.get(id);
    if(!person)return;
    if($('modal').open)$('modal').close();
    if(s.tab!=='sync')C.tab('sync');
    if(!s.detail.b101)return C.beginFollow(person);
    const opts={frame,playing,exact};
    if(!single&&C.b101.followFrom(s.detail,id,opts))return;
    C.beginFollow(person,opts);
  }
  function openBookmark(d){
    const params=new URLSearchParams(location.search);
    if(params.get('run')!==d.run_id||s.tab!=='sync')return;
    const selected=params.get('pair'),follow=params.get('follow');
    if(selected){
      const i=d.links.findIndex(l=>l.anon_id===selected);
      if(i>=0&&R.pair(d,d.links[i]))C.story.open(i,false);
    }else if(follow){
      const anchored=d.b101&&params.has('frame');
      const id=d.b101?C.b101.markers.legacyId(d,follow):follow;
      const m=d.b101&&C.b101.markers.prepare(d);
      const split=anchored&&m.cuts.has(C.b101.markers.baseId(m,id));
      start(id,{frame:anchored?s.frame:0,playing:!anchored,exact:!!split});
    }
  }
  // Frame swaps replace hit boxes. Hold the pressed frame until click lands.
  document.addEventListener('pointerdown',event=>{
    const hit=event.target.closest?.('#player .person-hit,#player [data-action="followSeen"]');
    if(!hit||!s.playing||!s.detail?.b101||event.button!==0||C.b101.picking())return;
    hit.dataset.resume='1';C.pause();
    const release=()=>{
      document.removeEventListener('pointerup',release,true);
      document.removeEventListener('pointercancel',release,true);
      setTimeout(()=>{if(hit.isConnected&&hit.dataset.resume){delete hit.dataset.resume;if(!s.playing)actions.play()}},120);
    };
    document.addEventListener('pointerup',release,true);
    document.addEventListener('pointercancel',release,true);
  },true);
  Object.assign(actions,{followId:el=>{
    const playing=s.playing||!!el.dataset.resume;
    delete el.dataset.resume;
    start(el.dataset.person,{playing});
  },followSingle:el=>{
    const sec=$('b-view-'+el.dataset.side)?.dataset.time;
    const frame=sec==null?s.frame:Math.round(Number(sec)*s.detail.b101.meta.sample_rate);
    start(el.dataset.person,{single:true,frame});
  },pickPerson:el=>roster(el.dataset.cam)});
  C.followUI={decorate,counter,clean,session,update,full,start,openBookmark};
})();
