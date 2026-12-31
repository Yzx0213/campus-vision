'use strict';
// Compare two recorded observations. Only already-rendered camera videos are read.
(() => {
  const C=window.Campus,{$,esc,time,n,icon,btn,state:s,actions,camLabel,replay:R}=C;
  let current=null,timer=null;
  const showing=()=>current&&$('modal').open&&$('pair-story')&&current.run===s.detail;
  const phaseNames=['单镜跟踪','镜内拼接','跨镜关联'];
  const option=(name,action,value,active)=>btn(name,action,'','','data-value="'+value+'" aria-pressed="'+active+'"');
  function labelRun(){
    const el=$('story-run');
    if(el)el.innerHTML=timer!==null?icon('pause',15)+'暂停演示':icon('play',15)+'演示全过程';
  }
  function stop(){
    clearTimeout(timer);timer=null;labelRun();
  }
  function reset(){
    stop();current=null;
  }
  function fitView(o,cam,zoom){
    // Transform only the rendered video. Use the same viewport for the focus rectangle.
    const cx=(o.x+o.w/2)/cam.width,cy=(o.y+o.h/2)/cam.height;
    const z=zoom?Math.max(1,Math.min(5,.62*cam.height/o.h,.46*cam.width/o.w)):1;
    const offset=v=>Math.min(z-1,Math.max(0,v*z-.5));
    const dx=offset(cx),dy=offset(cy);
    const x=100*(o.x/cam.width*z-dx),y=100*(o.y/cam.height*z-dy);
    const w=100*o.w/cam.width*z,h=100*o.h/cam.height*z;
    const crop=`width:${z*100}%;height:${z*100}%;left:${-100*dx}%;top:${-100*dy}%`;
    const rect=`left:${x}%;top:${y}%;width:${w}%;height:${h}%`;
    return {crop,rect,cx:x+w/2,foot:y+h,top:y};
  }
  function framePane(o,side){
    const {run:d,phase,view,zoom,data,custom}=current;
    const ts=current.visible[side],cam=d.cameras[o.t.cam];
    const mode=phase<2&&cam.media.local?'local':cam.media.global?'global':'local';
    const url=C.frameURL(d,o.t.cam,o.f,mode);
    const label=phase===2?o.t.id:o.t.local;
    const stamp=custom[side]?'片段中点':view==='mid'?'轨迹中段':!current.gap&&data.l.overlap?'重叠时段':side?'首次出现':'最后出现';
    const geo=fitView(o,cam,zoom);
    const marker=`<i class="track-point" style="--dot:var(--target);left:${geo.cx}%;top:${geo.foot}%"></i>`;

    const ids=ts.map((track,k)=>{
      const label=track.local;
      const title=label+'　'+time(track.first.sec)+' – '+time(track.last.sec);
      return btn(label,'storySegment','story-code','',`data-side="${side}" data-segment="${k}" aria-pressed="${track===o.t}" aria-label="查看 ${esc(title)} 的中点" title="${esc(title)}"`);
    }).join(phase===0?' <i>／</i> ':' <i>+</i> ');
    return `<article class="story-camera side-${side}" data-frame="${o.f}" data-cam="${esc(o.t.cam)}" data-mode="${mode}">
      <div class="story-bar"><b>${esc(camLabel(o.t.cam))}</b><span>${stamp} <time class="mono">${time(o.sec)}</time></span></div>
      <div class="story-viewport" style="aspect-ratio:${+cam.width}/${+cam.height}">
        <img src="${esc(url)}" style="${geo.crop}" alt="${esc(camLabel(o.t.cam)+' · '+o.t.local)} 第 ${o.f} 帧">
        <i class="story-target" style="${geo.rect}"></i>${marker}
        <b class="story-id mono${geo.top<10?' low':''}" style="--cx:${geo.cx}%;--cy:${geo.top<10?geo.foot:geo.top}%">${esc(label)}</b>
      </div>
      <div class="story-codes"><span>单镜 ID</span><div>${ids}</div>
      ${btn('定位此帧','jump','compact','',`data-cam="${esc(o.t.cam)}" data-f="${o.f}" title="定位到第 ${o.f} 帧"`)}</div>
    </article>`;
  }
  function storyText(data,phase){
    const {l,gaps,sides}=data;
    if(phase===0)return [sides.flat().length+' 段单镜轨迹','编号只在当前机位内有效。选中 T 编号可查看该段中点。'];
    if(phase===1){
      if(!gaps.length)return ['各机位各有一段轨迹','这组没有需要拼接的同镜片段，保留各自的局部编号。'];
      const g=current.gap;
      const detail=camLabel(g.from.cam)+'　'+g.from.local+' → '+g.to.local+'　'+(g.seconds>=0?'间隔 '+n(g.seconds,2)+' 秒':'时间重叠');
      return ['同一机位的片段已拼接',detail];
    }
    return ['模型推测为同一人',l.overlap?'两机位视野重叠，可在相近时刻观察同一目标。':'间隔从前一机位最后一次观测算到后一机位首次观测。'];
  }
  function draw(){
    if(!showing())return;
    const {data,phase,run:d,view,zoom,custom}=current;
    const {l,gaps}=data;
    const gap=current.gap=phase===1?gaps[current.gapIndex]:null;
    const sides=current.visible=gap?[[gap.from],[gap.to]]:data.sides;
    const edge=gap?[gap.from.last,gap.to.first]:data.atEdge;
    const middle=gap?sides.map(([t])=>t.rows[Math.floor(t.rows.length/2)]):data.middle;
    const points=(view==='mid'?middle:edge).map((p,i)=>custom[i]||p);
    const gapSelect=gap&&gaps.length>1?
      '<select id="story-gaps" aria-label="镜内拼接片段">'+gaps.map((g,i)=>
        '<option value="'+i+'"'+(i===current.gapIndex?' selected':'')+'>'+esc(camLabel(g.from.cam)+' · '+g.from.local+' + '+g.to.local)+'</option>').join('')+'</select>':'';
    const skew=Math.abs(points[0].sec-points[1].sec);
    const exact=view==='edge'&&!custom.some(Boolean);
    const legend=exact&&!gap&&l.overlap?(skew<=.18?'近同步观测':'无近同步帧')+' · 相差 '+n(skew,3)+' 秒':
      exact?'先后出现 · 相隔 '+n(skew,1)+' 秒':(gap?'同一机位':'两个机位')+' · 不同时刻取样';
    const junction=phase===2?l.anon_id:phase===1?(gaps.length?'镜内拼接':'各自保留'):'分别编号';
    const [headline,detail]=storyText(data,phase);
    const threshold=d.summary.similarity_threshold;
    const offer=(!gap&&l.overlap?'重叠时刻':'离开与到达');
    const label=phaseNames.map((name,i)=>option((i+1)+' '+(i===1&&!gaps.length?'镜内核对':name),'storyPhase',i,phase===i)).join('');
    const slot=$('story-body');
    const focused=slot.contains(document.activeElement)?document.activeElement.dataset:null;
    $('pair-story').dataset.phase=phase;
    $('modal-title').textContent=phase===2?'双镜对比 · '+l.anon_id:phase===1?'同一机位 · 轨迹核对':'单镜跟踪 · 独立编号';
    slot.innerHTML=`<div class="story-top">
      <span class="story-timing">${icon('cam',15)}${esc(legend)}</span>
      <div class="story-tools">${gapSelect}
        <div class="seg" role="group" aria-label="配对时刻">${option(offer,'storyTime','edge',exact)}${option('各自中段','storyTime','mid',view==='mid'&&!custom.some(Boolean))}</div>
        ${btn(zoom?'看全景':'放大目标','storyZoom','compact','full','aria-pressed="'+zoom+'"')}
      </div>
    </div>
    <div class="story-grid">${points.map(framePane).join('')}</div>
    <div class="story-join" aria-hidden="true">
      <span>${esc(sides[0].map(t=>t.local).join('+'))}</span>
      <i class="story-arm${phase===1&&!gap?' unused':''}"></i><b>${esc(junction)}</b>
      <i class="story-arm reverse${phase===1&&!gap?' unused':''}"></i>
      <span>${esc(sides[1].map(t=>t.local).join('+'))}</span>
    </div>
    <div class="story-result" aria-live="polite">
      <div><strong>${esc(headline)}</strong><span>${esc(detail)}</span></div>
      <div class="story-evidence">
        ${phase===2?`<span>外观余弦相似度 <b>${n(l.cosine_sim,4)}</b></span>
        ${threshold!=null?`<span>关联阈值 <b>${n(threshold,2)}</b></span>`:''}
        <span>${l.overlap?'机位关系 <b>视野重叠</b>':'轨迹间隔 <b>'+n(l.dt_sec,3)+' 秒</b>'}</span>`:
        sides.map(([track,...rest],side)=>`<span>${esc(camLabel(track.cam))} <b>${time(track.first.sec)} – ${time((rest.at(-1)||track).last.sec)}</b></span>`).join('')}
      </div>
    </div>`;
    $('story-steps').innerHTML=label;
    if($('story-gaps'))$('story-gaps').onchange=e=>{
      stop();current.gapIndex=Number(e.target.value);current.custom=[];draw();
      $('story-gaps')?.focus({preventScroll:true});
    };
    if(focused){
      const next=Array.from(slot.querySelectorAll('[data-action]')).find(b=>['action','side','segment','value'].every(k=>b.dataset[k]===focused[k]));
      next?.focus({preventScroll:true});
    }
    labelRun();
  }
  function advance(){
    if(!showing()){reset();return}
    const imgs=[...$('story-body').querySelectorAll('img')];
    if(document.hidden||imgs.some(img=>img.complete&&!img.naturalWidth)){stop();return}
    if(imgs.some(img=>!img.complete)){timer=setTimeout(advance,200);return}
    current.phase++;current.custom=[];
    timer=current.phase===2?null:setTimeout(advance,2600);
    draw();
  }
  function autoplay(){
    if(!showing())return;
    if(timer!==null){stop();return}
    current.phase=0;current.custom=[];current.view=current.data.l.overlap?'edge':'mid';current.gapIndex=0;
    timer=setTimeout(advance,2400);draw();
  }
  function open(i,auto){
    const d=s.detail,l=d?.links[i],data=l&&R.pair(d,l);
    if(!data)return false;
    C.pause();reset();
    current={data,run:d,view:l.overlap?'edge':'mid',phase:2,gapIndex:0,custom:[],zoom:true};
    C.modal('双镜对比 · '+l.anon_id,
      `<section id="pair-story"><div id="story-body"></div>
      <div class="story-bottom">
        <div id="story-steps" class="seg" role="group" aria-label="关联步骤"></div>
        <div class="story-buttons">
        ${btn('演示全过程','storyPlay','soft','play','id="story-run"')}
        ${btn('跟随回放','followId','primary','track','data-person="'+esc(l.anon_id)+'"')}</div>
      </div>
      <div class="story-note">${icon('tip',14)}<span>相似度不代表身份正确概率。${d.privacy_status.blur_head?'画面沿用已遮挡头部的回放。':''}点击 T 编号查看片段中点。</span></div></section>`,true);
    auto?autoplay():draw();
    return true;
  }
  Object.assign(actions,{
    storyPhase:el=>{
      if(!showing())return;
      stop();const phase=+el.dataset.value;current.phase=phase;current.custom=[];draw();
      $('story-steps').children[phase].focus({preventScroll:true});
    },
    storyTime:el=>{
      if(!showing())return;
      stop();current.view=el.dataset.value;current.custom=[];draw();
    },
    storyZoom:()=>{if(showing()){stop();current.zoom=!current.zoom;draw()}},
    storySegment:el=>{
      if(!showing())return;
      stop();const side=+el.dataset.side,rows=current.visible[side][+el.dataset.segment].rows;
      current.custom[side]=rows[Math.floor(rows.length/2)];draw();
    },
    storyPlay:autoplay
  });
  $('modal').addEventListener('close',()=>{if(!$('modal').open)reset()});
  C.story={open,stop};
})();
