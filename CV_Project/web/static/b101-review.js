'use strict';
(() => {
  const C=window.Campus,B=C.b101,{$,state:s,esc,n,btn,actions,table}=C;
  const stateText={off:'本次未用步态',missing:'步态画面不足',single:'可比较的候选不足',same:'加入步态后首选不变',different:'加入步态后首选变化',scale:'步态分数难以区分'};
  const labels={same:'已判同一人',different:'已排除',uncertain:'暂不确定'};
  const schema='sample_id,camera_a,camera_b,judgment';
  const splitSchema=schema+',split_a_frame,split_b_frame';
  const namedSchema=splitSchema+',source_a,source_b';
  const parent=(b,id)=>b.tracks.get(id)?.splitFrom||'';
  const cutFrame=(b,id)=>String(b.tracks.get(id)?.cutAt??'');
  const pair=(a,b)=>[a,b].sort().join(',');
  const candidates=r=>r.candidates.trim().split(/\s+/).filter(Boolean);
  const cache=new Map();
  function book(d){
    const p=d.b101,key='campus.b101.'+d.run_id+'.'+p.packet;
    if(cache.has(key))return cache.get(key);
    const tracks=new Map((B.repairTracks?.(d)||p.tracks).map(t=>[t.id,t])),votes=new Map();
    // An operator can choose outside the model shortlist. Validate both track IDs
    // against this exact run without materialising a quadratic list of pairs.
    const valid={has(key){
      if(typeof key!=='string')return false;
      const [a,z,...extra]=key.split(',');
      return !extra.length&&tracks.get(a)?.side===0&&tracks.get(z)?.side===1;
    }};
    let local=true;
    try{
      for(const [stored,v] of JSON.parse(localStorage.getItem(key)||'[]')){
        if(typeof stored!=='string')continue;
        const k=stored.split(',').map(id=>B.markers.legacyId(d,id)).join(',');
        if(valid.has(k)&&Object.hasOwn(labels,v))votes.set(k,v);
      }
    }catch{local=false}
    const value={votes,tracks,valid,key,local,history:[],rate:p.meta.sample_rate,mode:p.meta.mode,gaitMode:p.meta.gait,
      support:p.meta.link_support||{},proposals:p.proposals,groups:()=>B.assembleJourneys(votes,tracks,p.meta.sample_rate)};
    cache.set(key,value);return value;
  }
  function save(b){
    b.queue=null;
    try{localStorage.setItem(b.key,JSON.stringify([...b.votes]));b.local=true}catch{b.local=false}
  }
  function csv(file,rows){
    const text=rows.map(r=>r.map(x=>String(x??'')).join(',')).join('\r\n');
    const url=URL.createObjectURL(new Blob(['\uFEFF',text,'\r\n'],{type:'text/csv;charset=utf-8'}));
    const a=document.createElement('a');a.href=url;a.download=file+'.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),3000);
  }
  function importVotes(d,text){
    const b=book(d),list=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/),incoming=new Map();
    const format=list.shift();
    if(![schema,splitSchema,namedSchema].includes(format)||!list.length)throw Error('请导入 B10.1 复核页生成且有记录的 CSV。');
    for(const line of list){
      const [pid,left,right,v,...rest]=line.split(',');
      const [a,other]=[left,right].map(id=>format===splitSchema?B.markers.legacyId(d,id):id),key=[a,other].join(',');
      if(pid!==d.b101.packet)throw Error('文件与本次分析的样本编号不一致。');
      if(format!==schema){
        if(format===namedSchema&&(rest.length!==4||rest.splice(2).join(',')!==[parent(b,a),parent(b,other)].join(',')))
          throw Error('轨迹拆分位置或来源不一致。请先导入对应的单镜修正表。');
        if(rest.length!==2||rest[0]!==cutFrame(b,a)||rest[1]!==cutFrame(b,other))
          throw Error('轨迹拆分位置不一致。请先在「结果导出」导入匹配的单镜修正表。');
        rest.length=0;
      }else if(parent(b,a)||parent(b,other))throw Error('新编号需要带拆分记录的复核表。');
      if([a,other].some(id=>B.markers?.manualId(id)&&!b.tracks.has(id)))throw Error('有人工轨迹尚未载入。请先导入本次分析的补框表，再导入复核表。');
      if(rest.length||!b.valid.has(key)||!Object.hasOwn(labels,v)||incoming.has(key))throw Error('文件含有无效或重复的配对，未导入。');
      if(b.votes.has(key)&&b.votes.get(key)!==v)throw Error(key.replace(',',' / ')+' 已存在不同判断。请先备份，再清除冲突项。');
      incoming.set(key,v);
    }
    B.commit(b,new Map([...b.votes,...incoming]));
    return incoming.size;
  }
  function quality(d){
    C.pause();B.stop();
    const packet=d.b101,m=packet.meta,q=B.quality(packet),rows=[
      ['视频分辨率',r=>r.width+' × '+r.height],
      ['原帧率 / 采样频率',r=>n(r.fps,1)+' / '+n(r.hz,1)],
      ['实测框数',r=>r.measured],['框高中位数',r=>r.median_px==null?'—':r.median_px+' px'],
      ['高度不足 50 px',r=>r.measured?n(100*r.under50/r.measured,1)+'%':'—'],
      ['轨迹数 / 可检索',r=>r.tracks+' / '+r.searchable],['至少 24 个实测点',r=>r.have24],
      ['步态窗合格 / 尝试',r=>r.attempted==null?'—':r.passed+' / '+r.attempted],
      ['有合格步态的轨迹',r=>r.any??'—'],
      ['可比较步态 / 本机位发起查询',r=>r.compared+' / '+r.queries],
      ['首选缺少步态 / 候选不足',r=>r.missing+' / '+r.few],
      ['分数难区分 / 已关闭步态',r=>r.scale+' / '+r.off],
      ['步态建议变更首选',r=>r.changed]];
    const spatial=d.summary.calibrated&&['overlap','transit','epipolar'].includes(m.mode);
    const steps={detection_tracking:'检测与跟踪',osnet:'行人外观提取',visual_geometry:spatial?'多帧匹配与空间校验':'多帧特征与匹配',gait:m.gait_enabled?'步态分析':'步态检查（跳过）',rank:'候选排序'};
    const details=spatial?'，并用相机标定核对空间位置':m.mode==='selfmap'?'，并检查能否对齐两路画面':'，未使用相机标定';
    const method=m.eligible?.every(Boolean)?
      '先用 OSNet 提取行人外观，再用 DINOv2 汇总多帧特征、比较两路候选'+details+'。':
      '可检索轨迹不足，本次跳过跨镜特征比较。';
    const tips=[];
    for(const r of q){
      if(!r.measured)tips.push('机位 '+r.camera+' 未提取实测框，请检查视频内容与起点。');
      else if(r.hz<10)tips.push('采样不足 10 帧/秒，已跳过步态计算。');
      else if(!r.have24)tips.push('机位 '+r.camera+' 没有达到 24 个实测点的轨迹，可延长分析时段。');
      else if(r.any===0)tips.push('机位 '+r.camera+' 缺少合格的步态窗，请检查全身是否可见、行人轮廓是否分离。');
    }
    C.modal('输入质量与步态可用性',`<div class="stack">
      <div class="row between"><h3>分阶段耗时</h3><span class="dim">全程 ${n(d.summary.total_elapsed_sec,1)} 秒，含输入处理和生成回放</span></div>
      <div class="b-facts b-stages">${Object.entries(m.seconds_by_step||{}).map(([k,v])=>`<div><small>${esc(steps[k]||k)}</small><strong>${n(v,2)} s</strong></div>`).join('')}</div>
      <p class="dim">各阶段单独计时。${esc(method)}</p>
      <div class="row between"><span class="dim">统计排除插值框。查询按方向计算，步态对照不代表人工确认。</span>${btn('质量表 CSV','b101QualityCsv','compact','down')}</div>
      ${table(['指标','机位 A','机位 B'],rows.map(([title,f])=>[title,...q.map(r=>esc(f(r)))]))}
      <ul class="b-notes">${[...new Set([...(m.notes||[]),...tips])].map(t=>`<li>${esc(t)}</li>`).join('')}</ul></div>`,true);
  }
  Object.assign(actions,{
    b101Quality:()=>quality(s.detail),
    b101QualityCsv:()=>{
      const p=s.detail.b101,q=B.quality(p),cols=Object.keys(q[0]);
      csv('quality_'+p.packet,[['sample_id','synthetic',...cols],...q.map(r=>[p.packet,0,...cols.map(k=>r[k])])]);
    },
    b101ReviewCsv:()=>{
      const d=s.detail,b=book(d),pid=d.b101.packet;
      if(!b.votes.size)return;
      const split=[...b.votes.keys()].some(k=>k.split(',').some(id=>cutFrame(b,id)));
      csv('review_'+pid.slice(0,10),[(split?namedSchema:schema).split(','),...[...b.votes].sort().map(([key,v])=>{
        const pair=key.split(',');
        return [pid,...pair,v,...(split?[...pair.map(id=>cutFrame(b,id)),...pair.map(id=>parent(b,id))]:[])];
      })]);
    },
    b101JourneyCsv:()=>{
      const d=s.detail,groups=B.decisions(book(d)).matched;
      if(!groups.length)return;
      const rows=[['sample_id','anonymous_group','camera','local_track','time_seconds','foot_x_normalized','foot_y_normalized','match_source']];
      const hasManual=groups.some(g=>g.points.some(([,,v])=>v[6]==='manual'));
      if(hasManual)rows[0].push('source');
      for(const g of groups)for(const [,id,v] of g.points)rows.push([d.b101.packet,g.label,id[0],id,v[0],v[1],v[2],g.automatic?'auto':'manual',
        ...(hasManual?[v[6]==='manual'?'manual':'model']:[])]);
      csv('journey_'+d.b101.packet.slice(0,10),rows);
    },
    b101Query(el){
      const d=s.detail;
      if(!d?.b101)return;
      B.selection={run:d.run_id,packet:d.b101.packet,id:el.dataset.query,target:el.dataset.other,explicit:true,filter:el.dataset.filter};
      C.tab('matches');
    }
  });
  function followButton(g,text){
    return btn(text||'跟随 '+g.label,'b101Group','compact','track','data-group="'+esc(g.label)+'"');
  }
  function playGroup(d,g,key,preview=false,options={}){
    if(!g){C.alert('该组已更改或存在冲突，需重新核对。');return}
    B.finishPick();B.finishRepair?.();
    const model=C.replay.index(d),measured=new Set(g.points.map(([frame,id])=>id+'/'+frame));
    // An explicitly clicked estimated box may anchor this instant only.
    // It stays marked, never enters the vote evidence or gap destinations.
    const anchor=options.origin&&options.origin+'/'+options.frame;
    const tracks=g.ids.flatMap(id=>(model.people.get(id)?.tracks||[]).map(t=>({
      ...t,rows:t.rows.filter(p=>measured.has(id+'/'+p.f)||anchor===id+'/'+p.f&&
        !g.ids.some(other=>other[0]===id[0]&&measured.has(other+'/'+p.f)))
    }))).filter(t=>t.rows.length);
    if(!tracks.length){C.alert('这组轨迹没有可回放的实测点。');return}
    const [first,second]=(g.pairs.includes(key)?key:g.pairs[0]).split(',');
    const reverse=options.origin?options.origin===second:B.selection?.run===d.run_id&&B.selection.id===second&&B.selection.target===first;
    const from=reverse?second:first,choice=B.decisions(book(d)).byId.get(from);
    const match=choice?.key===key?choice:null;
    let crossing='';
    if(g.ids.length===2&&!g.overlap){
      const [a,z]=[first,second].map(id=>g.points.filter(p=>p[1]===id).map(p=>p[0]));
      const gap=Math.max(z[0]-a.at(-1),a[0]-z.at(-1));
      if(gap>0)crossing=d.b101.meta.mode==='unspecified'?'片内时刻不同 · 时差未知':
        (a[0]<z[0]?'A → B':'B → A')+' · 观测间隔 '+n(gap/d.b101.meta.sample_rate,1)+' 秒';
    }
    const occupiedAuto=preview?g.ids.map(id=>B.decisions(book(d)).groupBy.get(id)).find(o=>o?.automatic):null;
    const person={id:preview?first+' ↔ '+second:g.label,links:[],tracks,ticks:new Map(),measured,preview,
      replacing:occupiedAuto?.label,
      anchor,crossing,kind:preview?(match?.kind==='suggest'?'suggest':match?.kind==='weak'?'weak':'risk'):g.automatic?'auto':'confirmed',
      reason:preview?(options.segment?'仅按拆分后的片段外观排序，需核对两路画面':match?.reason||'手动选择的候选，需核对两路画面'):g.automatic?match?.reason||'模型自动匹配':'人工已确认',
      short:preview?(options.segment?'片段外观候选':match?.short||'手选候选'):g.automatic?'自动匹配':'人工确认',
      reviewPair:reverse?[second,first]:[first,second]};
    if(s.tab!=='sync')C.tab('sync');
    C.beginFollow(person,options);
  }
  // Use the same decision queue as the comparison panel. Never read the raw
  // top choice after a veto, a deferral or another confirmed assignment.
  function followFrom(d,id,options){
    const b=book(d),link=B.decisions(b).byId.get(id);
    if(!link||link.kind==='conflict')return false;
    const preview=!['confirmed','auto'].includes(link.kind);
    const group=preview?B.assembleJourneys(new Map([[link.key,'same']]),b.tracks,d.b101.meta.sample_rate)[0]:B.groupFor(b,link.key);
    if(!group||group.tips.length)return false;
    B.selection={run:d.run_id,packet:d.b101.packet,id,target:link.peer};
    playGroup(d,group,link.key,preview,{...options,origin:id});
    return true;
  }
  B.followFrom=followFrom;
  const scoreCache=new WeakMap();
  const humanLocked=(q,id)=>q.occupied.has(id)&&!q.groupBy.get(id)?.automatic;
  // Only the observations inside the selected segment contribute. The model's
  // original ranking, human judgments and the published metrics stay intact.
  function rankSegments(d,query,data){
    const m=B.markers.prepare(d),b=book(d),queue=B.decisions(b);
    if(data.version!==1||data.packet!==d.b101.packet||data.method!=='OSNet'||data.scores.length!==data.a.length)
      throw Error('sample');
    const forward=query[0]==='A';
    const name=([id,f])=>m.cuts.has(id)&&f>=m.cuts.get(id)?m.aliases.get(id):id;
    const own=forward?data.a:data.b,other=forward?data.b:data.a;
    const rows=own.flatMap((r,i)=>name(r)===query?[i]:[]),groups=new Map();
    if(rows.length<2||queue.occupied.has(query))return {count:rows.length,top:[]};
    other.forEach((r,i)=>{
      const id=name(r),k=pair(query,id);
      if(!b.valid.has(k)||b.votes.has(k)||humanLocked(queue,id))return;
      if(!groups.has(id))groups.set(id,[]);
      groups.get(id).push(i);
    });
    const results=[];
    for(const [id,cols] of groups){
      if(cols.length<2)continue;
      let sum=0;
      for(const i of rows)for(const j of cols){
        const v=forward?data.scores[i][j]:data.scores[j][i];
        if(!Number.isInteger(v)||Math.abs(v)>1000)throw Error('score');
        sum+=v;
      }
      results.push({id,score:sum/(1000*rows.length*cols.length),count:cols.length});
    }
    return {count:rows.length,top:results.sort((x,y)=>y.score-x.score||x.id.localeCompare(y.id)).slice(0,3)};
  }
  async function compareEdited(d,query){
    const b=book(d),q=B.decisions(b),hz=d.b101.meta.sample_rate;
    const views=[...b.tracks.values()].filter(t=>t.id[0]!==query[0]&&!humanLocked(q,t.id)&&
      !b.votes.has(pair(t.id,query))&&t.points.some(p=>!p[5]));
    if(!views.length)return {top:[],count:0,method:'none'};
    if(views.length>256)throw Error('另一机位超过 256 条候选，请先按时间分段分析或手动核对。');
    function sample(track,max){
      const cam=d.cameras['cam_'+track.id[0]],w=cam.width,h=cam.height;
      const actual=track.points.filter(p=>!p[5]);
      const manual=actual.filter(p=>p[6]==='manual');
      const rows=manual.length?manual:actual;
      const count=Math.min(max,rows.length);
      const points=Array.from({length:count},(_,i)=>{
        const [sec,x,y,bw,bh]=rows[count===1?Math.floor(rows.length/2):Math.round(i*(rows.length-1)/(count-1))];
        return {frame:Math.round(sec*hz),box:[Math.max(0,Math.round((x-bw/2)*w)),Math.max(0,Math.round((y-bh)*h)),
          Math.min(w,Math.round((x+bw/2)*w)),Math.min(h,Math.round(y*h))]};
      });
      return {name:track.id,points};
    }
    const max=Math.min(6,Math.floor(640/views.length));
    return B.reviewRequest(d,'match',{query:sample(b.tracks.get(query),8),candidates:views.map(t=>sample(t,max))});
  }
  actions.segmentMatch=el=>{if(el.isConnected)B.segmentMatch(el.dataset.person)};
  B.segmentMatch=async query=>{
    const d=s.detail;
    if(!C.valid()||!d?.b101||s.tab!=='sync'||!B.canRematch(d,query))return;
    C.pause();
    C.modal(query+' · 重新匹配','<div id="segment-results" role="status">正在比较另一机位的片段外观…</div>');
    const host=$('segment-results'),m=B.markers.prepare(d),revision=m.revision;
    const active=()=>host.isConnected&&$('modal').open&&d===s.detail&&m.revision===revision;
    const fallback=btn('手动选择另一机位','segmentBrowse','compact','split','data-query="'+esc(query)+'"');
    try{
      let result;
      if(d.review_scores&&!m.marks.size){
        let data=scoreCache.get(d);
        if(!data){
          const res=await fetch('/api/runs/'+encodeURIComponent(d.run_id)+'/files/phase2_association/segment_scores.json');
          if(!res.ok)throw Error('此任务缺少外观样本。');
          data=await res.json();
        }
        if(!active())return;
        result={...rankSegments(d,query,data),method:'OSNet'};
        scoreCache.set(d,data);
        if(result.count<2&&d.review_media)result=null;
      }
      if(!result)result=await compareEdited(d,query);
      if(!active())return;
      const {count,top,method}=result;
      const manual=book(d).tracks.get(query).points.some(p=>p[6]==='manual');
      const msg=!top.length?'没有可用候选。已跳过有判断的配对、人工锁定的人物和画面不足的轨迹。':
        '使用 '+count+' 帧'+(manual?'手补':'实测')+'画面。'+(count===1?'仅一帧，证据较少。':'')+'请核对双镜画面，确认后才记录配对。';
      const detail=method==='color'?'未接入 OSNet，仅按衣着颜色粗排，结果容易受光照影响。':
        method==='OSNet'?'仅用 OSNet 外观相似度排序，分数不代表同一人的概率。未重算步态或几何关系。':'可改用手动选择。';
      const q=B.decisions(book(d));
      host.innerHTML='<p>'+msg+'</p>'+top.map(({id,score,count},i)=>
        `<div class="row"><strong>${i+1}. ${esc(id)}</strong><small>相似度 ${n(score,3)} · ${count} 帧${q.groupBy.get(id)?.automatic?'<br>已自动配给 '+esc(q.byId.get(id).peer)+'，确认后改配':''}</small>${btn('双镜核对','segmentPreview',i?'':'primary','', 'data-query="'+esc(query)+'" data-other="'+esc(id)+'"')}</div>`).join('')+
        '<p class="dim">'+detail+'</p>'+fallback;
    }catch(err){
      if(active())host.innerHTML='<p>'+esc(err.message.includes('。')?err.message:'片段外观暂时不可用。仍可手动核对。')+'</p>'+fallback;
    }
  };
  actions.segmentBrowse=el=>{$('modal').close();actions.b101Query(el)};
  actions.segmentPreview=el=>{
    const d=s.detail,{query,other}=el.dataset;
    if(!C.valid()||!d?.b101||!el.closest('#segment-results')||!el.isConnected)return;
    const b=book(d),k=pair(query,other),q=B.decisions(b);
    if(!b.valid.has(k)||b.votes.has(k)||q.occupied.has(query)||humanLocked(q,other))return;
    const g=B.assembleJourneys(new Map([[k,'same']]),b.tracks,d.b101.meta.sample_rate)[0];
    $('modal').close();
    if(!g||g.tips.length)return C.alert('片段实测画面不足，请手动核对。');
    B.selection={run:d.run_id,packet:d.b101.packet,id:query,target:other};
    playGroup(d,g,k,true,{frame:s.frame,origin:query,playing:false,segment:true});
  };
  actions.b101Group=el=>{
    if(!C.valid()||!s.detail?.b101)return;
    const d=s.detail,g=B.decisions(book(d)).matched.find(o=>o.label===el.dataset.group);
    playGroup(d,g,el.dataset.pair);
  };
  actions.b101FollowPeer=el=>{
    if(!C.valid()||!s.detail?.b101)return;
    const d=s.detail,key=pair(el.dataset.query,el.dataset.other);
    playGroup(d,B.groupFor(book(d),key),key);
  };
  actions.b101PreviewJudge=el=>{
    if(!C.valid()||!s.detail?.b101||!el.isConnected||!el.closest('#follow-session'))return;
    const d=s.detail,{query,other,verdict}=el.dataset,k=pair(query,other);
    B.judge(d,query,other,verdict,msg=>{
      if(!C.valid()||s.detail!==d)return;
      const b=book(d),g=B.groupFor(b,k);
      if(g){
        B.player(d);playGroup(d,g,k,false,{frame:s.frame,playing:false,origin:query});
        if(!b.local)C.alert(msg);
      }else{
        actions.b101Query(el);
        if($('b-message')){$('b-message').textContent=msg;$('b-message').hidden=false}
      }
    });
  };
  actions.b101Preview=el=>{
    if(!C.valid()||!s.detail?.b101)return;
    const d=s.detail,b=book(d),k=pair(el.dataset.query,el.dataset.other);
    if(!b.valid.has(k)||b.votes.has(k))return;
    B.selection={run:d.run_id,packet:d.b101.packet,id:el.dataset.query,target:el.dataset.other};
    const existing=B.groupFor(b,k);
    if(existing)return playGroup(d,existing,k);
    // This provisional view never enters the vote book, export or confirmed groups.
    const g=B.assembleJourneys(new Map([[k,'same']]),b.tracks,d.b101.meta.sample_rate)[0];
    if(!g||g.tips.length)return C.alert('这两条轨迹缺少可用于预览的画面。');
    playGroup(d,g,k,true);
  };
  Object.assign(B,{book,labels,stateText,pair,candidates,save,importVotes,followButton});
})();
