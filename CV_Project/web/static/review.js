'use strict';
(() => {
  const C=window.Campus, {$,state:s,esc,api,icon,n,pct,tag,btn,note,empty,table,actions}=C;
  const label={tp:'正确关联',fp:'误配',fn:'漏配',tn:'正确排除'};
  const explain={assigned:'算法选中',below_sim_threshold:'外观相似度低于阈值',lost_competition:'一对一分配竞争落选',
    dummy_rejected_above_boundary:'代价超过拒配边界',hard_rejected_geometry:'几何条件未通过',topology_infeasible:'不满足时空拓扑'};
  const geo={ok_dual_mode:'双几何线索有效',fallback_insufficient_support:'支撑样本不足，回退基线',
    fallback_no_sync:'无同步观测，回退基线',geometry_hard_reject_dual:'双几何约束拒配'};
  const method=m=>m.replace('a','A').replace('_interp',' · 插值').replace('_dyn',' · 动态');
  const kind=c=>c.methods[s.method].selected?(c.same?'tp':'fp'):(c.same?'fn':'tn');
  const type=k=>({fp:'bad',fn:'amber',tp:'good',tn:'muted'})[k];
  const diff=x=>Math.abs(x)<1e-9?'持平':(x>0?'+':'')+n(x*100)+' 个百分点';
  const human=c=>c.same?'同一人':'不同人';
  const isFinal=()=>s.version==='final';
  let active=0,shown=[],revision=0;
  function csv(name,rows){
    const cell=v=>'"'+String(v??'').replaceAll('"','""')+'"';
    const text='\ufeff'+rows.map(row=>row.map(cell).join(',')).join('\r\n')+'\r\n';
    const a=document.createElement('a'),obj=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));
    a.href=obj;a.download=name+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(obj),3000);
  }
  function toolbar(){
    $('review-tools').innerHTML=`<div class="seg" aria-label="人工判断版本">
      ${btn('独立首轮','version','','',`data-version="first" aria-pressed="${!isFinal()}"`)}
      ${btn('最终复核','version','','',`data-version="final" aria-pressed="${isFinal()}"`)}
      </div>${btn('下载对比表','scoresCsv','primary','down',s.review?'':'disabled')}`;
  }
  function caseButton(num){
    return btn('第 '+num+' 题','case','plain','','data-num="'+num+'"');
  }
  function selection(d){
    const ref=d.scores[0],cur=d.scores.find(x=>x.method===s.method),id=method(s.method);
    const rows=d.scores.map(r=>[
      btn(method(r.method),'method','method-btn','',`data-method="${r.method}" aria-pressed="${s.method===r.method}"`),
      esc(r.name),r.pred,r.tp,r.fp,r.fn,r.tn,pct(r.p),pct(r.r),
      `<div class="fscore"><b>${pct(r.f)}</b><span class="bar"><i style="width:${r.f*100}%"></i></span></div>`]);
    const dropped=d.cases.filter(c=>c.methods.a0.selected&&!c.methods[s.method].selected);
    const added=d.cases.filter(c=>!c.methods.a0.selected&&c.methods[s.method].selected);
    const diffPairs=d.cases.filter(c=>c.methods.a2.selected!==c.methods.a3.selected);
    const sameScores=['tp','fp','fn','tn'].every(k=>d.scores.find(v=>v.method==='a2')[k]===d.scores.find(v=>v.method==='a3')[k]);
    const misses=d.cases.filter(c=>kind(c)==='fn'),causes={};
    misses.forEach(c=>{const out=c.methods[s.method].outcome;causes[out]=(causes[out]||0)+1});
    const noteText=s.method==='a0'?'A0 仅使用外观与时序信息，作为其他五种方法的对照。':
      `与 A0 相比，${id} 的精确率${diff(cur.p-ref.p)}，池内召回率${diff(cur.r-ref.r)}，F1 ${diff(cur.f-ref.f)}。撤下 ${dropped.length} 对，其中 ${dropped.filter(x=>!x.same).length} 对误配。新增 ${added.length} 对，其中 ${added.filter(x=>!x.same).length} 对误配。`;
    return `<div class="stack" id="tab-review">
      <section class="card score-card">
        <div class="section-head"><div class="row"><h2>${id} · ${esc(cur.name)}</h2>${tag(isFinal()?'人工复核稿':'人工首轮','good')}</div>
          <span class="dim">${d.cases.length} 对候选 · 同一人 ${d.same} 对 · 不同人 ${d.different} 对</span></div>
        <div id="scores">${[['精确率',cur.p,cur.tp+' / '+cur.pred+' 对选中'],['池内召回率',cur.r,cur.tp+' / '+d.same+' 对同人'],
          ['池内 F1',cur.f,'较 A0 '+diff(cur.f-ref.f)]].map(([k,v,t])=>`<div class="score-block">
            <svg aria-hidden="true" viewBox="0 0 46 46"><circle cx="23" cy="23" r="19"/>
              <circle class="value" cx="23" cy="23" r="19" pathLength="100" stroke-dasharray="${n(v*100)} 100" transform="rotate(-90 23 23)"/></svg>
            <div><span>${k}</span><strong>${pct(v)}</strong><small>${esc(t)}</small></div></div>`).join('')}
          <div class="matrix-mini" role="group" aria-label="按分类查看候选对">${['tp','fp','fn','tn'].map(k=>`<button class="${type(k)}" data-action="focusKind" data-kind="${k}">${label[k]} <b>${cur[k]}</b></button>`).join('')}</div>
        </div>
        <p class="dim">${isFinal()?'评审查看 AI 辅助对照后确认 6 题，仅第 35 题改为同一人。复核稿和独立首轮分别计分。':'本表使用独立首轮判断，未合并 AI 初判或后续修订。'} A3 的 52 对人工复核分数仅适用于冻结的 Stage 1 实验候选池，不随回放任务或新建任务变化，也不外推为完整视频准确率。</p>
      </section>
      <section class="card methods">
        <div class="section-head"><div class="row"><h2>六方案对比</h2><small class="dim">点选行切换方案</small></div>
          <div class="row"><select id="method-select" aria-label="评测方案">${d.scores.map(r=>`<option value="${r.method}"${r.method===s.method?' selected':''}>${method(r.method)}</option>`).join('')}</select>
          ${btn('查看错例','focusKind','soft','eye','data-kind="error"')}</div>
        </div>
        ${table(['方案','方法','选中','TP','FP','FN','TN','精确率','池内召回率','池内 F1'],rows,'scores-table')}
        <div class="takeaway"><b>与基线比较</b><span>${noteText}</span></div>
        ${diffPairs.length?' <p class="dim">A2 与 A3 '+(sameScores?'汇总分数相同，':'')+'选中的候选有差异，可对照 '+diffPairs.map(c=>caseButton(c.num)).join('、')+'。</p>':''}
      </section>
      <section id="case-review" class="card">
        <div class="section-head"><div class="row"><h2>逐例核验</h2><span class="tag" id="case-count"></span></div>
          <div class="row"><input type="search" id="case-search" placeholder="输入题号或案例编号" aria-label="搜索题号或案例编号">
          ${btn('下载逐例表（'+d.cases.length+' 对）','casesCsv','compact','down','title="导出本方案全部候选，忽略筛选与搜索"')}</div></div>
        <div class="row filters" id="case-filter"></div>
        <p class="dim">${id} 共 ${cur.fp} 对误配，${cur.fn} 对漏配。${misses.length?'漏配原因包括'+Object.entries(causes).map(([k,v])=>(explain[k]||'其他原因')+' '+v+' 对').join('，')+'。':''} 搜索限于所选分类。点题号可查看组内题图。</p>
        <div id="cases"></div>
      </section>
      <details class="card"><summary>评分口径与一对一约束</summary><div class="prose">
        <p>SCOUT sequence_2 广场机位 23 和 24，测试帧 8400–9599。原盲审 48 对，补充 4 对。六个方案累计选中过 ${d.selected_union} 个不同候选，52 个候选均完成判断。各方案先冻结，再核验。</p>
        <p>TP 是正确关联，FP 是误配，FN 是漏配，TN 是正确排除。精确率 = TP / (TP + FP)，池内召回率 = TP / (TP + FN)，F1 = 2TP / (2TP + FP + FN)。</p>
        <p>多个人工同人对可能共享一端轨迹。只考虑这些同人对，在同一轨迹最多被选一次的约束下，至多可同时选中 ${d.max_pairs} 对。限定在 A3 候选审计记录内至多 ${d.max_after_gate} 对。这个结构上限用于解释漏配，不替换分母。</p>
        <p>评分使用 ${esc(d.sheet)}，与交接评分器复算一致。外观阈值 ${n(d.threshold)}。人工复核评测独立于当前选中的任务。B5 的关联条数不参与本表计分。</p>
        <p class="mono wrap">SHA-256 · ${esc(d.sha256)}</p></div></details>
    </div>`;
  }
  function cases(){
    const d=s.review, query=s.search.trim().toLowerCase();
    const filters={error:'错例',fp:'误配',fn:'漏配',tp:'正确关联',tn:'正确排除',reviewed:'复核六题',change:'相对 A0 变化',all:'全部'};
    const match=(c,k)=>k==='all'||kind(c)===k||k==='reviewed'&&c.reviewed||
      k==='change'&&c.methods[s.method].selected!==c.methods.a0.selected||k==='error'&&['fp','fn'].includes(kind(c));
    $('case-filter').innerHTML=Object.entries(filters).map(([k,v])=>btn(v+' '+d.cases.filter(c=>match(c,k)).length,'filter','compact','',
      `data-kind="${k}" aria-pressed="${s.filter===k}"`)).join('');
    shown=d.cases.filter(c=>match(c,s.filter)&&(!query||(/^\d+$/.test(query)?c.num===Number(query):c.id.toLowerCase().includes(query))));
    const outside=!shown.length&&/^\d+$/.test(query)&&d.cases.find(c=>c.num===Number(query));
    $('case-count').textContent=shown.length+' / '+d.cases.length;
    $('cases').innerHTML=shown.length?table(['原题序','案例编号','人工判断',method(s.method)+' 判断','分类','外观相似度','分配结果'],shown.map(c=>{
      const k=kind(c),a=c.methods[s.method];
      return [caseButton(c.num),esc(c.id),human(c),a.selected?'选中':'未选',tag(label[k],type(k)),n(a.sim,4),esc(explain[a.outcome]||a.outcome)];
    })) :(outside?empty('第 '+outside.num+' 题属于“'+label[kind(outside)]+'”','这道题不在当前分类中，可直接打开。',caseButton(outside.num)):
      empty('没有符合条件的候选','可切换为全部或清空搜索条件。',btn('查看全部','filter','compact','','data-kind="all"')));
  }
  function openCase(num){
    const d=s.review,c=d.cases.find(x=>x.num===num);
    if(!c)return;
    active=num;
    const a=c.methods[s.method], k=kind(c),idx=shown.indexOf(c);
    C.modal(`第 ${num} 题 · ${c.id}`,`<div class="case-detail">
      <div class="case-visual">${c.panel?`<img class="big-image" tabindex="0" role="button" data-action="zoomCase" title="点击放大或还原" aria-pressed="false" alt="原题双视角对照，点击缩放" src="${esc(c.panel)}">`:empty('原题图片缺失','请检查 00 主包。')}</div>
      <div class="case-side stack"><div class="row">${tag(method(s.method))}${tag(label[k],type(k))}${c.reviewed?tag('六题复核范围','amber'):''}</div>
      <dl>${[['人工判断',human(c)],['算法判断',a.selected?'选中':'未选'],['外观相似度',n(a.sim,4)],['最终代价',n(a.cost,4)],
        ['分配结果',explain[a.outcome]||a.outcome],['几何记录',geo[a.geo]||a.geo||'—']].map(([title,value])=>`<div><dt>${title}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>
      ${a.compete.length?'<div>共用一端轨迹的已选候选 '+a.compete.map(caseButton).join('、')+'</div>':''}
      ${c.shared.length?'<div>同样被判为同人且共享轨迹 '+c.shared.map(caseButton).join('、')+'</div>':''}
      ${isFinal()&&num===35?note('本题在独立首轮判为不同人，人工复核后改为同一人。'):''}
      <div><h3>各方案是否选中</h3><div class="flags">${d.scores.map(x=>tag(method(x.method)+(c.methods[x.method].selected?' · 是':' · 否'),c.methods[x.method].selected?'good':'muted')).join('')}</div></div>
      <div class="row between">${btn('上一例','prevCase','compact','left',idx<=0?'disabled':'')}
        ${idx>=0?(idx+1)+' / '+shown.length:'关联题目'}
        ${btn('下一例','nextCase','compact','right',idx<0||idx>=shown.length-1?'disabled':'')}</div>
      <small class="dim">仅限课程组内核对。汇报使用去标识化的指标和题号。</small></div></div>`,true);
  }
  function shiftCase(step){
    const i=shown.findIndex(c=>c.num===active);
    if(i>=0&&shown[i+step])openCase(shown[i+step].num);
  }
  C.modalKey=e=>{
    if(!document.querySelector('.case-detail'))return;
    if(['Enter',' '].includes(e.key)&&e.target.matches('[data-action="zoomCase"]')){e.preventDefault();actions.zoomCase(e.target);return}
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();shiftCase(e.key==='ArrowRight'?1:-1)}
  };
  function show(){
    const d=s.review;
    $('content').innerHTML=selection(d);toolbar();
    C.b101?.legacyHint('review');
    document.querySelectorAll('.scores-table tbody tr').forEach((row,i)=>{
      row.dataset.action='method';row.dataset.method=d.scores[i].method;
      if(row.dataset.method===s.method)row.classList.add('chosen');
    });
    $('method-select').onchange=e=>choose(e.target.value);
    $('case-search').value=s.search;$('case-search').oninput=e=>{s.search=e.target.value;cases()};
    cases();
  }
  function choose(id){
    if(id===s.method)return;
    s.method=id;s.filter='error';s.search='';show();
  }
  async function renderReview(){
    const token=++revision,page=s.page;
    s.review=null;toolbar();
    $('content').innerHTML='<div class="loading-view"><i></i>核验人工记录和六个方案…</div>';
    try{
      const d=await api('/api/course/review?version='+s.version);
      if(token!==revision||page!==s.page||d.version!==s.version)return;
      s.review=d;show();
    }catch(e){
      if(token!==revision||page!==s.page)return;
      $('content').innerHTML=empty('无法完成评测核验',e.message,btn('重试','retryReview','primary','refresh'));
    }
  }
  const metricName={plaza:'广场双路',corridor:'走廊双路','3cam':'广场三路'};
  function evidenceRows(d){
    return d.map(r=>[metricName[r.scenario],r.scenario==='corridor'?'12、15':r.scenario==='plaza'?'23、24':'19、23、24',
      r.scenario==='corridor'?'7200–8399':'8400–9599',pct(r.map50),pct(r.idf1),pct(r.mota),n(r.fps)]);
  }
  const headings=['场景','机位','测试帧','检测 mAP@0.5','跟踪 IDF1','跟踪 MOTA','处理 FPS'];
  // Bars are an additional visual cue. Export always uses the original numeric table.
  function displayRows(d){
    return evidenceRows(d).map((row,i)=>row.map((cell,j)=>{
      if(j<3||j>5)return cell;
      const v=d[i][['map50','idf1','mota'][j-3]];
      if(!Number.isFinite(v)||v<0||v>1)return cell;
      return `<div class="bench-stat"><span>${cell}</span><span class="bar"><i style="width:${n(v*100)}%"></i></span></div>`;
    }));
  }
  let b6Rows=[];
  const b6Names={B5:'B5 基线',model:'更换模型与分辨率',calibration:'加入框校准',B6:'B6 完整方案'};
  const b6pct=x=>(Math.round(x*10000+1e-8)/100).toFixed(2)+'%';
  const b6Titles=['场景','实验阶段','AP50','AP50–95','IDF1','MOTA','漏跟框数','误报框','ID 切换'];
  const b6Values=r=>[metricName[r.scene]||'四机位',b6Names[r.stage],b6pct(r.AP50),b6pct(r.AP50_95),b6pct(r.IDF1),b6pct(r.MOTA),r.FN,r.FP,r.IDSW];
  const reidTitles=['共享身份','查询数','Rank-1','Rank-5','检索 mAP'];
  const reidValues=r=>r.reid?[r.reid.shared,r.reid.queries,b6pct(r.reid.rank1),b6pct(r.reid.rank5),b6pct(r.reid.reid_map)]:['','','','',''];
  function comparison(data){
    if(!data?.available)return note(data?.reason||'B6 记录未载入，仍可查看历史指标。','warn');
    b6Rows=data.rows.map(r=>{
      // Preserve published two-camera rounding. The overall mean uses all four per-camera records.
      const saved=r.stage==='B5'&&r.scene!=='all'&&benchmarks.find(b=>b.scenario===r.scene);
      return saved?{...r,AP50:saved.map50,IDF1:saved.idf1,MOTA:saved.mota}:r;
    });
    const a=b6Rows.find(r=>r.scene==='all'&&r.stage==='B5'),b=b6Rows.find(r=>r.scene==='all'&&r.stage==='B6');
    const line=([key,title])=>{
      const gain=(b[key]-a[key])*100;
      return `<div class="b6-cell"><div class="b6-title"><strong>${title}</strong><span>+${(Math.round(gain*100+1e-8)/100).toFixed(2)} 个百分点</span></div>${[a,b].map(r=>`<div class="b6-line"><b>${r.stage}</b><div><i style="width:${Math.max(0,Math.min(100,r[key]*100))}%"></i></div><strong>${b6pct(r[key])}</strong></div>`).join('')}</div>`;
    };
    const sceneRows=b6Rows.filter(r=>r.scene!=='all'&&['B5','B6'].includes(r.stage));
    return `<section class="card b6-block" id="b6-compare">
      <div class="section-head"><h2>历史对照 · B5 至 B6</h2>${tag('4 个机位 · 4,800 帧','good')}</div>
      <div class="b6-grid">${[['AP50','检测 mAP@0.5'],['IDF1','跟踪 IDF1'],['MOTA','跟踪 MOTA']].map(line).join('')}</div>
      <p>四机位合计少漏跟 <b>${(a.FN-b.FN).toLocaleString('zh-CN')}</b> 框，误报少 <b>${(a.FP-b.FP).toLocaleString('zh-CN')}</b> 框。身份切换从 ${a.IDSW} 次增加到 ${b.IDSW} 次。</p>
      ${table(b6Titles,sceneRows.map(b6Values),'b6-table')}
      <details><summary>逐步对照与评测方法</summary>
        ${table(b6Titles,b6Rows.filter(r=>r.scene==='all').map(b6Values),'b6-table')}
        <p class="dim">依次从 YOLOv8s 640 更换到 YOLOv8m 960、加入按机位拟合的框校准，最后把 ByteTrack 高分阈值从 0.50 调至 0.35，建轨阈值从 0.60 调至 0.45。校准带来主要提升。最后一步减少漏跟，也增加了误报和身份切换。</p>
        <p class="dim">验证窗前 600 帧拟合，后 600 帧选跟踪参数。冻结后在不重叠的测试窗评估。检测采用高度至少 50 像素并处理忽略区的口径，跟踪使用全部有效框，IoU 均为 0.5。B5 双路数据沿用原表精度。总均值及变化按四个机位直接计算，错误次数求和。实验记录保存在 experiments/b6。</p>
      </details>
      <section id="b6-retrieval">
        <div class="section-head"><h2>跨镜检索表现</h2>${tag('两场景表现分化','warn')}</div>
        ${table(['场景','版本',...reidTitles],sceneRows.map(r=>[metricName[r.scene],r.stage,...reidValues(r)]),'b6-table')}
        <p>广场 Rank-1 升至 80.29%。走廊 B6 仅有 2 个可评身份、6 次查询，首位均未命中。两版本在走廊的可评身份没有重合，无法据此判断同一批行人的识别能力变化。</p>
        <p class="dim">用未拼接的轨迹做双向检索，两个方向等权，查询数求和。广场 B6 有 1 条轨迹未达到有效裁剪尺寸，已按统一规则跳过。</p>
      </section>
      <p class="dim">B6 使用新检测框和新轨迹。广场 A0 和 A3 对比固定使用旧轨迹，52 对候选的人工分数仅适用于该组实验。</p>
    </section>`;
  }

  let b7Rows=[],b7Retrieval=[];
  const b7Title=['时间窗','场景','版本','AP50','AP50–95','检测召回','IDF1','MOTA','漏跟框','误报框','ID 切换'];
  const b7Values=r=>[r.split==='test'?'原测试窗':'后续时段',metricName[r.scene]||'四机位',r.version,
    ...['AP50','AP50_95','recall','IDF1','MOTA'].map(k=>b6pct(r[k])),r.FN,r.FP,r.IDSW];
  const b7ReidValues=r=>[metricName[r.scene],r.version,r.shared,r.queries,...[r.rank1,r.rank5,r.reid_map].map(x=>r.queries?b6pct(x):'无有效查询')];
  const b7Change=(before,after)=>{const d=Math.round(Math.abs(after-before)*10000+1e-7)/100;
    return (after>before?'+':after<before?'−':'')+d.toFixed(2)+' 个百分点'};
  function b7Supplement(data){
    if(!data?.available||!data.supplement?.length)return '';
    const label=r=>r.split==='test'?'原测试窗':'后续时段';
    const box=data.supplement.map(r=>[label(r),r.version,r.threshold.toFixed(2),...[r.precision,r.recall,r.F1].map(b6pct),r.roi_mae.toFixed(2),r.switch_rate.toFixed(2)]);
    const raw=data.temporal.filter(r=>r.weight===0);
    const paired=raw.map(r=>{
      const match=data.temporal.find(t=>t.version===r.version&&t.split===r.split&&t.scene===r.scene&&t.weight>0);
      const fmt=(t,k)=>t?.queries?b6pct(t[k]):'—';
      return [label(r),metricName[r.scene],r.version,r.shared,r.queries,fmt(r,'rank1'),fmt(match,'rank1'),fmt(r,'reid_map'),fmt(match,'reid_map')];
    });
    return `<section class="card b6-block" id="b7-more"><details>
      <summary>展开补充实验 · 单帧检测、区域人数与跨镜排序</summary>
      <h3>单帧检测与轨迹统计</h3>
      <p class="dim">单帧展示分别使用在验证集上使检测 F1 最高的阈值。区域人数与换号沿用主实验跟踪结果，跟踪器接收的检测阈值始终是 0.05。</p>
      ${table(['时段','版本','展示阈值','精确率','召回率','检测 F1','区域人数 MAE','每千次匹配换号'],box,'b6-table')}
      <p class="dim">用框底边中点统计区域内人数。对每帧的预测人数与标注人数取绝对误差，再对 8 个区域等权平均。区域有重叠，不能相加当作全校人数。</p>
      <h3>相同候选下的时间辅助检索</h3>
      <p class="dim">在每行内保持查询与候选集合不变，仅调整候选顺序。走廊参考通行时间，广场优先考虑观察时间重叠的轨迹。此实验独立于回放中的最终匹配。</p>
      ${table(['时段','场景','版本','共享身份','查询','外观 Rank-1','加时间 Rank-1','外观 mAP','加时间 mAP'],paired,'b6-table')}
      <h3>广场的空间信息能补回多少</h3>
      <p class="dim">保持 B7 查询和图库不变，用现有 A3 标定对空间一致的候选加分。该补充实验在查看原测试段外观结果后设计，未调整回放中的实际关联。</p>
      ${table(['时段','查询数','外观 Rank-1','加时间','再加空间','外观 mAP','加时间','再加空间'],data.spatial.map(r=>[label(r),r.queries,...[r.appearance,r.timed,r.geometry,r.map_raw,r.map_time,r.map_geo].map(b6pct)]),'b6-table')}
    </details></section>`;
  }
  function b7Comparison(data){
    if(!data?.available)return '';
    b7Rows=data.rows;b7Retrieval=data.retrieval;
    const aggregate=b7Rows.filter(r=>r.scene==='all');
    const by=(split,version)=>aggregate.find(r=>r.split===split&&r.version===version);
    const old=by('test','B6'),next=by('test','B7'),control=by('fresh','B6'),later=by('fresh','B7');
    const pairs=[['AP50','检测 AP50'],['IDF1','单镜 IDF1'],['MOTA','单镜 MOTA']];
    const tile=([key,title])=>`<div class="b6-cell"><div class="b6-title"><strong>${title}</strong><span class="${next[key]<old[key]?'b7-loss':''}">${b7Change(old[key],next[key])}</span></div>
      ${[old,next].map(x=>`<div class="b6-line"><b>${x.version}</b><div><i style="width:${Math.min(100,Math.max(0,100*x[key]))}%"></i></div><strong>${b6pct(x[key])}</strong></div>`).join('')}</div>`;
    return `<section class="card b6-block" id="b7-compare">
      <div class="section-head"><h2>B7 行人检测微调</h2>${tag('四机位 · 两个测试时段','good')}</div>
      <p class="dim">用 1,592 张独立训练图微调单类检测器，用验证集选择检测器、ByteTrack 参数和 OSNet 翻转增强。下图对比同一批 4,800 帧。B7 直接输出行人框，不再叠加 B6 的框校准。</p>
      <div class="b6-grid">${pairs.map(tile).join('')}</div>
      <p>原测试窗在相同置信度 0.05 下，检测精确率从 ${b6pct(old.precision)} 变为 ${b6pct(next.precision)}，召回率从 <b>${b6pct(old.recall)}</b> 变为 <b>${b6pct(next.recall)}</b>，检测 F1 从 ${b6pct(old.F1)} 变为 ${b6pct(next.F1)}。漏跟框从 ${old.FN.toLocaleString('zh-CN')} 变为 ${next.FN.toLocaleString('zh-CN')}，身份切换从 ${old.IDSW} 次变为 ${next.IDSW} 次。</p>
      ${table(b7Title,aggregate.filter(x=>x.version!=='B5').map(b7Values),'b6-table')}
      <p class="dim">后续时段取同机位第 10000–11199 帧，每路另取 1,200 帧。AP50 相比 B6 变化 ${b7Change(control.AP50,later.AP50)}。该结果检验同一机位的时间变化，不能直接推广到新机位。</p>
      <div class="section-head"><h2>双向跨镜检索</h2>${tag('查询规模随跟踪结果变化')}</div>
      ${table(['场景','版本',...reidTitles],b7Retrieval.map(b7ReidValues),'b6-table')}
      <p class="dim">检索按两个方向等权平均。可评身份和查询数可能不同。上表只用外观特征，跨镜标注存在局限，结果仅作检索诊断。最终关联时广场加入空间约束，走廊使用时间窗。检索命中率不代表最终跨镜连边精确率，B7 待独立人工复核。下方 52 对人工评审仅适用于原广场实验。</p>
      <details><summary>查看分场景数据与评测口径</summary>
        ${table(b7Title,b7Rows.filter(x=>x.scene!=='all'&&x.version!=='B5').map(b7Values),'b6-table')}
        <p class="dim">检测使用高度至少 50 像素的标注与忽略区，置信度工作点为 0.05。跟踪用全部有效标注。四机位比例取平均，错误次数求和。冻结选型为 ${esc(data.model)}，跟踪参数组为 ${esc(data.tracker)}，水平翻转增强${data.flip?'开启':'关闭'}。</p>
      </details>
    </section>`;
  }
  let benchmarks=[];
  async function evidence(){
    const page=s.page;
    $('review-tools').innerHTML='';
    $('content').innerHTML='<div class="loading-view"><i></i>读取实验记录…</div>';
    try{
      const [d,extra,newer]=await Promise.all([api('/api/course/baseline'),api('/api/course/b6').catch(()=>null),api('/api/course/b7').catch(()=>null)]);
      if(page!==s.page)return;
      benchmarks=d;
      $('review-tools').innerHTML=(newer?.available?btn('下载 B7','b7Csv','primary','down'):'')+(extra?.available?btn('下载改进对照','b6Csv','soft','down'):'')+btn('下载 B5','benchCsv','soft','down');
      const steps=[['视频输入','SCOUT / 合成样例'],['单镜跟踪','YOLOv8 + ByteTrack'],['行人特征','OSNet · 外观向量'],['跨镜关联','时空拓扑与指派'],['匿名分析','轨迹与区域统计']];
      $('content').innerHTML=`<div class="stack" id="tab-evidence">
        <div class="pipeline card">${steps.map(([k,v],i)=>`<div><em>0${i+1}</em><b>${k}</b><small>${v}</small></div>`).join('')}</div>
        ${b7Comparison(newer)}
        ${b7Supplement(newer)}
        ${comparison(extra)}
        <section class="card"><div class="section-head"><h2>历史实验 · B5</h2>${tag('sequence_2 · 历史实测')}</div>
          ${table(headings,displayRows(d),'benchmarks')}
          <p class="dim">B5 为固定历史实验，切换回放或新建任务不会改变本表。各指标按机位取均值。检测为行人单类，IoU 0.5，采用高度至少 50 像素的清晰目标口径并处理忽略框。IDF1 与 MOTA 使用全量标注。处理 FPS 来自原实验，与播放倍速无关。</p>
        </section>
        <div class="two-col equal"><section class="card"><div class="section-head"><h2>历史实验 · B5 双向行人重识别</h2>${tag('跟踪轨迹检索','good')}</div>
          ${table(['场景','机位对','共享 ID','Rank-1'],d.filter(r=>r.scenario!=='3cam').map(r=>{
            const q=r.retrieval[0];return [metricName[r.scenario],q.cams.map(C.camNo).join(' ↔ '),q.shared,pct(q.rank1)]}))}
          <p class="dim">取两个检索方向的宏平均。三路实验中，19 号与另外两路没有可评的共享身份，故不报告其 Rank-1。样本较少，跨镜身份标注存在断裂。</p>
        </section><section class="card"><div class="section-head"><h2>数据划分</h2>${tag('每段 1,200 帧')}</div>
          ${table(['场景','验证帧','测试帧'],[['广场双路','3000–4199','8400–9599'],['走廊双路','1200–2399','7200–8399'],['三路扩展','沿用广场参数','8400–9599']])}
          <p class="dim">同一序列按时间划分，三路扩展复用广场双路测试帧。广场几何方案仅在验证窗校准，冻结后在测试窗评估。</p>
        </section></div>
        <section class="card"><div class="section-head"><h2>如何解读跨镜结果</h2><button data-tab="review" class="soft">查看六方案对比 ${icon('right',16)}</button></div>
          ${note('sequence_2 的跨镜真值 ID 存在断裂。自动关联精确率、召回率、F1 和全局 IDF1 只作诊断。人工评测单独使用 52 对候选，不能外推为全场准确率。','warn')}
          <p class="dim">依据　experiments/post_fix_baseline/b5_metrics.json · scout_revised_table.csv · docs/METRIC_PROTOCOL.md</p>
        </section></div>`;
      C.b101?.legacyHint('evidence');
    }catch(e){if(page===s.page)$('content').innerHTML=empty('历史指标无法读取',e.message,btn('重试','retryBench','primary','refresh'))}
  }
  C.renderers.review=renderReview;C.renderers.evidence=evidence;
  Object.assign(actions,{
    version:el=>{s.version=el.dataset.version;s.search='';s.filter='error';renderReview()},
    method:el=>choose(el.dataset.method),retryReview:renderReview,retryBench:evidence,
    focusKind:el=>{actions.filter(el);$('case-review').scrollIntoView({block:'start'})},
    filter:el=>{s.filter=el.dataset.kind;s.search='';$('case-search').value='';cases()},
    zoomCase:el=>el.setAttribute('aria-pressed',String(el.classList.toggle('zoom'))),
    case:el=>openCase(+el.dataset.num),prevCase:()=>shiftCase(-1),nextCase:()=>shiftCase(1),
    scoresCsv:()=>{const d=s.review;if(!d)return;
      csv('Plaza_52_'+s.version+'_scores',[['人工版本','方案','方法','选中','TP','FP','FN','TN','精确率','候选池召回率','候选池F1'],
        ...d.scores.map(r=>[d.sheet,r.method,r.name,r.pred,r.tp,r.fp,r.fn,r.tn,pct(r.p),pct(r.r),pct(r.f)])])},
    casesCsv:()=>{const d=s.review;if(!d)return;
      csv('Plaza_52_'+s.version+'_'+s.method,[['人工版本','方案','原题序','案例号','人工判断','算法','类别','外观相似度','分配结果'],
        ...d.cases.map(c=>{const a=c.methods[s.method];return [d.sheet,s.method,c.num,c.id,human(c),a.selected?'选中':'未选',label[kind(c)],a.sim,explain[a.outcome]]})])},
    b7Csv:()=>csv('SCOUT_B7',[[...b7Title,...reidTitles],...b7Rows.map(r=>{const q=r.split==='test'&&b7Retrieval.find(t=>t.scene===r.scene&&t.version===r.version);return [...b7Values(r),...(q?b7ReidValues(q).slice(2):['','','','',''])]})]),
    b6Csv:()=>csv('SCOUT_B5_B6', [[...b6Titles,...reidTitles],...b6Rows.map(r=>[...b6Values(r),...reidValues(r)])]),
    benchCsv:()=>csv('SCOUT_B5_metrics',[[...headings,'轨迹检索 Rank-1（双路）','检测统计口径','跟踪统计口径'],
      ...evidenceRows(benchmarks).map((row,i)=>[...row,benchmarks[i].scenario==='3cam'?'不合并':pct(benchmarks[i].retrieval[0].rank1),'clear_h50_with_ignore','all_gt'])])
  });
})();
