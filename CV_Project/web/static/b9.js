(()=>{

'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('results').textContent);
const base=location.protocol==='file:'?'http://127.0.0.1:8021':location.origin;
const args=new URLSearchParams(location.search),esc=s=>String(s).replace(/[&<>"']/g,q=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[q]));
const split={test:'原测试',fresh:'后续时段',hold:'短片',transfer:'交换时段',early:'新增 A',gap:'新增 B',late:'新增 C',dawn:'留出 1',noon:'留出 2',end:'留出 3'};
const sceneName={plaza:'广场',corridor:'走廊'},decisions={same:'同一人',different:'不同人',unsure:'不确定'},origin={single:'单镜',manual:'人工确认',prediction:'模型预测'};
const levels={weak:['弱线索',''],review:['建议复核','warn'],prediction:['模型配对','blue']};
const fixed=(n,d=2)=>n==null?'—':Number(n).toFixed(d),pct=(v,d=2)=>v==null?'—':fixed(v*100,d)+'%',num=n=>Number(n).toLocaleString('zh-CN'),sum=(a,k)=>a.reduce((n,r)=>n+(+r[k]||0),0);
const pill=(v,cl='')=>`<span class="pill ${cl}">${v}</span>`,empty=t=>`<div class="empty">${t}</div>`;
const panel=(a,b,content,cl='')=>`<section class="panel ${cl}"><div class="cardtitle"><div><h2>${a}</h2>${b?`<p>${b}</p>`:''}</div></div>${content}</section>`;
const tile=(a,b,c,cl='')=>`<div class="tile ${cl}"><div class="key">${a}</div><strong>${b}</strong><small>${c}</small></div>`;
const note=(h,t,w=false)=>`<div class="notice ${w?'warn':''}"><b>${h}</b><p>${t}</p></div>`;
const btn=(action,label,val='',cl='',extra='')=>`<button type="button" data-do="${action}" data-v="${esc(val)}" class="${cl}" ${extra}>${label}</button>`;
const link=(href,label,cl='btn')=>`<a class="${cl}" href="${esc(href)}" target="_blank" rel="noopener">${label}</a>`;
const opt=(a,b,c)=>`<option value="${esc(a)}"${a===c?' selected':''}>${esc(b)}</option>`;
const choices=(key,list,val)=>`<div class="switch">${list.map(([a,b])=>btn(key,b,a,a===val?'on':'',`aria-pressed="${a===val}"`)).join('')}</div>`;
const table=(titles,body,cls='')=>`<div class="table ${cls}"><table><thead><tr>${titles.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${body.join('')}</tbody></table></div>`;
const row=(a,cl='')=>`<tr class="${cl}">${a.map(v=>`<td>${v??'—'}</td>`).join('')}</tr>`;
const meter=(x,cl='')=>`<div class="meter"><i class="${cl}" style="width:${Math.max(0,Math.min(100,x*100))}%"></i></div>`;
const bar=(title,n,cl='')=>`<div class="barrow"><b>${title}</b>${meter(n,cl)}<b>${pct(n)}</b></div>`;
let model,byKey,result,version=['B9','B9-S'].includes(args.get('v'))?args.get('v'):'B8',scene=args.get('scene')==='corridor'?'corridor':'plaza';
let alternate=false;
let section,anchor=args.get('track'),peer=args.get('peer'),part='test',queryFilter='all',viewGroup='',records=[],historyStack=[],canKeep=true,timerToast;
const currentView=()=>['overview','compare','find','review','flow'].includes(location.hash.slice(1))?location.hash.slice(1):'overview';
function notify(msg){
 $('toast').textContent=msg;$('toast').hidden=false;clearTimeout(timerToast);
 timerToast=setTimeout(()=>$('toast').hidden=true,4800);
}
function refreshURL(){
 const q=new URLSearchParams({scene,v:version});
 if(anchor)q.set('track',anchor);
 if(peer&&section==='review')q.set('peer',peer);
 if(section==='compare'){q.set('cam',camera);q.set('frame',frame);q.set('source',eventVer);q.set('third',third)}
 history.replaceState(null,'','?'+q+'#'+section);
}
const isSamePair=(d,a,b)=>(d.a===a&&d.b===b)||(d.a===b&&d.b===a);
const currentDecision=(a,b)=>records.find(d=>isSamePair(d,a,b))?.decision;
function recompute(items){
 return window.B9Correction.recompute(model.tracks,model.search.mutual,items,10);
}
const storeName=()=>`campus.review.${model.run}.${model.token}`;
function selectModel(){
 model=data.models[version+'_'+scene];
 byKey=new Map(model.tracks.map(t=>[t.key,t]));
 for(const t of model.tracks)t.frames=t.points.map(p=>p[0]);
 records=[];historyStack=[];viewGroup='';canKeep=true;queryFilter='all';alternate=false;
 try{
  const v=JSON.parse(localStorage.getItem(storeName())||'[]');
  if(Array.isArray(v)){recompute(v);records=v}
 }catch(e){canKeep=false;notify('此窗口的本地记录不可用，请导出复核结果以备份。')}
 result=recompute(records);
 if(!byKey.has(anchor)){
  const pairs=model.search.mutual;
  const first=pairs.find(x=>x.accept)||pairs.find(x=>model.search.top5[x.a]?.[0]?.level==='review')||pairs[0];
  anchor=first?.a||model.tracks[0].key;peer=null;
 }
}
function changeRecords(next,remember=true){
 let nextResult;
 try{nextResult=recompute(next)}catch(e){
  notify('同一片段只能确认一名跨镜对象。请先撤销已有的同人判断，或检查导入的编号。');return false
 }
 if(remember){historyStack.push(records);if(historyStack.length>100)historyStack.shift()}
 records=next;result=nextResult;viewGroup='';
 try{if(canKeep)localStorage.setItem(storeName(),JSON.stringify(records))}catch(e){canKeep=false}
 return true
}
function download(name,body,mime='text/csv;charset=utf-8'){
 const href=URL.createObjectURL(new Blob([mime.startsWith('text')?'\uFEFF':'',body],{type:mime}));
 const a=document.createElement('a');a.href=href;a.download=model.run+'_'+name;document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(href),2200)
}
function exportData(kind){
 if(kind==='csv')download('groups.csv',B9Correction.csv(result));
 if(kind==='json')download('review.json',JSON.stringify({run:model.run,token:model.token,reviews:records},null,2),'application/json');
 if(kind==='labels')download('decisions.csv',['run,a,b,decision,decision_zh',...records.map(r=>[model.run,r.a,r.b,r.decision,decisions[r.decision]].join(','))].join('\r\n'));
 if(kind==='paths'){
  const lines=['group,group_source,cam,local_track,original_anon,frame,source_frame,timestamp_sec,foot_x,foot_y,interpolated'];
  for(const group of result.groups)for(const k of group.keys){
   const t=byKey.get(k);
   for(const [f,x,y,r,b,filled,ts] of t.points)lines.push([group.id,group.source,t.cam,t.local,t.number,f,model.source+f,ts,(x+r)/2,b,filled].join(','))
  }
  download('trajectories.csv',lines.join('\r\n'))
 }
}
async function loadReview(file){
 if(!file)return;
 try{
  if(file.size>1024*1024)throw Error('size');
  const doc=JSON.parse(await file.text());
  if(doc.run!==model.run||doc.token!==model.token||!Array.isArray(doc.reviews))throw Error('run');
  const cleaned=doc.reviews.map(x=>({a:x.a,b:x.b,decision:x.decision}));
  recompute(cleaned);
  if(records.length&&!confirm('用导入的记录替换当前场景的复核记录？可撤销。'))return;
  if(changeRecords(cleaned)){paint();notify(`已恢复 ${cleaned.length} 条复核记录`)}
 }catch(e){notify('导入失败。请选择同一场景、同一版本导出的复核 JSON，检查一对一约束。')}
}
const info=(k)=>{const t=byKey.get(k);return `CAM ${t.cam} · T${t.local}`};
const follow=k=>base+'/?run='+model.run+'&follow='+encodeURIComponent(byKey.get(k).number)+'#sync';
const ranked=k=>(alternate?model.alternate:model.search.top5)[k]||[];
const ruleName=()=>((version==='B8')!==alternate?'B8':'B9');
const recovery=k=>model.lost[k]||[];
function preferLost(){
 const t=model.tracks.filter(t=>recovery(t.key).length).sort((a,b)=>recovery(b.key)[0].score-recovery(a.key)[0].score)[0];
 if(t){anchor=t.key;peer=null}
}
function showTitle(tag,title,subtitle,controls=''){
 $('title').textContent=title;$('intro').textContent=subtitle;$('scope').innerHTML=controls;
 $('eyebrow').textContent=tag;$('home').href=base+'/?run='+model.run+'#sync';
 $('archive').href=location.protocol==='file:'?'./00_B8_同人跟踪与跨镜复核.html':base+'/static/b8.html';
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.getAttribute('href')==='#'+section));
}
function scope(){
 return choices('scene',Object.entries(sceneName),scene)+choices('version',[['B8','B8 稳定'],['B9','B9 双向'],['B9-S','B9-S 共享']],version)
}
function go(to,k,other){
 if(k){anchor=k;peer=other||null;queryFilter='all';viewGroup=''}
 if(location.hash!=='#'+to){location.hash=to}else{paint();window.scrollTo(0,0)}
}


function cohorts(){
 const labels={known:'历史 4 段',blind_b9:'新增 3 段',blind_stable:'最后留出 3 段',all_stable:'合计 10 段'};
 const list=data.cohorts.filter(x=>Object.hasOwn(labels,x.cohort)&&x.version!=='B9');
 const lines=list.map(r=>row([labels[r.cohort],r.version,num(r.frames),num(r.IDSW),fixed(r.rate_per_1000),num(r.FM),num(r.FP),num(r.FN),pct(r.clean_ratio)],r.cohort==='all_stable'?'highlight':''));
 return panel('十个时段合计，换号减少了多少？','按事件数和窗口数累加。IDF1 与 MOTA 保留逐段结果。',
 table(['范围','版本','帧数','换号','每千次匹配换号','断轨','误报','漏跟','5 秒同号率'],lines)+
 '<div class="foot">十段共 25,480 帧。B9-S 少 96 次换号和 103 次断轨，多 808 个漏跟框。只有最后 3,160 帧是在 B9-S 参数确定后才首次评估。</div>')
}
function rankPairs(){
 const lines=data.paired.map(r=>row([sceneName[r.scene],r.version,r.queries,r.one_old_only,r.one_new_only,r.five_both,r.five_old_only,r.five_new_only,r.five_neither]));
 return '<details class="panel"><summary>同一批查询，哪些结果受排序影响？</summary><p class="space">原测试，逐条计数。旧排序为 B8，新排序为 B9。“前五”指正确对象进入前五名，两个方向的查询直接相加。</p>'+
 table(['场景','轨迹','查询','仅旧首选对','仅新首选对','双方前五命中','仅旧前五','仅新前五','均不在前五'],lines)+'</details>'
}

function delta(a,b,higher=true,label='',scale=1){
 const d=(a-b)*scale;
 return pill((d>0?'+':'')+(scale===1?d:fixed(d))+label,d===0?'':(higher?d>0:d<0)?'good':'bad')
}
function overview(){
 const current=data.overall.filter(x=>x.part===part),newv=current.find(r=>r.version==='B9-S')||current.find(r=>r.version==='B9');
 const old=current.find(r=>r.version==='B8'),reference=data.overall.filter(x=>x.part==='test');
 const options=Object.keys(split).filter(k=>data.overall.some(r=>r.part===k));
 showTitle('SCOUT  /  SEQUENCE 02','同一个人，能跟多久？','四台相机分别评估跟踪。切换时段可查看换号、断轨和连续 5 秒同号的表现。',
 `<label>评估时段<select id="part">${options.map(k=>opt(k,split[k],part)).join('')}</select></label>`);
 const name=newv.version,headline=`${name} 对比 B8`,tag=(a,b)=>delta(a,b,true,' 个百分点',100);
 const tiles=`<div class="tiles">${tile('身份一致性 · IDF1',pct(newv.IDF1),tag(newv.IDF1,old.IDF1),'accent')}${tile('综合跟踪 · MOTA',pct(newv.MOTA),tag(newv.MOTA,old.MOTA))}${tile('身份切换 · IDSW',num(newv.IDSW)+' 次',delta(newv.IDSW,old.IDSW,false,' 次')+' B8 为 '+old.IDSW+' 次')}${tile('5 秒连续同号',pct(newv.clean/newv.windows),`${newv.clean} / ${newv.windows} 窗口，B8 为 ${old.clean} 个`)}</div>`;
 const nav=`<div class="row"><div class="statline">${pill(headline,'good')}<b>${split[part]}</b> ${num(old.frames)} 帧 · ${num(old.GT)} 个标注框</div><div class="tools">${btn('goto','查找丢失片段','find')}${btn('goto','查看三版换号回放 →','compare','primary')}</div></div>`;
 const mainTable=panel('跟踪结果',`${split[part]} · IDF1、MOTA、精确率和召回率为四机位等权平均，其余合计`,
 table(['版本','IDF1 ↑','MOTA ↑','换号 ↓','断轨 ↓','漏跟 ↓','误报 ↓','精确率','召回率'],current.map(r=>row([r.version,pct(r.IDF1),pct(r.MOTA),r.IDSW,r.FM,num(r.FN),num(r.FP),pct(r.precision),pct(r.recall)],r.version===name?'highlight':'')))+
 `<p class="foot">B7 为微调版，B8 为稳定回放，B9 为双向跟踪实验。${current.some(r=>r.version==='B9-S')?'B9-S 让四个机位共用同一套规则。':''}检测器保持一致。换号次数受检出数影响，${name} 每千次匹配换号 ${fixed(newv.id_rate)} 次，B8 为 ${fixed(old.id_rate)} 次。</p>`);
 const short=panel('连续 5 秒保持同一编号','每个窗口包含同一标注行人的 50 个连续可见帧',
 current.map(r=>bar(r.version,r.clean/r.windows,({'B7':'alt','B9':'new','B9-S':'blue'})[r.version])).join('')+
 `<div class="foot">${name} 有 ${newv.clean} 个窗口全程同号，其中 ${newv.measured} 个不含插值。另有 ${newv.missed} 个窗口完全漏跟。尾部不足 50 帧的片段不计。</div>`);
 const cams=panel('哪个机位容易换号？','固定显示原测试 · 选择机位直接跳到换号帧',table(['机位','B8 IDF1','B9-S IDF1','B8 换号','B9-S 换号','回放'],[12,15,23,24].map(c=>{
  const get=v=>data.detail.find(r=>r.cam===c&&r.version===v),a=get('B8'),b=get('B9-S');
  return row([`CAM ${c}`,pct(a.IDF1),pct(b.IDF1),a.IDSW,`${b.IDSW} ${delta(b.IDSW,a.IDSW,false)}`,btn('camjump','定位 ↗',c,'link')])
 })));
 const recover=panel('丢失后，还能找回吗？','固定显示原测试 · 同一相机内搜索之后 8 秒的新轨迹',
 table(['轨迹','给出建议','有后续片段','首选命中','前三命中'],['B8','B9','B9-S'].map(v=>{
  const group=data.recovery.filter(r=>r.version===v&&r.part==='test');
  return row([v,sum(group,'shown'),sum(group,'opportunities'),sum(group,'hit1'),sum(group,'hit3')])
 }))+'<p class="foot">“给出建议”包含所有有候选的轨迹。命中统计只针对可映射到同一标注身份、确有后续片段的样本，未给出建议也记为未命中。不能据此推算所有建议的正确率。</p>');
 const searches=['corridor','plaza'].map(sc=>{
  const rows=data.scores.filter(r=>r.scene===sc&&r.part===part);
  if(!rows.length)return '';
  const pick=(v,rule)=>rows.find(r=>r.version===v&&r.route===rule);
  const list=[pick('B7','B7_time'),pick('B8','B8_route'),pick('B8','B9_route'),pick('B9','B8_route'),pick('B9','B9_route'),pick('B9-S','B8_route'),pick('B9-S','B9_route')].filter(Boolean);
  const e=data.agreement.find(r=>r.part===part&&r.scene===sc&&r.gate==='auto'&&r.version==='B9-S');
  return panel(`${sceneName[sc]} · 跨镜候选`,(sc==='corridor'?'CAM 12 ⇄ 15':'CAM 23 ⇄ 24')+'　'+split[part]+'　·　双向宏平均',
   table(['轨迹 / 排序','共同 ID','查询','首选','前五','mAP'],list.map(r=>row([`${r.version} / ${r.route.slice(0,2)}`,r.shared,r.queries,pct(r.rank1),pct(r.rank5),pct(r.reid_map)],r.version==='B9-S'&&r.route==='B9_route'?'highlight':'')))+
   `<p class="foot">${sc==='corridor'?'走廊保留候选，全部交由人工复核。':`B9-S 自动配对 ${e?.count??0} 组，其中 ${e?.comparable??0} 组两侧可映射到标注，${e?.agree??0} 组编号一致。这里只做一致性检查。`}${part==='test'?btn('openreview','查看原测试候选 ↗',sc,'link'):''}</p>`)
 }).join('');
 const details=`<details class="panel"><summary>展开所有时段的同口径结果</summary><div class="space">${table(['时段','版本','帧数','IDF1','MOTA','换号','断轨','5 秒同号','无插值同号','全漏'],options.flatMap(s=>data.overall.filter(r=>r.part===s).map(r=>row([split[s],r.version,num(r.frames),pct(r.IDF1),pct(r.MOTA),r.IDSW,r.FM,`${r.clean}/${r.windows}`,r.measured,r.missed],r.version==='B8'?'':'highlight'))))}</div>
 <p class="foot">原测试、后续时段、短片和交换时段此前已评估。新增 A、B、C 分别取原序帧 [6720,7200)、[9600,10000)、[11200,11700)，在 B9 锁定后评估。${options.includes('dawn')?'二次试验另留 [960,1200)、[4200,4480)、[11700,11970) 供 B9-S 检查。':''}所有时段来自相同机位，不能证明跨校泛化。</p></details>`;
 $('content').innerHTML=`<div class="stack">${nav}${tiles}${note('默认保留 B8',`原测试中，B9-S 比 B8 少换号 15 次、少断轨 12 次，漏跟多 194 框。B9 双向版多换号 45 次。选择版本时请同时看召回率和跨镜命中率。人工修订不计入实验分数。`,true)}
 <div class="grid lead">${mainTable}${short}</div>${cohorts()}${searches?`<div class="grid">${searches}</div>`+note('如何读跨镜结果','比较排序要固定轨迹版本。更换轨迹后，查询数和候选名单也会变。先分别计算两个方向的命中率，再等权平均。没有共同身份时留空。'):''}
 <div class="grid">${cams}${recover}</div>${rankPairs()}${details}</div>`;
}


function listTracks(){
 const all=model.tracks.slice().sort((a,b)=>a.cam-b.cam||a.local-b.local);
 return all.filter(t=>{
  const k=t.key;
  if(queryFilter==='lost')return recovery(k).length;
  if(queryFilter==='auto')return model.search.top5[k]?.[0]?.level==='prediction';
  if(queryFilter==='mutual')return ranked(k)[0]?.mutual;
  if(queryFilter==='marked')return records.some(d=>d.a===k||d.b===k);
  if(queryFilter.startsWith('cam'))return t.cam===Number(queryFilter.slice(3));
  return true
 })
}
function locator(isLost){
 const options=[['all','所有轨迹'],...model.cams.map(c=>['cam'+c,'CAM '+c]),['lost','有续轨建议'],['auto','模型已配对'],['mutual','双向首选'],['marked','已有人工判断']];
 const list=listTracks();
 const pos=list.findIndex(t=>t.key===anchor);
 const select=list.map(t=>opt(t.key,`${info(t.key)}　${t.number}　${fixed(t.start/10,1)} 秒`,anchor)).join('');
 return `<div class="row"><div class="tools">
 <select id="filter" aria-label="筛选轨迹">${options.map(([k,v])=>opt(k,v,queryFilter)).join('')}</select>
 <select id="anchor" aria-label="选择行人轨迹">${pos<0?opt(anchor,info(anchor),anchor):''}${select}</select>
 ${btn('stepA','‹ 上一条',-1,'',list.length?'':'disabled')}${btn('stepA','下一条 ›',1,'',list.length?'':'disabled')}
 <span class="subtle">${pos+1} / ${list.length}</span>
 </div><div class="tools">${isLost?btn('pickLost','定位有候选的片段','','primary'):btn('goto','查看纠正后轨迹 →','flow','primary')}</div></div>`
}
function portrait(k,desc){
 const t=byKey.get(k);
 const pics=t.pics.map(r=>`<figure><img src="${r.img}" alt="${info(k)} 第 ${r.frame} 帧"><figcaption>帧 ${r.frame}</figcaption></figure>`).join('');
 return `<div class="portrait">
 <div class="minihead"><span class="overline">${desc}</span>${pill(result.byTrack[k]+' · '+t.number,'good')}</div>
 <div class="row"><b class="name">${info(k)}</b>${link(follow(k),'跟随回放 ↗')}</div>
 <div class="subtle">${fixed(t.start/10,1)} – ${fixed(t.end/10,1)} 秒　·　${t.points.length} 帧　·　插值 ${t.points.filter(p=>p[5]).length} 帧</div>
 <div class="pics">${pics||empty('暂无可用缩略图')}</div>
 <div class="row">${btn('focuscam','查看同帧三版',k,'link')}${btn('inspect','查看轨迹',k,'link')}</div></div>`
}
function candidate(q,index,active,lost){
 const t=byKey.get(q.key),sel=currentDecision(anchor,q.key);
 let ev=lost?(q.evidence==='supported'?['多项支持','good']:['弱线索','']):levels[q.level];
 if(!lost&&sel)ev=[decisions[sel],'good'];
 return `<button type="button" class="candidate ${active?'selected':''}" data-do="pick" data-v="${esc(q.key)}" aria-pressed="${active}">
 <span class="order">${index+1}</span><img alt="" class="photo" src="${t.pics[Math.floor(t.pics.length/2)].img}">
 <span class="grow"><b>${info(q.key)}</b><small>${lost?'间隔 '+fixed(q.gap_seconds,1)+' 秒':(q.mutual?'双向首选':'单向候选')} · ${fixed(q.score,3)}</small></span>${pill(ev[0],ev[1])}</button>`
}
function evidence(q,lost=false){
 if(!q)return empty('该片段不在前五名。可以人工核对，未保存它的分项分数。');
 const fields=lost?[['appearance','外观'],['color','衣着颜色'],['motion','运动衔接']]:
 [['appearance','平均外观'],['views','分段外观'],['color','衣着颜色'],['timing','时间相容'],['spatial',scene==='plaza'?'空间投影':'出入口相容'],['motion',scene==='plaza'?'运动一致':'通行方向']];
 const main=fields.map(([k,title])=>`<div class="item"><div><span>${title}</span><b>${fixed(q[k],3)}</b></div>${meter(q[k]??0,q[k]<.3?'new':'')}</div>`).join('');
 const more=lost?`两段之间有 ${q.gap_frames} 帧未观测。外观和颜色来自遮挡前后的轨迹，运动项检查位移、速度和目标尺度。`:
 `${q.mutual?'两个方向都把对方排在首位。':'两侧未互选。'}${q.margin!=null?'与次选最小分差 '+fixed(q.margin,3)+'。':''}${scene==='plaza'?`空间对应有 ${q.support} 帧支持。`:'走廊按出入口和通行时间筛选，停留或折返会引起误差。'}${ruleName()==='B9'?(q.agreement?'旧排序也双向首选。':'旧排序未双向首选。'):''}`;
 return `<div class="minihead"><h3>匹配依据</h3>${pill('排序分 '+fixed(q.score,3),'blue')}</div><div class="evidence">${main}</div>
 <div class="foot">${more}分项只表示证据强弱，排序分不是概率。${lost?'':'B8 使用外观与时空信息。B9 增加分段外观、颜色，并在走廊纳入方向；其余项仅供参考。'}</div>`
}
function statsMini(){
 const r=result.stats;
 return `<div class="statline">${pill('人工判断 '+records.length,'good')}<span>当前分组 <b>${r.identities}</b></span><span>配对 <b>${r.links}</b></span><span>人工确认 <b>${r.manual}</b></span><span>保留预测 <b>${r.automatic}</b></span></div>`
}
function files(){
 return `<div class="tools">${btn('export','导出判断 CSV','labels')}${btn('export','备份 JSON','json')}${btn('load','导入备份')}<input id="import" type="file" accept=".json" hidden>
 ${btn('undo','撤销上步','','',historyStack.length?'':'disabled')}</div>`
}
function reviewLog(){
 return `<details class="panel" ${records.length&&records.length<4?'open':''}><summary>人工复核记录 · ${records.length}</summary>
 <div class="row space">${files()}<span class="subtle">${canKeep?'保存在本浏览器，离线页与网页各自独立。':'当前无法在浏览器内持久保存，请备份。'}</span></div>
 ${records.length?table(['查询','候选','人工判断','操作'],records.map((q,i)=>row([info(q.a),info(q.b),decisions[q.decision],btn('recheck','回看',i,'link')+btn('forget','撤销此条',i,'link')]))):'<p class="space">尚无人工判断。模型配对与界面测试均不计入人工记录。</p>'}</details>`
}
function findOrReview(lost){
 const list=lost?recovery(anchor):ranked(anchor);
 if(!list.some(q=>q.key===peer)&&(!byKey.has(peer)||lost||byKey.get(anchor).cam===byKey.get(peer)?.cam))peer=list[0]?.key||null;
 const q=list.find(r=>r.key===peer),idx=list.findIndex(r=>r.key===peer);
 const other=byKey.get(peer),thisT=byKey.get(anchor);
 showTitle(lost?'01  /  TRACK RECOVERY':'02  /  CROSS-CAMERA REVIEW',lost?'画面里消失后，去了哪里？':'跨镜复核与纠错',
 lost?'查看当前轨迹结束后 8 秒内的同机位候选。选中候选可以继续跟随，原编号保持不变。':'逐对检查外观、时空与运动证据。每次判断都会重新分组并更新流向统计，模型输出保持原样。',scope());
 const candidateList=list.map((r,i)=>candidate(r,i,peer===r.key,lost)).join('')||empty(lost?'没有通过筛选的同镜候选。可能已离开画面、被长期遮挡，或该段已接近结束。':'另一机位缺少有效候选，可从完整列表人工选择。');
 const pair=`<div class="cols">${portrait(anchor,lost?'当前片段':'查询行人')}${other?portrait(peer,idx>=0?`候选 ${idx+1}`:'人工选择'):empty(lost?'当前轨迹没有合适的续接片段。':'请选择另一机位的轨迹。')}</div>`;
 let actions='';
 if(lost){
  actions=`<div class="tools">${other?link(follow(peer),'从候选开头跟随 ↗','btn primary')+btn('continue','以此片段继续查找',peer):''}${btn('trackreview','查看跨镜候选 →',anchor)}</div>`
 }else if(other){
  const stored=currentDecision(anchor,peer);
  const group=result.groups.find(g=>g.id===result.byTrack[anchor]);
  const paired=group.keys.includes(peer);
  const flag=stored?pill('人工判断 · '+decisions[stored],'good'):pill('还未复核');
  actions=`<div class="row"><h3>你的判断</h3><div class="tools">${flag}${pill(paired?`当前同组 · ${group.id}`:'当前分组不同',paired?'blue':'')}</div></div>
  <div class="tools reviewactions">${Object.entries(decisions).map(([code,title])=>btn('decide',title,code,`${stored===code?'chosen ':''}${code==='different'?'deny':code==='unsure'?'uncertain':''}`,`aria-pressed="${stored===code}"`)).join('')}${btn('unset','清除此对','','',stored?'':'disabled')}</div>
  <p>确认同人会优先采用人工配对。不同人或不确定会取消这一对的自动关联。已有人工配对冲突时，请先撤销原判断。</p>
  <div class="row">${statsMini()}${btn('reverse','交换查询方向',peer,'link')}</div>`
 }
 const before=`<div class="minihead"><h2>${lost?'同镜候选':'跨镜候选'}</h2>${pill(lost?list.length+' / 3':'前 '+list.length+' · 候选库 '+(model.search.gallery[anchor]||0))}</div>`;
 const manual=lost?'':`<div class="foot"><label>从另一机位选择任意片段</label><select style="width:100%;margin-top:8px" id="manualPeer" aria-label="完整候选库">${model.tracks.filter(t=>t.cam!==thisT.cam).sort((a,b)=>a.local-b.local).map(t=>opt(t.key,info(t.key)+' · '+t.number,peer)).join('')}</select></div>`;
 const compareRank=lost?'':`<div class="row cardtitle"><span class="tiny">同一候选库</span>${choices('rank',[['B8','B8 排序'],['B9','B9 排序']],ruleName())}</div>`;
 const help=lost?'多项支持表示外观、运动和综合分同时通过筛选。相似衣着会造成误配，请先看回放。':'切换排序只更新候选顺序，原模型配对和人工记录保持不变。“建议复核”表示双向首选且有空间依据。';
 $('content').innerHTML=`<div class="stack">${locator(lost)}
 <div class="grid side"><div class="panel stack">${pair}${actions}<div class="line" style="margin:0"></div><div>${other?evidence(q,lost):'<p>暂无可对照的证据。</p>'}</div></div>
 <aside class="panel rankbox">${before}${compareRank}<div class="ranking">${candidateList}</div>${manual}<p class="foot">${help}</p><div class="tools space">${lost?btn('goto','三版定位换号','compare','link'):btn('tracklost','查看同镜续轨',anchor,'link')}${link(follow(anchor),'回到原始预测 ↗','link')}</div></aside></div>
 ${lost?note('如何读图','每条轨迹最多选取前、中、后三张遮挡头部的缩略图。显示帧号从 0 起，区间按 10 帧/秒换算；双镜回放采用记录的时间戳。'):reviewLog()}</div>`;
}


function direction(g){
 if(g.keys.length===1)return 'single';
 const [a,b]=g.keys.map(k=>byKey.get(k)).sort((x,y)=>x.cam-y.cam);
 return a.end<b.start?'ab':b.end<a.start?'ba':'both'
}
function flowChart(){
 const [a,b]=model.cams,groups=result.groups;
 const size=kind=>groups.filter(g=>direction(g)===kind).length;
 const one=size('ab'),two=size('ba'),over=size('both');
 const node=(x,c)=>`<g transform="translate(${x},112)"><circle r="53" fill="#fff" stroke="#afd3c5" stroke-width="1.5"/><text y="-8" font-weight="700" font-size="19">CAM ${c}</text><text y="16" font-size="14" fill="#46645b">${model.tracks.filter(t=>t.cam===c).length} 条轨迹</text></g>`;
 const edge=(n,d)=>`<path d="${d}" fill="none" stroke="${n?'#237b68':'#a0b4ae'}" ${n?'':'stroke-dasharray="5 6"'} stroke-width="${2+Math.min(6,Math.sqrt(n)*1.4)}" marker-end="url(#arrow)"/>`;
 return `<svg class="map" role="img" aria-label="从 ${a} 到 ${b} 有 ${one} 组，反向 ${two} 组，区间重叠 ${over} 组" viewBox="0 0 550 224" font-size="15" text-anchor="middle" fill="#234b42">
 <defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#327f6d"/></marker></defs>
 ${node(89,a)}${node(461,b)}${edge(one,'M135 79 Q275 16 415 79')}${edge(two,'M415 145 Q275 208 135 145')}
 <text x="275" y="29">${a} → ${b}　${one} 组</text><text x="275" y="207">${b} → ${a}　${two} 组</text>
 <rect x="183" y="92" width="184" height="40" rx="20" fill="#dbece3"/><text x="275" y="117" font-weight="600">区间重叠　${over} 组</text></svg>`
}
function pathPlot(k){
 const t=byKey.get(k),xy=([f,x,y,r,b])=>[(x+r)/2,b],points=t.points;
 const paths=[];
 for(const z of points){
  const last=paths.at(-1)?.at(-1);
  if(!last||last[0]!==z[0]-1||last[5]!==z[5])paths.push(last&&last[0]===z[0]-1?[last,z]:[z]);else paths.at(-1).push(z)
 }
 const first=xy(points[0]),last=xy(points.at(-1)),id='grid'+t.cam;
 return `<div class="pathwrap"><div class="minihead"><b>${info(k)}</b><span>${t.number}</span></div>
 <svg class="path" viewBox="0 0 1920 1080" role="img" aria-label="${info(k)} 的画面足点轨迹"><defs><pattern id="${id}" width="240" height="180" patternUnits="userSpaceOnUse"><path d="M240 0H0V180" fill="none" stroke="#d3e6db" stroke-opacity=".12" stroke-width="4"/></pattern></defs>
 <rect width="1920" height="1080" fill="#193631"/><rect width="1920" height="1080" fill="url(#${id})"/>
 ${paths.map(a=>`<polyline points="${a.map(z=>xy(z).join(',')).join(' ')}" fill="none" stroke="${a.at(-1)[5]?'#ffb768':'#85e3ba'}" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>`).join('')}
 <circle cx="${first[0]}" cy="${first[1]}" r="29" fill="#193631" stroke="white" stroke-width="12"/><circle cx="${last[0]}" cy="${last[1]}" r="23" fill="#ffe0a0"/></svg>
 <div class="minihead space"><span>第 ${t.start} – ${t.end} 帧</span>${link(follow(k),'跟随 ↗','link')}</div>
 <div class="tools">${btn('trackreview','跨镜复核',k,'link')}${btn('tracklost','丢失找回',k,'link')}</div></div>`
}
function flow(){
 showTitle('03  /  ANONYMOUS TRAJECTORIES','轨迹与流向','按当前复核结果重新分配 R 编号。画面中的原始模型编号保持不变，每个版本和场景单独统计。',scope());
 const stats=result.stats,groups=result.groups,linked=groups.filter(g=>g.keys.length===2);
 const sel=groups.find(g=>g.id===viewGroup)||groups.find(g=>g.id===result.byTrack[anchor])||linked[0]||groups[0];
 viewGroup=sel.id;
 const [a,b]=model.cams;
 const route={ab:a+' → '+b,ba:b+' → '+a,both:'时段重叠',single:'单镜'};
 const groupOption=g=>opt(g.id,`${g.id}　${g.keys.map(info).join(' / ')}　${origin[g.source]}`,sel.id);
 const personal=`<div class="row"><h2>查看重算后的轨迹</h2>${pill(origin[sel.source],sel.source==='manual'?'good':'blue')}</div>
 <select id="group" style="width:100%" aria-label="选择修订后匿名编号">${[...linked,...groups.filter(g=>g.keys.length===1)].map(groupOption).join('')}</select>
 <div class="statline">${pill(sel.id,'good')}<b>${route[direction(sel)]}</b> ${sel.first} – ${sel.last} 帧　·　覆盖 ${fixed(sel.visibleSeconds,1)} 秒</div>
 <div class="${sel.keys.length===2?'cols':'stack'}">${sel.keys.map(pathPlot).join('')}</div>
 <p>以各机位图像坐标绘制足点。白圈为起点，黄点为终点，橙色线段包含插值。不同相机的像素坐标不直接相连。</p>`;
 const head=`<div class="tiles">${tile('匿名分组',stats.identities,`${stats.tracks} 条单镜轨迹`,'accent')}${tile('跨镜配对',stats.links,`其中 ${stats.manual} 组为人工确认`)}${tile('保留模型配对',stats.automatic,`已撤销 ${stats.removed} 组模型配对`)}${tile('同帧双镜覆盖',fixed(stats.overlapSeconds,1)+' 秒','按组累计，含插值帧')}</div>`;
 const cross=linked.length?table(['分组','第一机位','第二机位','依据','时序','覆盖时长','操作'],linked.map(g=>row([g.id,...g.keys.map(info),origin[g.source],route[direction(g)],fixed(g.visibleSeconds,1)+' 秒',btn('inspect','查看',g.keys[0],'link')+btn('revpair','复核',g.id,'link')],g.id===sel.id?'highlight':''))):empty('当前没有跨镜配对。可在复核页确认或保留不确定。');
 $('content').innerHTML=`<div class="stack">${head}<div class="grid">${panel(sceneName[scene]+'双镜关系图','按片段先后统计，计量单位为匿名分组',
 flowChart()+`<div class="foot">图中的箭头仅表示预测片段存在时间先后。区间重叠时不判断方向。总数包含未复核的模型配对，不能当作校园实际通行人数。</div><div class="tools space">${btn('goto','继续跨镜复核','review','primary')}${btn('export','导出分组 CSV','csv')}${btn('export','导出足点轨迹 CSV','paths')}</div>`)}
 <section class="panel stack">${personal}</section></div>
 ${panel('当前跨镜分组','覆盖时长按 10 帧/秒计算，同一组的两条轨迹按相同帧号去重。',cross)}${reviewLog()}</div>`;
}


let camera=[12,15,23,24].includes(+args.get('cam'))?+args.get('cam'):23;
let eventVer=['B7','B8','B9','B9-S'].includes(args.get('source'))?args.get('source'):'B9';
let frame=args.has('frame')&&Number.isInteger(+args.get('frame'))?Math.max(0,Math.min(1199,+args.get('frame'))):null;
let indexEvent=null,paused=true,cycle=0,job=0,timeout,rate=1,filterCrowds=false;
let versions=['B7','B8','B9'];
let third=eventVer==='B9-S'||(args.get('third')==='B9-S'&&!eventVer.startsWith('B9'))?'B9-S':'B9';
const eventsFor=()=>data.events.filter(e=>e.cam===camera&&e.version===eventVer&&(!filterCrowds||e.crowded));
const sceneOfCam=c=>c<20?'corridor':'plaza';
const frameURL=(v,f)=>`${base}/api/runs/scout_${sceneOfCam(camera)}_${v.toLowerCase().replace('-','')}/cameras/cam_${camera}/frame/${f}?mode=local`;
function stop(){
 paused=true;cycle++;clearTimeout(timeout);
 if($('play'))$('play').textContent='▶ 播放'
}
function moveFrame(f){
 stop();frame=Math.max(0,Math.min(1199,Math.round(f)));displayFrames()
}
function goEvent(index,play=false){
 const list=eventsFor();
 if(!list.length)return;
 stop();indexEvent=(index+list.length)%list.length;
 const target=list[indexEvent];
 frame=play?Math.max(0,target.frame-15):target.frame;
 refreshEvent();displayFrames().then(()=>{if(play&&section==='compare'&&frame===Math.max(0,target.frame-15))startPlaying(Math.min(target.frame+15,1199))})
}
function updatePlay(){
 if(!$('seek'))return;
 const currentSource=(camera<20?7200:8400)+frame;
 $('seek').value=frame;$('at').textContent='第 '+frame+' 帧 / 1199 · 源帧 '+currentSource+' · '+fixed(frame/10,1)+' 秒';
 const h=eventsFor()[indexEvent];
 $('distance').textContent=h?frame===h.frame?'换号发生帧':((frame<h.frame?'距换号 ':'换号后 ')+Math.abs(h.frame-frame)+' 帧'):'所选条件无事件';
 $('distance').className='pill '+(h?.frame===frame?'warn':'');
 document.querySelectorAll('.strip button').forEach(b=>b.classList.toggle('pick',+b.dataset.v===Math.floor(frame/20)*20));
 refreshURL()
}

let focusEvent=true,detailZoom=false;
function focusImages(){
 const selected=eventsFor()[indexEvent];
 for(const v of versions){
  const host=$('cam'+v),im=host?.querySelector('img');
  if(!im)continue;
  const f=+host.dataset.frame;
  host.querySelector('svg')?.remove();im.style.transform='';
  const box=selected?.focus?.[f];
  if(!box||!focusEvent)continue;
  const [x,y,r,b]=box;
  const z=detailZoom?Math.min(3.5,Math.max(1,660/(b-y+40))):1;
  const cx=Math.max(960/z,Math.min(1920-960/z,(x+r)/2)),cy=Math.max(540/z,Math.min(1080-540/z,(y+b)/2));
  const tx=960-z*cx,ty=540-z*cy;
  im.style.transformOrigin='0 0';im.style.transform=`translate(${tx/19.2}%,${ty/10.8}%) scale(${z})`;
  const ll=x-12,tt=y-12,w=r-x+24,h=b-y+24;
  host.insertAdjacentHTML('beforeend',`<svg aria-hidden="true" viewBox="0 0 1920 1080"><g transform="translate(${tx},${ty}) scale(${z})">
   <rect x="${ll}" y="${tt}" width="${w}" height="${h}" rx="8" fill="none" stroke="#1b302f" stroke-width="${10/z}"/>
   <rect x="${ll}" y="${tt}" width="${w}" height="${h}" rx="8" fill="none" stroke="#ffe262" stroke-width="${6/z}" stroke-dasharray="${20/z} ${8/z}"/>
   <path d="M${(x+r)/2} ${tt-5}l${-22/z} ${-30/z}h${44/z}Z" fill="#ffe262" stroke="#18382e" stroke-width="${3/z}"/></g></svg>`);
 }
}

function getJPEG(v,f){
 const img=new Image();img.alt=`${v} · CAM ${camera} · 第 ${f} 帧`;
 return new Promise(resolve=>{
  const timer=setTimeout(()=>resolve(null),18000);
  img.onload=()=>{clearTimeout(timer);resolve(img)};img.onerror=()=>{clearTimeout(timer);resolve(null)};
  img.src=frameURL(v,f);
 })
}
async function displayFrames(){
 const id=++job,f=frame;
 if(!$('seek'))return false;
 updatePlay();$('loading').textContent='正在同步三版画面…';
 const imgs=await Promise.all(versions.map(v=>getJPEG(v,f)));
 if(id!==job||section!=='compare')return false;
 for(const [i,v] of versions.entries()){
  const host=$('cam'+v),img=imgs[i];
  host.replaceChildren();host.disabled=!img;host.dataset.frame=f;
  if(img)host.append(img);
  else host.innerHTML='<span class="sorry">无法读取视频。请先运行“启动校园视迹.cmd”，从主页打开 B9 跟踪诊断。</span>';
  const events=data.events.filter(e=>e.cam===camera&&e.version===v&&e.frame===f);
  $('status'+v).innerHTML=events.length?pill(events.map(e=>'T'+e.before+' → T'+e.after).join(' / '),'warn'):'<small>此帧未记录换号</small>';
 }
 focusImages();const ok=imgs.every(Boolean);
 $('loading').textContent=ok?'三版已对齐 · 第 '+f+' 帧':'视频服务未就绪，其他页可离线使用';
 if(!ok)stop();
 return ok
}
function startPlaying(until=1199){
 if(!paused){stop();return}
 if(frame>=1199)frame=-1;
 const token=++cycle;paused=false;$('play').textContent='Ⅱ 暂停';
 async function step(){
  if(paused||token!==cycle||section!=='compare')return;
  if(frame>=until){stop();return}
  const begin=performance.now();frame++;
  const done=await displayFrames();
  if(!done||token!==cycle)return;
  timeout=setTimeout(step,Math.max(0,100/rate-(performance.now()-begin)))
 }
 step()
}
function centerEvent(){
 const box=$('eventlist')?.querySelector('.events'),focus=box?.querySelector('tr.focus');
 if(!focus)return;
 const a=box.getBoundingClientRect(),b=focus.getBoundingClientRect();
 box.scrollTop+=b.top-a.top+.5*(b.height-box.clientHeight);
}
window.addEventListener('resize',()=>{if(section==='compare')requestAnimationFrame(centerEvent)});
function refreshEvent(){
 const list=eventsFor(),event=list[indexEvent];
 const example=data.cases.find(x=>x.cam===camera&&x.version===eventVer&&x.frame===event?.frame&&versions.includes(x.reference));
 $('eventtitle').textContent=event?`${eventVer} · CAM ${camera} · 第 ${event.frame} 帧`:'当前筛选无换号记录';
 $('einfo').innerHTML=event?`<div class="row"><strong style="font-size:26px">T${event.before} → T${event.after}</strong><div class="tools">${pill(event.crowded?'附近有重叠行人':'未标记近邻重叠',event.crowded?'warn':'')}${pill(event.interpolated?'插值帧':'非插值帧')}</div></div>
 <p>同一标注行人前次匹配到 T${event.before}，在源帧 ${event.source} 匹配到 T${event.after}。T 表示局部编号，视频中也可能写作 L。${event.crowded?'此处另一个标注框与预测框的 IoU 至少为 0.25，重叠仅为线索。':''}</p>
 ${example?`<p class="trackline">${example.reference} 在这个 31 帧窗口中有 <b>${example.same_frames} 帧</b>匹配到同一局部编号 T${example.reference_id}。这是用于说明差异的个例。</p>`:''}
 <div class="tools space">${btn('eventstep','‹ 上一次',-1)}${btn('replayevent','回看前后 1.5 秒','','primary')}${btn('eventstep','下一次 ›',1)}</div>
 ${eventVer!=='B7'?`<div class="tools space">${btn('episode','查原片段续轨',event.before,'link')}${btn('episode','查新片段续轨',event.after,'link')}</div>`:''}`:empty('可取消“仅看重叠”或选择另一台相机。');
 $('eventlist').innerHTML=table(['序号','帧','原编号','新编号','定位'],list.map((e,i)=>row([i+1,e.frame,'T'+e.before,'T'+e.after,btn('jump','定位 ↗',i,'link')],i===indexEvent?'focus':'')),'events');
 centerEvent();requestAnimationFrame(centerEvent);
}
function compare(){
 versions=['B7','B8',third];
 const list=eventsFor();
 if(indexEvent==null||indexEvent>=list.length)indexEvent=list.length?0:null;
 if(frame==null)frame=list[indexEvent]?.frame??0;
 showTitle('04  /  FRAME COMPARISON','定位一次换号','选择记录换号的版本，再看另外两版的同一帧。各版编号独立，可点画面放大。',
 `<label>机位<select id="camera">${[12,15,23,24].map(c=>opt(c,sceneName[sceneOfCam(c)]+' · CAM '+c,camera)).join('')}</select></label>`+
 choices('eventver',['B7','B8','B9','B9-S'].map(v=>[v,v]),eventVer));
 $('home').href=base+'/?run=scout_'+sceneOfCam(camera)+'_'+eventVer.toLowerCase().replace('-','')+'#sync';
 const counts=Array.from({length:60},(_,i)=>list.filter(e=>Math.floor(e.frame/20)===i).length);
 const boxes=versions.map(v=>`<div><div class="minihead"><b>${v} · ${{B7:'微调',B8:'稳定',B9:'双向','B9-S':'共享参数'}[v]}</b><span id="status${v}"></span></div>
 <button id="cam${v}" class="heroimg" data-do="zoom" data-v="${v}" aria-label="放大 ${v} 画面"></button></div>`).join('');
 const examples=[...data.cases].filter(r=>(r.cam===15&&r.version==='B8')||(r.cam===24&&r.version==='B9-S')||(r.cam===23&&r.version==='B9'));
 const shortcuts=examples.map(e=>btn('case','CAM '+e.cam+' · '+e.version+' 换号',data.cases.indexOf(e),'',e.cam===camera&&e.version===eventVer&&e.frame===list[indexEvent]?.frame?'aria-current="true"':'')).join('');
 const variant=eventVer.startsWith('B9')?'':choices('third',[['B9','对照 B9'],['B9-S','对照 B9-S']],third);
 const events=counts.map((n,i)=>`<button data-do="time" data-v="${i*20}" style="height:${Math.max(3,Math.round(n*40/Math.max(1,...counts)))}px" aria-label="${i*2} 秒，${n} 次换号" title="${i*2} 秒 · ${n} 次"></button>`).join('');
 $('content').innerHTML=`<div class="stack"><div class="row"><div class="tools"><b>示例</b>${shortcuts}</div>${variant}</div><div class="stage"><div class="media">${boxes}</div></div>
 <div class="panel stack"><div class="row"><div class="statline"><b id="at"></b><span id="distance"></span></div><span id="loading" class="subtle" role="status"></span></div>
 <div class="control">${btn('advance','−1 帧',-1)}${btn('play','▶ 播放','','primary','id="play"')}${btn('advance','+1 帧',1)}
 <div class="grow"><input id="seek" type="range" min="0" max="1199" value="${frame}" step="1" aria-label="同步帧"></div>
 <select id="rate" aria-label="播放倍速">${[.25,.5,1].map(r=>opt(r,r+'×',rate)).join('')}</select></div>
 <div class="row"><div class="tools"><label><input id="focusToggle" type="checkbox" ${focusEvent?'checked':''}>标出换号位置</label><label><input id="zoomToggle" type="checkbox" ${detailZoom?'checked':''}>局部放大</label></div><span class="tiny">黄框取自 ${eventVer} 换号前后 1.5 秒的预测，在三版上指向同一位置。</span></div>
 <div><div class="row"><span class="tiny">${eventVer} 换号分布 · 每柱 2 秒 · 共 ${list.length} 次</span><label><input id="crowds" type="checkbox" ${filterCrowds?'checked':''}>仅看重叠</label></div>
 <div class="strip">${events}</div><div class="row tiny"><span>0 秒</span><span>60 秒</span><span>120 秒</span></div></div></div>
 <div class="grid"><div class="panel stack"><h2 id="eventtitle"></h2><div id="einfo" class="stack"></div><p class="foot">事件按标注匹配结果定位，不会自动证明邻近的人就是丢失的行人。三路画面都解码后才前进，实际播放速度取决于本机性能。</p></div>
 <div class="panel"><div class="minihead"><h2>${eventVer} 换号清单</h2>${pill(list.length+' 次')}</div><div id="eventlist"></div></div></div></div>`;
 refreshEvent();displayFrames()
}
function openCam(c,v='B9',f=null){
 camera=c;eventVer=v;if(v.startsWith('B9'))third=v;filterCrowds=false;frame=f;
 const list=eventsFor();
 indexEvent=f==null?null:list.reduce((best,r,i)=>Math.abs(r.frame-f)<Math.abs(list[best].frame-f)?i:best,0);
 go('compare')
}


function switchScope(v,s,k){
 version=v;scene=s;anchor=k||null;peer=null;selectModel();
 if(!k&&section==='find')preferLost();
}
function paint(){
 stop();job++;section=currentView();
 if(section==='overview')overview();
 if(section==='compare')compare();
 if(section==='review'||section==='find')findOrReview(section==='find');
 if(section==='flow')flow();
 refreshURL()
}
function decide(code){
 const next=records.filter(d=>!isSamePair(d,anchor,peer));
 if(code)next.push({a:anchor,b:peer,decision:code});
 if(changeRecords(next)){
  paint();notify((code?'已记录“'+decisions[code]+'”':'已清除判断')+'，重算后共 '+result.stats.identities+' 个匿名组。'+(canKeep?'':'请备份结果。'))
 }
}
function undo(){
 if(!historyStack.length)return;
 if(changeRecords(historyStack.pop(),false)){paint();notify('已撤销上一步，分组和流向已更新。')}
}
function action(a,x){
 switch(a){
  case 'goto': if(x==='find'&&!recovery(anchor).length)preferLost();go(x);return;
  case 'scene':switchScope(version,x);break;
  case 'version':switchScope(x,scene);break;
  case 'pickLost':queryFilter='lost';preferLost();break;
  case 'rank':alternate=(version==='B8')!==(x==='B8');peer=null;queryFilter='all';break;
  case 'pick':peer=x;break;
  case 'stepA':{
   const list=listTracks(),i=list.findIndex(t=>t.key===anchor);
   if(list.length){anchor=list[(i+Number(x)+list.length)%list.length].key;peer=null;viewGroup=''}
   break
  }
  case 'openreview':switchScope(version,x);go('review');return;
  case 'trackreview':go('review',x);return;
  case 'tracklost':case 'continue':go('find',x);return;
  case 'inspect':viewGroup=result.byTrack[x];go('flow',x);return;
  case 'reverse':go('review',x,anchor);return;
  case 'revpair':{const g=result.groups.find(g=>g.id===x);go('review',...g.keys);return}
  case 'decide':decide(x);return;
  case 'unset':decide(null);return;
  case 'undo':undo();return;
  case 'forget':if(changeRecords(records.filter((_,i)=>i!==+x)))notify('已撤销这对判断。');break;
  case 'recheck':go('review',records[+x].a,records[+x].b);return;
  case 'export':exportData(x);return;
  case 'load':$('import').click();return;
  case 'camjump':openCam(+x,'B9-S');return;
  case 'case':{
   const e=data.cases[+x];
   third=[e.version,e.reference].includes('B9-S')?'B9-S':'B9';
   detailZoom=true;focusEvent=true;openCam(e.cam,e.version,e.frame);return
  }
  case 'third':third=x;break;
  case 'eventver':openCam(camera,x);return;
  case 'focuscam':{const t=byKey.get(x);openCam(t.cam,version,t.start);return}
  case 'episode':{
   const key='cam_'+camera+':T'+x;
   switchScope(eventVer,sceneOfCam(camera),key);go('find',key);return
  }
  case 'zoom':{
   stop();const img=$('cam'+x).querySelector('img');if(!img)return;
   $('caption').textContent=img.alt;
   const big=document.createElement('div');big.className='heroimg';
   for(const child of $('cam'+x).children)big.append(child.cloneNode(true));
   $('detail-body').replaceChildren(big);$('detail').showModal();return
  }
  case 'jump':goEvent(+x);return;
  case 'eventstep':goEvent(indexEvent+Number(x));return;
  case 'replayevent':goEvent(indexEvent,true);return;
  case 'time':moveFrame(+x);return;
  case 'advance':moveFrame(frame+Number(x));return;
  case 'play':startPlaying();return;
  default:return
 }
 paint()
}
selectModel();
if(currentView()==='find'&&!args.has('track'))preferLost();
if(currentView()==='compare'&&frame!=null){
 const list=eventsFor();
 indexEvent=list.reduce((k,e,i)=>Math.abs(e.frame-frame)<Math.abs(list[k].frame-frame)?i:k,0)
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button[data-do]');
 if(b&&!b.disabled)action(b.dataset.do,b.dataset.v)
});
document.addEventListener('change',e=>{
 const el=e.target,x=el.value;
 switch(el.id){
  case 'camera':openCam(+x,eventVer);return;
  case 'focusToggle':focusEvent=el.checked;if(!focusEvent){detailZoom=false;$('zoomToggle').checked=false}focusImages();return;
  case 'zoomToggle':detailZoom=el.checked;if(detailZoom){focusEvent=true;$('focusToggle').checked=true}focusImages();return;
  case 'crowds':filterCrowds=el.checked;indexEvent=null;frame=null;break;
  case 'rate':rate=+x;return;
  case 'group':viewGroup=x;anchor=result.groups.find(g=>g.id===x).keys[0];peer=null;break;
  case 'part':part=x;break;
  case 'import':loadReview(el.files[0]);el.value='';return;
  case 'filter':{
   queryFilter=x;const available=listTracks();
   if(available.length){anchor=available[0].key;peer=null;viewGroup=''}else{queryFilter='all';notify('没有符合当前条件的轨迹，已恢复完整列表。')}
   break
  }
  case 'anchor':anchor=x;peer=null;viewGroup='';break;
  case 'manualPeer':peer=x;break;
  default:return
 }
 paint()
});
document.addEventListener('input',e=>{
 if(e.target.id!=='seek')return;
 stop();frame=+e.target.value;updatePlay();job++;
 timeout=setTimeout(displayFrames,90)
});
document.addEventListener('keydown',e=>{
 if(section!=='compare'||$('detail').open||e.target.closest('button,select,input,a')||e.ctrlKey||e.altKey)return;
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();moveFrame(frame+(e.key==='ArrowRight'?1:-1))}
 if(e.key===' '){e.preventDefault();startPlaying()}
});
$('close').onclick=()=>$('detail').close();
$('detail').addEventListener('close',()=>$('detail-body').replaceChildren());
window.addEventListener('hashchange',()=>{
 if(currentView()==='find'&&section!=='review'&&section!=='flow'&&!recovery(anchor).length)preferLost();
 paint();window.scrollTo(0,0)
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
paint()

})();
