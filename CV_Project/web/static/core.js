'use strict';
window.Campus = (() => {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, s => ({
    '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
  })[s]);
  const paths = {
    collapse:'M5 3.75h14A2.25 2.25 0 0 1 21.25 6v12A2.25 2.25 0 0 1 19 20.25H5A2.25 2.25 0 0 1 2.75 18V6A2.25 2.25 0 0 1 5 3.75Z M9 4v16',
    moon:'M20.6 14.4A9 9 0 0 1 9.6 3.4a9 9 0 1 0 11 11Z',
    sun:'M8 12a4 4 0 1 0 8 0a4 4 0 1 0-8 0 M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l1.4 1.4 M17.6 17.6L19 19 M5 19l1.4-1.4 M17.6 6.4L19 5',
    search:'M3 10.5a7.5 7.5 0 1 0 15 0a7.5 7.5 0 1 0-15 0 M16 16l5 5',
    layers:'M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
    focus:'M8 3H4a1 1 0 0 0-1 1v4m18 0V4a1 1 0 0 0-1-1h-4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4M7 7h10v10H7Z',
    normal:'M8 3v5H3m13-5v5h5M3 16h5v5m13-5h-5v5',
    activity:'M2 12h4l3-8 5 16 3-8h5',
    keyboard:'M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2ZM6 9h.2M10 9h.2M14 9h.2M18 9h.2M6 12h.2M10 12h.2M14 12h.2M18 12h.2M8 15h8',
    screen:'M5 4h14q2 0 2 2v9q0 2-2 2H5q-2 0-2-2V6q0-2 2-2z M8 21h8 M12 17v4 M12 4v13',
    link:'M10 14l4-4 M8 11l-2 2a4 4 0 006 6l3-3 M9 8l3-3a4 4 0 016 6l-2 2',
    track:'M5 20c0-7 13-1 13-8V9 M14 5a4 4 0 118 0 4 4 0 01-8 0 M2 18a3 3 0 116 0 3 3 0 01-6 0 M8 5H5a2 2 0 000 4h5',
    review:'M8 4H4v17h16V4h-4 M8 3h8v4H8z M8 14l3 3 5-6',
    chart:'M4 3v17h17 M9 15v-4 M14 15V5 M19 15V8',
    tasks:'M9 5h12M9 12h12M9 19h12M3 5h1M3 12h1M3 19h1',
    down:'M12 3v12 M7 10l5 5 5-5 M4 16v5h16v-5',
    guide:'M8.8 8a3.2 3.2 0 116 1.7c-.5 1.1-2.8 1.5-2.8 4 M12 17h.01 M2 12a10 10 0 1020 0 10 10 0 10-20 0',
    refresh:'M20 6v5h-5 M4 18v-5h5 M4 8a8.5 8.5 0 0116 3 M20 16a8.5 8.5 0 01-16-3',
    cam:'M3 6h12v12H3z M15 10l6-4v12l-6-4',
    user:'M8 8a4 4 0 108 0 4 4 0 00-8 0 M4 21v-2a8 6 0 0116 0v2',
    cross:'M3 7h17l-4-4 M21 17H4l4 4',
    shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5z M8.5 11l2.5 2.5 5-5',
    clock:'M12 6v6l4 2 M2 12a10 10 0 1020 0 10 10 0 10-20 0',
    full:'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6',
    next:'M6 5l10 7-10 7z M19 5v14', prev:'M18 5L8 12l10 7z M5 5v14',
    play:'M7 4l12 8-12 8z', pause:'M7 5h3v14H7z M14 5h3v14h-3z',
    close:'M5 5l14 14 M19 5L5 19', right:'M9 5l7 7-7 7', left:'M15 5l-7 7 7 7',
    arrow:'M3 12h17l-6-6 M20 12l-6 6',
    tip:'M12 11v5 M12 7.5h.01 M2 12a10 10 0 1020 0 10 10 0 10-20 0',
    file:'M5 2h9l5 5v15H5z M14 2v6h5 M9 12h6 M9 16h6',
    plus:'M12 4v16 M4 12h16', ok:'M4 12l5 5L20 6', check:'M4 12l5 5L20 6',
    split:'M3 5h7v14H3z M14 5h7v14h-7z',
    eye:'M2 12q10-15 20 0-10 15-20 0 M9 12a3 3 0 106 0 3 3 0 10-6 0'
  };
  function icon(name, size = 18) {
    return '<svg aria-hidden="true" class="ico" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+
      (['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.72" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>';
  }
  const state = {tab:'sync', runs:[], detail:null, selected:'', loading:false, error:'',
    request:0, listing:0, page:0, frame:0, mode:'global', epoch:0, playing:false,
    speed:1, review:null, version:'final', method:'a3', filter:'error', search:'', configs:[], presets:[], tasks:[]};
  const n = (v, k=2) => v==null || !Number.isFinite(+v) ? '—' : (+v).toFixed(k);
  const pct = v => v==null ? '—' : n(v*100)+'%';
  const pad = v => String(v).padStart(2,'0');
  function time(sec) {
    const t = Math.max(0, Math.round(Number(sec || 0) * 10));
    return pad(Math.floor(t/600))+':'+pad(Math.floor(t/10)%60)+'.'+(t%10);
  }
  const camName = id => ({cam_01:'广场',cam_02:'步道',cam_23:'广场 A',cam_24:'广场 B',
    cam_12:'主走廊',cam_15:'相邻通道',cam_19:'外侧入口',cam_A:'机位 A',cam_B:'机位 B'})[id] || id;
  const camNo = id => String(id).replace('cam_','');
  const camLabel = id => camNo(id)+' · '+camName(id);
  const datasetName = r => r?.dataset_name??r?.summary?.dataset?.name;
  const isDemo = r => r?.run_id==='phase1_2_demo' && datasetName(r)==='synthetic_campus_demo';
  const sites = new Map([
    ['scout_plaza_replay',['SCOUT_seq2_plaza_cam23_24','真实广场 · 双机位 · A0 基线']],
    ['scout_plaza_a3',['SCOUT_seq2_plaza_cam23_24','真实广场 · 双机位 · A3 几何']],
    ['scout_corridor_replay',['SCOUT_seq2_corridor_cam12_15','真实走廊 · 双机位']]
  ]);
  const realScene = r => {
    const site=sites.get(r?.run_id);
    return site&&datasetName(r)===site[0]?site[1]:'';
  };
  const schemeOf = r => {
    if((r?.association_scheme??r?.summary?.association_scheme)==='b101')return 'b101';
    if((r?.association_scheme??r?.summary?.association_scheme)==='b9s'||/^scout_(plaza|corridor)_b9s$/.test(r?.run_id||''))return 'b9s';
    if((r?.association_scheme??r?.summary?.association_scheme)==='b9'||/^scout_(plaza|corridor)_b9$/.test(r?.run_id||''))return 'b9';
    if((r?.association_scheme??r?.summary?.association_scheme)==='b8'||/^scout_(plaza|corridor)_b8$/.test(r?.run_id||''))return 'b8';
    if(/^campus_b7[sm]\.pt$/.test(r?.detector_model||r?.summary?.detector_model||''))return 'b7';
    if(r?.summary?.calibrated_cameras?.length||r?.calibrated_cameras?.length)return 'b6';
    const s=r?.association_scheme??r?.summary?.association_scheme;
    if(s==='a3'||s==='a0')return s;
    const geo=r?.geometry_enabled??r?.summary?.geometry_enabled;
    const gmode=r?.geometry_mode??r?.summary?.geometry_mode;
    return geo&&gmode==='soft_full'?'a3':(realScene(r)?'a0':'');
  };
  const schemeTag = r => schemeOf(r)==='b101'?'B10.1 双镜分析':schemeOf(r)==='b9s'?'B9-S 共享参数':schemeOf(r)==='b9'?'B9 跟踪与复核':schemeOf(r)==='b8'?'B8 身份连续性':schemeOf(r)==='b7'?'B7 微调':schemeOf(r)==='b6'?'B6 框校准':schemeOf(r)==='a3'?'A3 几何':schemeOf(r)==='a0'?'A0 基线':'';
  const plazaPair = rows => ({
    a0:rows.find(r=>r.run_id==='scout_plaza_replay'&&r.has_video&&r.blur_head&&r.camera_count===2)||null,
    a3:rows.find(r=>r.run_id==='scout_plaza_a3'&&r.has_video&&r.blur_head&&r.camera_count===2)||null
  });
  // Keep the clear, packaged sample. A bookmarked link to the old blurred copy
  // resolves to the same sample, without redirecting unrelated user-created runs.
  const leadReplay = r => r.run_id==='b101_new34_15s' && r.has_video && schemeOf(r)==='b101';
  const replayList = rows => {
    const demo=rows.find(r=>isDemo(r)&&r.has_video&&!r.blur_head);
    const old=rows.find(r=>r.run_id==='local_demo');
    const alias=demo&&(!old||(datasetName(old)==='synthetic_campus_demo'&&old.blur_head));
    const runs=alias?rows.filter(r=>r!==old):rows;
    const priority=r=>leadReplay(r)?-2:schemeOf(r)==='b101'?-1:realScene(r)&&r.has_video&&r.blur_head&&r.camera_count===2
      ?(r.run_id==='scout_plaza_replay'?0:r.run_id==='scout_plaza_a3'?1:2):r===demo?3:r.has_video?4:5;
    return {runs:[...runs].sort((a,b)=>priority(a)-priority(b)),alias:alias?demo.run_id:''};
  };
  const preferredReplay = runs => runs.find(leadReplay)||runs.find(r=>r.run_id==='b101_demo10'&&r.has_video&&schemeOf(r)==='b101')||runs.find(r=>schemeOf(r)==='b101'&&r.has_video)||runs.find(r=>r.run_id==='scout_plaza_b8'&&r.has_video&&r.blur_head)||runs.find(r=>r.run_id==='scout_plaza_b9'&&r.has_video&&r.blur_head)||runs.find(r=>r.has_video);
  const runNames = new Map([
    ['scout_plaza_b9s','真实广场 · B9-S 共享参数'],
    ['scout_corridor_b9s','真实走廊 · B9-S 共享参数'],
    ['scout_plaza_b9','真实广场 · B9 跟踪与复核'],
    ['scout_corridor_b9','真实走廊 · B9 跟踪与复核'],
    ['scout_plaza_b8','真实广场 · B8 跨镜预测'],
    ['scout_corridor_b8','真实走廊 · B8 候选待核'],
    ['scout_plaza_b7','真实广场 · B7 微调 + 空间约束'],
    ['scout_corridor_b7','真实走廊 · B7 微调'],
    ['scout_plaza_b6','真实广场 · B6 框校准'],
    ['scout_corridor_b6','真实走廊 · B6 框校准'],
    ['scout_3cam_b5','广场三机位'],
    ['scout_plaza_b5','广场双机位'],
    ['scout_corridor_b5','走廊双机位']
  ]);
  const b101Examples=new Map([['b101_demo10','双镜样片 10 秒'],['b101_class05','纯轨迹投影 5 秒'],['b101_cal36','标定双镜 36 秒'],['b101_new34_15s','3 / 4 号机位 15 秒'],['b101_relay1617','16 / 17 号机位接力 75 秒']]);
  const runName = r => schemeOf(r)==='b101'?'B10.1 · '+(b101Examples.get(r.run_id)||r.run_id):realScene(r)||(isDemo(r)?'合成演示':runNames.get(r.run_id)??r.run_id);
  const runLabel = r => runName(r)+(r.has_video?'':' · 仅统计');
  const scene = d => {
    if(schemeOf(d)==='b101')return 'B10.1 · '+(d.summary.settings.source==='sample'?'双镜样片':'双镜分析');
    if (schemeOf(d)==='b9s') return d.run_id==='scout_corridor_b9s'?'B9-S · 走廊待核':'B9-S · 模型预测';
    if (schemeOf(d)==='b9') return d.run_id==='scout_corridor_b9'?'B9 · 走廊待核':'B9 · 模型预测';
    if (schemeOf(d)==='b8') return d.run_id==='scout_corridor_b8'?'B8 · 走廊待核':'B8 · 模型预测';
    if (schemeOf(d)==='b7') return 'SCOUT · 实拍 · B7';
    if (schemeOf(d)==='b6') return 'SCOUT · 实拍 · B6';
    if(realScene(d)){
      if(d?.run_id==='scout_plaza_a3')return 'SCOUT · 实拍 · A3';
      if(d?.run_id==='scout_plaza_replay')return 'SCOUT · 实拍 · A0';
      return 'SCOUT · 实拍';
    }
    return (d?.summary?.dataset?.name || '').toLowerCase().includes('synthetic') ?
      '合成演示' : /^scout_.*_b5$/.test(d?.run_id) ? 'SCOUT · B5 历史' :
      /scout/i.test(d?.summary?.dataset?.name) ? 'SCOUT 实验' : '本地分析';
  };
  const tag = (s,kind='') => '<span class="tag '+kind+'">'+esc(s)+'</span>';
  const empty = (title,hint='',btn='') => '<div class="empty">'+icon('tip',25)+'<b>'+esc(title)+'</b><p>'+esc(hint)+'</p>'+btn+'</div>';
  const note = (msg,kind='') => '<div class="note '+kind+'">'+icon('tip',17)+'<span>'+esc(msg)+'</span></div>';
  const btn = (text,action,style='',ic='',attrs='') => '<button type="button" class="'+style+'" data-action="'+action+'" '+attrs+'>'+(ic?icon(ic,16):'')+esc(text)+'</button>';
  const table = (headers,rows,cls='') => '<div class="table-wrap"><table class="'+cls+'"><thead><tr>'+headers.map(h=>'<th scope="col">'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map((v,j)=>'<td data-col="'+esc(headers[j])+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  function metrics(items){
    return '<div class="metrics" id="kpi-grid">'+items.map(([title,num,sub,ic],i)=>
      '<div class="metric"><span class="tile tone'+(i%5)+'">'+icon(ic,21)+'</span><div><span>'+esc(title)+'</span><strong>'+esc(num)+'</strong>'+
      (sub?'<small>'+esc(sub)+'</small>':'')+'</div></div>').join('')+'</div>';
  }
  function alert(message='') {
    $('alert-banner').hidden=!message;
    $('alert-banner').innerHTML=esc(message)+btn('','dismiss','icon-btn','close','aria-label="关闭提示"');
  }
  async function api(url,options={}){
    const response=await fetch(url,{cache:'no-store',...options});
    if(!response.ok){
      const data=await response.json().catch(()=>({}));
      const msg=Array.isArray(data.detail)?'参数不符合要求，请检查输入。':data.detail;
      throw Error(msg||data.error||'请求失败，状态码 '+response.status);
    }
    return response.json();
  }
  function modal(title,html,wide=false){
    $('modal-title').textContent=title;
    $('modal').classList.toggle('wide',wide);
    $('modal-body').innerHTML=html;
    if(!$('modal').open)$('modal').showModal();
    $('modal-body').scrollTop=0;
  }
  const actions={}, renderers={};
  return {$,esc,icon,state,n,pct,pad,time,camName,camNo,camLabel,isDemo,realScene,schemeOf,schemeTag,plazaPair,replayList,preferredReplay,runName,runLabel,scene,tag,empty,note,btn,
    table,metrics,alert,api,modal,actions,renderers};
})();
