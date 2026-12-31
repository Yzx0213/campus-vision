'use strict';
(() => {
  const C=window.Campus,{$,n,tag,icon,esc,table,api,renderers}=C;
  const reference=(key,text)=>`<a href="/b101/reference/${key}" target="_blank" rel="noopener">${esc(text)} ↗</a>`;
  const ratio=(k,t)=>n(k*100/t,2)+'%';
  const samples=[
    ['主测试',209,159,161,161.4],['补充测试',237,142,149,145.4],
    ['远景增强 · 八路',345,271,275,274.2],['20 / 21 · 新时段',49,29,31,30.8]
  ];
  const blocks=[
    ['首选命中率',291,345,'可检索的双向查询','link'],['前五命中率',329,345,'相同候选库','layers'],
    ['全流程找回',120,496,'共同出现人次，至少一向命中','track'],['双向均命中',113,496,'共同出现人次','cam']
  ];
  function metrics(){
    return C.metrics(blocks.map(([title,k,t,explain,ico])=>[title,ratio(k,t),k+' / '+t+' · '+explain,ico]));
  }
  async function audit(){
    const root=$('b-audit-load');
    try{
      const {cases,directions,batch}=await api('/static/b101-audit.json');
      if(!root.isConnected)return;
      const data=cases.slice(1),rows=directions.slice(1);
      const count=(a,i,v)=>a.filter(r=>r[i]===v).length;
      const votes=['同一人','不同人','证据不足'].map(x=>count(data,2,x));
      const changed=rows.filter(r=>r[2]!==r[4]);
      const good=count(changed,6,'改善'),bad=count(changed,6,'退步'),uncertain=count(changed,6,'无法比较');
      const clear=changed.length-uncertain;
      root.innerHTML=`<div class="b-audit-grid"><div>
          <div class="row between"><h3>${data.length} 对人工判断</h3><small class="dim">各 31 题，分段评审</small></div>
          <div class="b-auditbar">${votes.map((v,i)=>`<i style="width:${100*v/data.length}%"></i>`).join('')}</div>
          <div class="b-auditkey">${votes.map((num,i)=>`<span><i></i>${['同一人','不同人','证据不足'][i]} <b>${num}</b></span>`).join('')}</div>
          <p class="dim">两人分别判断第 1–31 和 32–62 题，没有重复评审。相同配对只投一次票。</p></div>
        <div><h3>${rows.length} 次定向查询 · ${changed.length} 次更换首选，${rows.length-changed.length} 次对照</h3>
          <div class="b-facts">${[['改善',good],['变差',bad],['判断不变',clear-good-bad],['无法比较',uncertain]].map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')}</div>
          <p class="dim">有 ${clear} 次可比较。3 次改善的前后候选都由不同评审人判断。对照 SCOUT，1 次支持改善，1 次前后均错，1 次映射不足。</p></div></div>
        <div class="row between b-auditbar-tools"><div class="row">
          <select id="b-audit-scope" aria-label="选择盲审内容">
            <option value="improved">3 次人工判断改善</option><option value="changes">20 次更换首选</option><option value="queries">全部 44 次查询</option>
            <option value="cases">全部 62 对判断</option><option value="check">与 SCOUT 映射不一致</option><option value="unclear">证据不足的配对</option>
          </select><span class="dim" id="b-audit-total"></span></div>
          <a class="file-link" href="/static/b101-votes.csv" download="audit_${esc(batch)}_62.csv">${icon('down',15)} 下载 62 题原始判断</a></div>
        <div id="b-audit-grid"></div>
        <p class="dim">这是对特定候选的定向盲审，不能外推整体准确率。SCOUT 列按 30% 轨迹映射支持度核对。逐对表也列出 50% 时的结果。评测批次 ${esc(batch)}。</p>`;
      const draw=()=>{
        const mode=$('b-audit-scope').value,isCase=['cases','check','unclear'].includes(mode);
        let header,body;
        if(isCase){
          header=cases[0];body=data.filter(r=>mode==='cases'||(mode==='check'?r[5]==='待核对':r[2]==='证据不足')).map(r=>r.map(esc));
        }else{
          header=['实验','原配对 / 判断','新配对 / 判断','人工变化','SCOUT 变化','评审人'];
          body=(mode==='queries'?rows:changed.filter(r=>mode==='changes'||r[6]==='改善')).map(r=>[
            (r[0]==='distance'?'远景':'时段复查')+' '+esc(r[1]),esc(r[2]+' · '+r[3]),esc(r[4]+' · '+r[5]),
            tag(r[6],r[6]==='改善'?'good':''),esc(r[9]),r[10]==='跨文件'?'不同人':'同一人'
          ]);
        }
        $('b-audit-total').textContent=body.length+' 条';
        $('b-audit-grid').innerHTML=table(header,body);
      };
      $('b-audit-scope').onchange=draw;draw();
    }catch(e){if(root.isConnected)root.textContent='盲审数据读取失败。'+e.message}
  }
  renderers.b101=()=>{
    $('content').innerHTML=`<div class="stack" id="b-lab">
      <div class="section-head"><div class="row"><h2>SCOUT 新机位评测</h2>${tag('序列 1 · 八路','good')}<small class="dim">远景增强 · 无标定学习权重</small></div>
        <div class="row"><a href="/?run=b101_demo10#sync" class="b-inline">${icon('screen',16)} 查看样片</a><button class="primary" data-tab="overview">${icon('plus',16)} 分析新视频</button></div></div>
      ${metrics()}
      <section class="card b-study"><div class="section-head"><h2>步态能改对多少次首选？</h2>${reference('gait#extension-186','逐例看步态纠错')}</div>
        <p>8 路视频分组做双镜评测。使用固定规则时，加入步态后多命中 4 次。改用学习得到的权重后，加入步态前后均命中 291 / 345。新任务默认并列展示两种排序，可在高级设置中选择“尝试调整排序”。</p>
        <div class="b-study-grid"><div class="b-bars">${samples.map(([key,total,base,motion,shuffle])=>`<div class="b-bar-row">
          <div><b>${key}</b><small>+${n((motion-base)*100/total,2)} 个百分点</small></div>
          <div>${[base,motion].map(k=>`<div class="b-trackbar"><i style="width:${ratio(k,total)}"></i><span>${k}/${total}　${ratio(k,total)}</span></div>`).join('')}</div></div>`).join('')}
          <div class="b-keys"><span>固定规则</span><span>加入有序步态</span></div></div>
          <div class="b-interpret"><h3>怎样读这些数字</h3>
            <p>首选和前五命中率只统计另一机位有同人轨迹的查询。全流程找回以共同出现人次为分母，也计入检测漏失和跟踪中断。</p>
            <p>同一组八路视频有 496 个共同出现人次。远景增强后有 128 人次进入可检索范围，其中 120 人次至少一个方向命中。</p>
            <p>20 / 21 号机位的有序步态命中 31 次，五次打乱顺序后平均 30.8 次。现有证据还不能把改善全部归因于行走节律。</p>
          </div></div>
        <div class="b-refs">${reference('validation','跨镜检索与步态')+reference('transfer','新机位与训练')+reference('detection','远景检测与全流程')+reference('experiments','实验记录')}</div></section>
      <section class="card b-study" id="b-audit"><div class="section-head"><div class="row"><h2>步态候选盲审</h2>${tag('62 题 · 已完成','good')}</div><button class="plain" data-tab="review">历史广场 52 题 ${icon('right',16)}</button></div>
        <div id="b-audit-load">读取盲审表…</div>
      </section>
      <section class="card b-study" id="b-relay-study">
        <div class="section-head"><h2>两路先后拍到同一人时，能找到吗？</h2>
          ${C.state.runs.some(r=>r.run_id==='b101_relay1617'&&r.has_video)?'<button class="plain" data-action="demoRelay">看接力案例 '+icon('right',16)+'</button>':''}</div>
        <p>另取 13 / 14、16 / 17 号机位的扩展实验，按标注筛出 77 个严格先后出现的人次。标准检测下，仅 3 人次在两侧都留下可检索的同人轨迹。从先出现的一侧查找，首选命中 1 人次。</p>
        <p>接力案例展示这次命中。自动排序已选对，步态对照未改变首选。两段轨迹间隔 3.2 秒，标注间隔仅 0.5 秒。漏检或跟踪中断会扩大间隔，不能据此估算步行时间。</p>
        <small class="dim">事后核验按框交并比至少 0.5、轨迹支持度至少 30% 映射。此组单独统计，不能用上方 345 次查询的首选命中率代表接力效果。</small>
      </section>
      <p class="dim">本页展示封存评测，切换任务不会改变这些数字。请在当前任务的“跨镜关联与纠错”中核对配对，在“结果导出”中下载人工判断。</p>
    </div>`;
    audit();
  };
})();
