'use strict';
// Read-only v1.1.7 handover checks. Use Node + Playwright with Microsoft Edge.
// node scripts/check_handoff_ui.cjs 8015   (QA_ROOT optionally stores a summary)
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const port=Number(process.argv[2]||8015),out=process.env.QA_ROOT;
assert(Number.isInteger(port)&&port>0&&port<=65535);
const base='http://127.0.0.1:'+port,results={},errors=[],demo='phase1_2_demo';
if(out)fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,
   args:['--disable-background-networking','--disable-sync','--no-first-run']});
 try{
  const ctx=await browser.newContext({viewport:{width:1366,height:768},reducedMotion:'reduce',acceptDownloads:true});
  const p=await ctx.newPage();
  p.setDefaultTimeout(11500);
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url().slice(base.length)])});
  await ctx.route('**/*',r=>{
    const req=r.request(),u=new URL(req.url());
    if(u.origin===base&&['GET','HEAD'].includes(req.method()))return r.continue();
    errors.push('Unexpected network request '+req.method());return r.abort();
  });
  const get=async route=>{const res=await ctx.request.get(base+'/api/'+route);assert(res.ok());return res.json()};
  const tab=async id=>{await p.click('nav [data-tab="'+id+'"]');await p.waitForSelector('#tab-'+id)};
  const shot=async (id,sel)=>{};
  const frame=async(i)=>p.waitForSelector('#frame-cam_01[data-frame="'+i+'"] img');
  const csv=async (act,num,content)=>{
    const [download]=await Promise.all([p.waitForEvent('download'),p.click('[data-action="'+act+'"]')]);
    const body=fs.readFileSync(await download.path(),'utf8').replace(/^\uFEFF/,'').trim().split(/\r?\n/);
    assert.equal(body.length,num+1);assert(body.join('\n').includes(content));
    results[download.suggestedFilename()]=num;return body;
  };
  const runs=(await get('runs')).runs;
  assert(runs.some(x=>x.run_id===demo));
  await p.goto(base+'/?run='+demo+'&frame=30#sync');await frame(30);
  await shot('01-home');
  const checks=[];
  for(const width of [1366,390,320,1024]){
    await p.setViewportSize({width,height:width<600?812:768});
    for(const id of ['sync','matches','analytics','review','evidence','overview','export']){
      await tab(id);
      if(id==='sync')await frame(30);
      if(id==='analytics')await p.waitForSelector('#chart-note:text("有效观测点")');
      if(id==='overview')await p.waitForSelector('#cfg-select option:checked',{state:'attached'});
      const title=await p.innerText('#title');
      await p.click('#page-help');
      await p.waitForSelector('.page-notes');
      assert((await p.innerText('#modal-title')).includes(title));
      assert(await p.locator('.page-notes dd').count()>=5);
      const overflow=await p.evaluate(()=>{
        const modal=document.querySelector('#modal'),body=document.querySelector('#modal-body');
        return Math.max(modal.getBoundingClientRect().right-innerWidth,body.scrollWidth-body.clientWidth,
          document.documentElement.scrollWidth-innerWidth);
      });
      assert(overflow<2,id+' '+width+' overflow '+overflow);
      if(id==='sync'&&width===1366)await shot('02-help','#modal');
      await p.keyboard.press('Escape');await p.waitForSelector('#modal',{state:'hidden'});
      checks.push([id,width]);
    }
  }
  results.help=checks.length;
  await p.setViewportSize({width:1366,height:768});
  await tab('sync');await frame(30);
  await p.keyboard.press('Shift+/');await p.waitForSelector('.page-notes');
  await p.click('.page-notes [data-action=guide]');assert(await p.isVisible('.guide-list [data-tab=overview]'));
  await p.keyboard.press('Escape');
  await p.click('[data-mode=local]');await frame(30);
  await p.waitForFunction(()=>document.querySelector('[data-mode=local]').getAttribute('aria-pressed')==='true');
  await shot('03-local','#player');await p.click('[data-mode=global]');await frame(30);
  await p.click('#count-cam_01');await p.waitForSelector('#modal [data-person="Anon-001"]');
  await shot('04-person','#modal');await p.click('#modal [data-person="Anon-001"]');
  await p.waitForSelector('#follow-session[data-person="Anon-001"]');
  await p.click('#play-toggle-btn');await p.waitForFunction(()=>!window.Campus.state.playing);
  await p.click('[data-action=followRestart]');await p.click('#play-toggle-btn');await p.waitForFunction(()=>!window.Campus.state.playing);
  for(let j=0;j<6;j++)await p.click('#step-prev-btn');
  await frame(6);assert.equal(await p.getAttribute('#follow-session','data-person'),'Anon-001');
  await shot('05-follow','#player');
  await p.click('[data-action=followLeave]');
  await p.click('.linkline [data-action=pair]');
  await p.waitForSelector('#pair-story');await p.waitForFunction(()=>[...document.querySelectorAll('#pair-story img')].length===2&&[...document.querySelectorAll('#pair-story img')].every(x=>x.naturalWidth));
  await shot('06-pair','#modal');
  await p.click('[data-action=storyTime][data-value=edge]');
  const stamps=await p.locator('.story-camera').evaluateAll(list=>list.map(n=>+n.dataset.frame));
  assert.deepEqual(stamps,[50,66]);
  await p.click('[data-action=storyZoom]');
  await p.click('[data-action=storyPhase][data-value="1"]');
  assert((await p.innerText('#story-body')).includes('没有需要拼接'));
  await p.keyboard.press('Escape');
  results.demo={stamps,edgeGapSec:1.6,followBoundary:true};
  await tab('matches');
  await p.waitForSelector('.stills img');
  await p.waitForFunction(()=>[...document.querySelectorAll('.stills img')].every(x=>x.naturalWidth));
  await shot('07-match','#tab-matches .card:first-child');
  await p.fill('#match-search','T1');
  assert.equal(await p.locator('.association').count(),1);
  assert.equal(await p.locator('#identities-table-wrap tbody tr').count(),2);
  await p.selectOption('#id-filter-switch','single');
  assert.equal(await p.locator('#identities-table-wrap tbody tr').count(),1);
  assert.equal(await p.locator('.association').count(),1);
  await p.fill('#match-search','cam_01:T1');assert.equal(await p.locator('.association').count(),1);
  await p.fill('#match-search','');await p.click('#matrix-card summary');
  await p.waitForSelector('#similarity-matrix-wrap .empty');
  await p.click('#identities-table-wrap tr:has-text("Anon-004") [data-action=toTrack]');
  await p.waitForSelector('#chart-note:text("有效观测点")');
  assert.equal(await p.inputValue('#traj-anon-select'),'Anon-004');
  await p.selectOption('#traj-cam-select','cam_02');await p.waitForSelector('.missing-id');
  assert.equal(await p.inputValue('#traj-anon-select'),'Anon-004');
  assert((await p.innerText('#chart-note')).includes('0 段轨迹'));
  assert.equal(await p.locator('#traj-extra button').count(),0);
  await p.selectOption('#traj-cam-select','cam_01');await p.waitForSelector('#traj-extra button');
  assert.equal(await p.inputValue('#traj-anon-select'),'Anon-004');
  await p.selectOption('#traj-cam-select','cam_02');await p.waitForSelector('.missing-id');
  await p.click('#traj-legend button');assert.equal(await p.inputValue('#traj-anon-select'),'ALL');
  await p.selectOption('#traj-cam-select','cam_01');await p.waitForSelector('#chart-note:text("有效观测点")');
  await shot('08-analytics','#tab-analytics > section:first-child');
  for(const b of await p.locator('#source-charts button').all()){
    await b.click();await p.waitForSelector('#modal img');await p.waitForFunction(()=>!!document.querySelector('#modal img')?.naturalWidth);
    await p.keyboard.press('Escape');
  }
  await p.uncheck('#traj-roi-toggle');await p.check('#traj-roi-toggle');
  await p.selectOption('#traj-anon-select','Anon-001');await p.waitForSelector('#traj-extra button');
  await p.click('#traj-extra button');await frame(6);
  results.sceneFilters=true;

  await tab('review');await p.waitForSelector('#cases tbody');
  await shot('09-scores','#tab-review .score-card');await shot('10-methods','.methods');
  await p.fill('#case-search','35');
  assert((await p.innerText('#cases')).includes('正确关联'));
  await p.click('#cases [data-num="35"]');
  await p.waitForSelector('.case-side');assert((await p.innerText('.case-side')).includes('复核后改为同一人'));
  await p.keyboard.press('Escape');await p.click('[data-kind="reviewed"]');
  assert.equal(await p.locator('#cases tbody tr').count(),6);
  await csv('casesCsv',52,'"35"');
  await csv('scoresCsv',6,'72.34%');
  await p.click('[data-version=first]');await p.waitForSelector('#cases tbody');
  await csv('scoresCsv',6,'69.57%');
  await p.click('[data-version=final]');await p.waitForSelector('#cases tbody');
  await tab('evidence');await shot('11-bench','#tab-evidence');
  await csv('benchCsv',3,'58.68%');
  await tab('overview');await p.waitForSelector('#submit-task-btn:enabled');
  await p.fill('#run-name-input','demo_check_01');
  await shot('12-task','#tab-overview .work');
  for(const name of ['phase1_2_DEMO','CON','ab..c','a.','示例','_bad','']){
    await p.fill('#run-name-input',name);
    assert(await p.isDisabled('#submit-task-btn'));assert(await p.isVisible('#task-name-reason'));
  }
  await p.click('[data-action=suggest]');assert(await p.isEnabled('#submit-task-btn'));
  await p.fill('#max-frames-input','-1');assert(await p.isDisabled('#submit-task-btn'));
  await p.fill('#max-frames-input','40');await p.waitForSelector('#submit-task-btn:enabled');
  await p.selectOption('#pooling-select','mean');await p.fill('#sim-thresh-input','0.72');
  await p.check('#flip-tta-input');await p.uncheck('#save-video-input');
  await p.check('#retain-crops-input');await p.uncheck('#blur-head-input');
  const plan=await p.innerText('#plan');
  for(const s of ['平均池化','40 帧','翻转增强','0.72','保留裁剪','未模糊头部'])assert(plan.includes(s),s);
  assert(!plan.includes('回放视频'));assert((await p.innerText('#privacy-note')).includes('不保存视频'));
  await p.fill('#max-frames-input','');await p.waitForSelector('#submit-task-btn:enabled');
  const inputResults=await get('configs');
  for(const cfg of inputResults.configs){
    await p.selectOption('#cfg-select',cfg.filename);
    assert.equal(await p.isEnabled('#submit-task-btn'),cfg.available,'check input '+cfg.filename);
  }
  results.taskInputs=inputResults.configs.length;
  await p.click('[data-action=listHistory]');await p.waitForSelector('#history [data-id="scout_3cam_b5"]');
  await p.click('#history [data-id="scout_3cam_b5"]');await p.waitForSelector('#tab-analytics');
  assert.equal(await p.inputValue('#run-select'),'scout_3cam_b5');
  await tab('sync');await p.waitForSelector('.no-media');
  assert.equal(await p.locator('.linkline').count(),3);
  assert((await p.innerText('.path-title')).includes('前 3 / 37 条'));
  assert.equal(await p.locator('[data-action=showStory]').count(),0);
  await tab('matches');await p.click('#matrix-card summary');
  await p.waitForSelector('#similarity-matrix-wrap .matrix');
  assert.equal(await p.locator('#similarity-matrix-wrap tbody tr').count(),105);
  await p.click('.association [data-action=toTrack]');await p.waitForSelector('#tab-analytics');
  assert.notEqual(await p.inputValue('#traj-anon-select'),'ALL');
  await tab('export');
  assert((await p.innerText('#privacy-panel')).includes('仅统计'));
  await p.selectOption('#run-select',demo);await p.waitForSelector('#export-id[data-run="'+demo+'"]');
  await shot('13-export','#tab-export');
  const data=await get('runs/'+demo);
  for(const items of Object.values(data.downloads))for(const item of items){
    const link=p.locator('a.file[href="'+item.url+'"]');assert.equal(await link.count(),1);
    const res=await ctx.request.get(base+item.url);assert(res.ok()&&(await res.body()).length>0);
  }
  const [zip]=await Promise.all([p.waitForEvent('download'),p.click('#zip-download-btn')]);
  assert.equal(fs.readFileSync(await zip.path()).subarray(0,2).toString(),'PK');
  results.export={files:await p.locator('a.file').count(),zip:zip.suggestedFilename()};
  await p.click('#privacy-panel [data-tab=evidence]');await p.waitForSelector('#tab-evidence');
  await tab('export');await p.click('#privacy-panel [data-tab=review]');await p.waitForSelector('#tab-review');
  await tab('sync');
  if(runs.some(r=>r.run_id==='scout_plaza_replay'&&r.has_video)){
    await p.selectOption('#run-select','scout_plaza_replay');
    await p.waitForSelector('#frame-cam_23 img');
    const d=await get('runs/scout_plaza_replay');
    assert((await p.innerText('.path-title')).includes('前 3 / '+d.links.length+' 条'));
    await tab('matches');await p.fill('#match-search','T1');
    const keys=d.identities.filter(g=>g.tracklet_keys.some(k=>k.endsWith(':T1')));
    const found=await p.locator('#identities-table-wrap tbody tr').count();
    assert.equal(found,keys.length);results.exactT1=found;
  }
  const audit=[];
  for(const row of runs.filter(r=>[demo,'scout_3cam_b5','scout_plaza_b5','scout_corridor_b5','scout_plaza_replay','scout_corridor_replay'].includes(r.run_id))){
    if(await p.inputValue('#run-select')!==row.run_id)await p.selectOption('#run-select',row.run_id);
    await p.waitForFunction(id=>window.Campus.valid()&&window.Campus.state.selected===id,row.run_id);
    const report=await p.evaluate(()=>{
      const C=window.Campus,d=C.state.detail,R=C.replay;
      let unmatched=0,intervals=0,combined=0,nonOverlap=0;
      for(const pair of d.links){
        const times=[];
        for(const side of ['src','dst']){
          const key=pair[side+'_key'],cam=pair[side+'_cam'],info=R.intervalStats(d,key);
          const parts=d.trajectories[cam].filter(t=>t.anon_id===pair.anon_id);
          const keys=R.sourceKeys(d,key);
          if(parts.length>1)combined++;
          if(keys.length!==parts.length||!parts.every(t=>keys.includes(t.tracklet_key)))unmatched++;
          if(Math.abs(info.first-Math.min(...parts.map(t=>t.start_time_sec)))>.002||
             Math.abs(info.last-Math.max(...parts.map(t=>t.end_time_sec)))>.002)unmatched++;
          times.push(info);intervals++;
        }
        if(!pair.overlap){
          nonOverlap++;
          if(Math.abs(times[1].first-times[0].last-pair.dt_sec)>.002)unmatched++;
        }
      }
      return {run:d.run_id,intervals,combined,nonOverlap,unmatched};
    });
    audit.push(report);assert.equal(report.unmatched,0,JSON.stringify(report));
  }
  results.intervalAudit=audit;
  await p.selectOption('#run-select','scout_corridor_b5');
  await p.waitForFunction(()=>window.Campus.valid()&&window.Campus.state.selected==='scout_corridor_b5');
  await tab('matches');await p.fill('#match-search','T51');
  const card=await p.innerText('.association:has-text("Anon-044")');
  assert(card.includes('T38 + T51')&&card.includes('01:07.3')&&card.includes('10.305'),card);
  assert.equal(await p.locator('.association [data-action=pair]').count(),0);
  assert.deepEqual(errors,[]);
  if(out)fs.writeFileSync(path.join(out,'handoff.json'),JSON.stringify(results,null,2));
  console.log('HANDOFF PASS',JSON.stringify(results));
 } finally{await browser.close()}
})().catch(e=>{console.error(e,errors);process.exitCode=1});
