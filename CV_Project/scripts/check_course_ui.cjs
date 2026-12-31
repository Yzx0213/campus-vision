'use strict';
/*
 * Optional read-only browser smoke test. Run with a local course service and
 * Node.js + Playwright + Microsoft Edge. The app itself does not need Node.
 * Windows: node scripts/check_course_ui.cjs 8019
 * With QA_ROOT set, also write selected screenshots and the JSON result there.
 */
const {chromium}=require('playwright'), fs=require('fs'), path=require('path'), assert=require('node:assert/strict');
const port=Number(process.argv[2]||process.env.COURSE_TEST_PORT||8019);
assert(Number.isInteger(port)&&port>0&&port<65536,'Invalid port');
const base='http://127.0.0.1:'+port,root=process.env.QA_ROOT;
if(root)fs.mkdirSync(root,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'msedge',chromiumSandbox:true,headless:true,
   args:['--disable-background-networking','--disable-sync','--no-first-run']});
 try{
  const ctx=await browser.newContext({viewport:{width:1366,height:768},reducedMotion:'reduce'});
  const p=await ctx.newPage(),errors=[],results={};
  p.setDefaultTimeout(12000);
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url().slice(base.length)])});
  await ctx.route('**/*',r=>{
    const req=r.request();
    if(req.url().startsWith(base+'/')&&['GET','HEAD'].includes(req.method()))return r.continue();
    errors.push('Blocked '+req.method()+' request outside test scope');return r.abort();
  });
  const mark=(name,value)=>{
    results[name]=value;
    if(root)fs.writeFileSync(path.join(root,'交互与布局复测.json'),JSON.stringify({results,errors},null,2));
  };
  const shot=async name=>{
    if(!root)return;
    await p.mouse.move(0,0);
    await p.screenshot({path:path.join(root,name+'.png'),animations:'disabled'});
  };
  const tab=key=>p.click('nav [data-tab="'+key+'"]');
  const frame=f=>p.waitForFunction(f=>{
    const screens=Array.from(document.querySelectorAll('.camera .screen'));
    return screens.length===2&&screens.every(node=>node.dataset.frame===String(f)&&node.querySelector('img')?.naturalWidth>0);
  },f);
  const open=async key=>{
    await p.keyboard.press('Control+k');await p.waitForSelector('#quick-search');
    await p.fill('#quick-search',key);
    await p.keyboard.press('Enter');await p.waitForSelector('#quick-search',{state:'hidden'});
  };
  const get=async url=>{const r=await ctx.request.get(base+url);assert.equal(r.status(),200);return r.json()};
  await p.goto(base+'/#sync');
  await p.waitForSelector('.camera img,.no-media');
  const runs=(await get('/api/runs')).runs;
  const plaza=runs.find(r=>r.run_id==='scout_plaza_replay'&&r.dataset_name==='SCOUT_seq2_plaza_cam23_24'
    &&r.camera_count===2&&r.has_video&&r.blur_head);
  const corridor=runs.find(r=>r.run_id==='scout_corridor_replay'&&r.dataset_name==='SCOUT_seq2_corridor_cam12_15'
    &&r.camera_count===2&&r.has_video&&r.blur_head);
  const demo=runs.find(r=>r.run_id==='phase1_2_demo'&&r.has_video&&!r.blur_head);
  assert(demo,'需要保留随包的清晰合成演示视频');
  const options=await p.locator('#run-select option').allTextContents();
  assert.equal(options.filter(x=>x==='合成演示').length,1);
  assert(!options.some(x=>x.includes('本机版')||x.includes('原包版')));
  const landing=plaza||corridor||demo;
  assert.equal(await p.inputValue('#run-select'),landing.run_id);
  assert.equal(new URL(p.url()).searchParams.get('run'),landing.run_id);
  for(const [job,label,cams] of [[plaza,'真实广场 · 双机位 · A0 基线',['23','24']],[corridor,'真实走廊 · 双机位',['12','15']]]){
    if(!job)continue;
    if(await p.inputValue('#run-select')!==job.run_id)await p.selectOption('#run-select',job.run_id);
    await frame(0);
    assert.equal(await p.innerText('#run-select option:checked'),label);
    assert.equal(await p.innerText('#dataset-badge'),job===plaza?'SCOUT · 实拍 · A0':'SCOUT · 实拍');
    assert.equal(await p.locator(cams.map(id=>'#frame-cam_'+id+' img').join(',')).count(),2);
  }
  mark('默认回放',{selected:landing.run_id,plaza:!!plaza,corridor:!!corridor,options});
  // A bookmarked last visible frame must survive reload and allow single stepping.
  await p.goto(base+'/?run=phase1_2_demo&frame=50#sync');
  await frame(50);
  await p.keyboard.press('ArrowRight');await frame(51);
  await p.keyboard.press('ArrowLeft');await frame(50);
  await p.reload();await frame(50);
  if(landing!==demo){
    await p.selectOption('#run-select',landing.run_id);await frame(0);
    assert(!new URL(p.url()).searchParams.has('frame'));
  }
  await p.goto(base+'/?run=phase1_2_demo&frame=99999#sync');
  await frame(30);
  assert(!new URL(p.url()).searchParams.has('frame'));
  mark('轨迹定位与离场逐帧查看','通过');
  await p.goto(base+'/?run=local_demo#sync');
  await frame(30);
  assert.equal(await p.inputValue('#run-select'),demo.run_id);
  assert.equal(await p.innerText('#run-select option:checked'),'合成演示');
  assert(!await p.isVisible('#alert-banner'));
  assert.equal(new URL(p.url()).searchParams.get('run'),demo.run_id);
  await p.reload();await frame(30);
  assert.equal(await p.inputValue('#run-select'),demo.run_id);
  const d=await get('/api/runs/'+demo.run_id);
  const screen=await p.locator('.camera .screen').first().boundingBox(),line=await p.locator('.linkline').last().boundingBox();
  assert(line.y+line.height<=768,'1366 × 768 未完整显示演示关联');
  mark('课堂首屏',{demo:demo.run_id,frame:30,cameraWidth:screen.width,linksBottom:line.y+line.height});
  await shot('01_首屏');
  const slider=p.locator('#timeline-slider');
  await slider.hover();await p.waitForSelector('#hover-clock:not([hidden])');
  const hover=await p.innerText('#hover-clock');
  assert(hover.includes('广场')&&hover.includes('步道')&&hover.includes('人'));
  await p.mouse.move(0,0);
  const starts=[];
  for(let i=0;i<Math.min(3,d.links.length);i++){
    const l=d.links[i];
    for(const [j,key] of ['src','dst'].entries()){
      const el=p.locator('.linkline').nth(i).locator('.interval').nth(j);
      const f=l[key+'_start_frame'];
      assert.equal(await el.getAttribute('data-f'),String(f));
      assert.equal(await el.getAttribute('data-cam'),l[key+'_cam']);
      await el.click();await frame(f);starts.push(f);
    }
  }
  mark('轨迹定位',{starts,hover});
  await slider.fill('30');await frame(30);
  await p.click('#rail-toggle');assert.equal(await p.getAttribute('#rail-toggle','aria-expanded'),'false');
  await p.click('.theme');
  assert.equal(await p.getAttribute('html','data-theme'),'dark');
  await p.reload();await frame(30);
  assert.equal(await p.getAttribute('html','data-theme'),'dark');
  assert.equal(await p.getAttribute('#rail-toggle','aria-expanded'),'false');
  await shot('02_折叠深色');
  await p.click('#rail-toggle');await shot('03_深色回放');
  await p.click('.theme');await p.keyboard.press('f');await p.waitForSelector('html.cinema #focus-btn');
  assert(!await p.isVisible('.rail'));await shot('04_专注回放');
  await p.click('[data-mode=local]');await frame(30);
  assert.equal(await p.getAttribute('#focus-btn','aria-pressed'),'true');
  await p.keyboard.press('Escape');assert(await p.isVisible('.rail'));
  await p.click('[data-mode=global]');await frame(30);
  await p.click('#focus-btn');await p.click('#focus-btn');assert(await p.isVisible('.rail'));
  await p.keyboard.press('Control+k');await p.waitForSelector('#quick-search');await shot('05_快速跳转');
  await p.fill('#quick-search','不存在的项目');assert.equal(await p.locator('#quick-result button').count(),0);
  await p.fill('#quick-search','');await p.keyboard.press('ArrowDown');await p.keyboard.press('Enter');
  await p.waitForSelector('#tab-matches');
  if(d.privacy_status.blur_head||d.run_id==='phase1_2_demo'){
    await p.waitForFunction(()=>document.querySelector('.stills img')?.naturalWidth>0);
    await p.locator('.stills').first().click();
    await p.waitForFunction(()=>document.querySelectorAll('#modal img').length===2&&[...document.querySelectorAll('#modal img')].every(im=>im.naturalWidth>0));
    assert.equal(await p.locator('#modal .track-point').count(),2);await shot('06_配对定位');
    await p.click('#modal-close');
  }
  await open('课堂演示指引');await p.waitForSelector('.guide-list');
  await p.click('.guide-list [data-tab=analytics]');await p.waitForSelector('#chart-note:not(:empty)');
  assert.equal(await p.locator('#camera-stats tbody tr').count(),Object.keys(d.cameras).length);
  await p.focus('#trend');await p.keyboard.press('End');await p.keyboard.press('Enter');
  await frame(d.cameras.cam_01.processed_frames-1);
  const stat=runs.find(r=>!r.has_video&&r.run_id==='scout_plaza_b5');
  if(stat){
    await open(stat.run_id);await p.waitForSelector('#chart-note:not(:empty)');
    assert.equal(await p.inputValue('#run-select'),stat.run_id);
    await tab('sync');await p.waitForSelector('.no-media');await p.keyboard.press('f');
    assert(!await p.isVisible('#focus-btn'));assert(!await p.isVisible('.cinema'));
    if(plaza||corridor){
      await p.click('[data-action=demo]');await frame(0);
      assert.equal(await p.inputValue('#run-select'),landing.run_id);
    }
    await open('合成演示');await frame(30);
    if(plaza){
      await open('真实广场');await frame(0);
      assert.equal(await p.inputValue('#run-select'),plaza.run_id);
      await open(demo.run_id);await frame(30);
    }
    if(corridor){
      await open('真实走廊');await frame(0);
      assert.equal(await p.inputValue('#run-select'),corridor.run_id);
      await open(demo.run_id);await frame(30);
    }
  }
  mark('交互',{theme:'dark → light',fold:'persisted',cinema:'F / Esc / button / switch mode',search:'page / guide / task',keyboardChart:'End / Enter'});
  await tab('overview');await p.waitForSelector('#submit-task-btn:enabled');
  await p.fill('#max-frames-input','22');await p.uncheck('#save-video-input');
  await p.waitForSelector('#submit-task-btn:enabled');
  const plan=await p.innerText('#plan');
  assert(plan.includes('22 帧')&&!plan.includes('回放视频'));
  await p.check('#save-video-input');assert((await p.innerText('#plan')).includes('回放视频'));
  if(await p.isVisible('.waiting'))await p.click('.waiting [data-action=historyJump]');
  mark('表单','22 帧限制和保存视频联动，本检查不提交任务');
  await tab('review');await p.waitForSelector('.scores-table');
  const human={};
  for(const version of ['first','final']){
    await p.click('[data-version="'+version+'"]');await p.waitForSelector('.scores-table');
    const ref=await get('/api/course/review?version='+version);
    assert.equal(ref.cases.length,52);
    for(const row of ref.scores){
      await p.click('button[data-method="'+row.method+'"]');
      assert.deepEqual(await p.locator('#scores strong').allTextContents(),[row.p,row.r,row.f].map(v=>(100*v).toFixed(2)+'%'));
      assert.equal(await p.locator('#cases tbody tr').count(),row.fp+row.fn);
    }
    human[version]={cases:ref.cases.length,methods:ref.scores.length,A3:await p.locator('#scores strong').allTextContents()};
    if(version==='final'){
      for(const num of [10,32,35,13,41,47])assert.equal(ref.cases.find(c=>c.num===num).same,[10,32,35].includes(num));
      await p.click('#case-filter [data-kind=all]');assert.equal(await p.locator('#cases tbody tr').count(),52);
      await p.click('#cases [data-num="35"]');await p.waitForFunction(()=>document.querySelector('.case-visual img')?.naturalWidth>0);
      assert.equal(await p.locator('.case-side dd').first().innerText(),'同一人');await p.keyboard.press('Escape');
      await p.click('#cases [data-num="1"]');
      for(const c of ref.cases){
        await p.waitForFunction(id=>{
          const im=document.querySelector('.case-visual img');
          return im?.src.endsWith(id)&&im.naturalWidth>0;
        },c.id);
        assert((await p.innerText('#modal-title')).includes('第 '+c.num+' 题'));
        assert.equal(await p.locator('.case-side dd').first().innerText(),c.same?'同一人':'不同人');
        if(c.num<ref.cases.length)await p.click('[data-action=nextCase]');
      }
      await p.keyboard.press('Escape');
      human[version].imagesChecked=ref.cases.length;
    }
  }
  mark('人工判断',human);
  const ids={sync:'.camera img',matches:'.association',analytics:'#chart-note:not(:empty)',review:'.scores-table',evidence:'.benchmarks',overview:'#task-form',export:'#zip-download-btn'};
  await tab('sync');await p.evaluate(()=>localStorage.removeItem('cv11.fold'));await p.reload();await frame(30);
  const sizes=[[1366,768],[390,844],[360,800],[320,700],[480,920],[768,1024],[1024,768],[1280,720],[1440,900],[1920,1080]];
  const checks=[];
  for(const theme of ['light','dark']){
    if(theme==='dark')await p.click('.theme');
    for(const [width,height] of sizes){
      await p.setViewportSize({width,height});
      for(const [id,sel] of Object.entries(ids)){
        await tab(id);await p.waitForSelector(sel);
        if(id==='sync')await frame(30);
        if(id==='overview')await p.waitForSelector('#submit-task-btn:enabled');
        if(id==='matches'&&d.privacy_status.blur_head)await p.waitForFunction(()=>document.querySelector('.stills img')?.naturalWidth>0);
        const stats=await p.evaluate(()=>{
          const rect=e=>e.getBoundingClientRect();
          const hidden=e=>!e.offsetWidth||!e.offsetHeight;
          const nav=[...document.querySelectorAll('nav button')];
          const mismatch=nav.filter(node=>{
            if(hidden(node))return true;
            const a=rect(node),parts=[...node.querySelectorAll('span,svg')].filter(e=>!hidden(e));
            return parts.some(child=>rect(child).bottom>a.bottom+1||rect(child).left<a.left-1||rect(child).right>a.right+1);
          });
          const covers=[...document.querySelectorAll('.controls button,.toolbar button,.heading button,.linkline button,.controls select')].filter(e=>{
            if(hidden(e))return false;
            const r=rect(e);return r.right>innerWidth+1||r.x<0;
          });
          return {overflow:document.documentElement.scrollWidth-innerWidth,nav:mismatch.length,controls:covers.length,current:document.querySelectorAll('nav [aria-current]').length,theme:document.documentElement.dataset.theme};
        });
        checks.push({id,width,height,...stats});
        if(width===390||width===1366)await shot([theme,width,id].join('_'));
      }
    }
  }
  const bad=checks.filter(r=>r.overflow>1||r.nav||r.controls||r.current!==1);
  mark('多屏',{count:checks.length,failures:bad,checks});
  assert.deepEqual(bad,[]);assert.deepEqual(errors,[]);
  mark('结论','通过');console.log('UI PASS',JSON.stringify(human),checks.length,'checks,',errors.length,'errors');
  await ctx.close();
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
