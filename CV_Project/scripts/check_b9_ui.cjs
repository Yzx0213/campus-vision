'use strict';
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url'),{chromium}=require('playwright'),assert=require('node:assert/strict');
const port=+process.argv[2]||8021,base='http://127.0.0.1:'+port;
const output=path.resolve('../evaluation/B9'), scratch=path.resolve('.cache/b9/qa');
for(const p of [output,scratch])fs.mkdirSync(p,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
 const checks=[],errors=[];
 try{
 const context=await browser.newContext({viewport:{width:1440,height:1024},acceptDownloads:true,reducedMotion:'reduce'});
 const p=await context.newPage();
 p.on('pageerror',err=>{errors.push(String(err));console.error('PAGE',String(err))});
 p.setDefaultTimeout(65000);
 const offline=pathToFileURL(path.resolve('../00_B9_跟踪诊断与跨镜复核.html')).href;
 await context.route('**/*',r=>{
    let req=r.request(),url=req.url();
    if((url.startsWith(base+'/')||url.startsWith('blob:')||url.startsWith(offline)||url.startsWith('data:'))&&['GET','HEAD'].includes(req.method()))return r.continue();
    errors.push(req.method()+' external blocked');return r.abort();
 });
 const over=async()=>{const x=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);assert(x<2,'overflow '+x)};

 const act=(a,v)=>p.locator(`[data-do="${a}"]${v!=null?'[data-v="'+v+'"]':''}`).first().click();
 const tab=async name=>{await p.click(`nav [href="#${name}"]`);await p.waitForSelector(`nav .active[href="#${name}"]`)};
 const mark=label=>{checks.push(label);console.log('PASS',label)};
 const shot=async(name,fullPage=true)=>p.screenshot({path:path.join(output,name+'.png'),fullPage});
 const sizes=async(name,save)=>{
  for(const w of [390,820,1440]){
   await p.setViewportSize({width:w,height:w===390?844:1000});
   await over();if(save&&w!==820)await shot(name+'_'+w,w!==390);
  }
 };
 const fileFor=async kind=>{
  const item=p.waitForEvent('download');await act('export',kind);
  const f=await item;return fs.readFileSync(await f.path(),'utf8').replace(/^\uFEFF/,'')
 };
 const waitCams=async()=>p.waitForFunction(()=>document.querySelectorAll('.heroimg img').length===3&&[...document.querySelectorAll('.heroimg img')].every(i=>i.naturalWidth>0)&&document.querySelector('#loading').textContent.includes('已对齐'));
 for(const url of [offline,base+'/static/b9.html']){
  const served=url!==offline;
  console.log('PAGE',served?'online':'offline');
  await p.goto(url,{waitUntil:'domcontentloaded'});await p.waitForSelector('.tiles .tile');
  assert((await p.innerText('#content')).includes('48.32%'));
  const options=await p.locator('#part option').evaluateAll(nodes=>nodes.map(e=>e.value));
  assert.equal(options.length,10);
  for(const split of options){
   await p.selectOption('#part',split);
   assert.equal(await p.locator('.tile').count(),4);
   if(split==='hold')assert((await p.innerText('#content')).includes('—'))
  }
  await p.selectOption('#part','test');await sizes('实验对比',served);
  mark('time windows '+options.length);
  await tab('review');
  await p.waitForSelector('[data-do=pick]');
  for(const s of ['corridor','plaza']){
   await act('scene',s);
   for(const v of ['B9-S','B9','B8']){
    await act('version',v);
    assert.equal(await p.locator('.ranking .candidate').count(),5);
    const query=await p.inputValue('#anchor');
    await act('rank',v==='B8'?'B9':'B8');assert.equal(await p.inputValue('#anchor'),query);
    assert.equal(await p.locator('.ranking .candidate').count(),5);
    await act('rank',v==='B8'?'B8':'B9');
    await p.locator('.candidate').nth(2).click();
    await p.waitForFunction(()=>Array.from(document.querySelectorAll('.portrait img')).every(i=>i.complete&&i.naturalWidth>0));
    await act('reverse');await p.selectOption('#filter','mutual');
    await act('stepA',1);await act('stepA',-1);
    await over()
   }
  }
  await p.selectOption('#filter','auto');
  assert.equal(await p.locator('#anchor option').count(),8);
  await sizes('跨镜复核',served);
  await act('decide','different');
  assert((await p.innerText('.statline')).includes('配对 3'));
  const file=await fileFor('json'),r=JSON.parse(file);
  assert.equal(r.reviews.length,1);assert.equal(r.reviews[0].decision,'different');
  assert((await fileFor('labels')).includes('different'));
  await act('decide','unsure');
  assert((await p.innerText('.statline')).includes('配对 3'));
  await act('decide','same');
  assert((await p.innerText('.statline')).includes('配对 4'));
  assert((await p.innerText('.statline')).includes('人工确认 1'));
  await p.reload({waitUntil:'domcontentloaded'});
  await p.waitForSelector('[data-do=decide].chosen');assert.equal(await p.getAttribute('[data-do=decide].chosen','data-v'),'same');
  await tab('flow');await p.waitForSelector('svg.map');
  assert.equal(await p.locator('svg.path').count(),2);
  const rows=(await fileFor('csv')).trim().split(/\r?\n/);
  assert.equal(rows.length,57);assert.equal(rows.filter(r=>r.includes('manual')).length,1);
  const detail=(await fileFor('paths')).trim().split(/\r?\n/);
  const expected=await p.evaluate(()=>JSON.parse(document.querySelector('#results').textContent).models['B8_plaza'].tracks.reduce((a,b)=>a+b.points.length,0));
  assert.equal(detail.length,expected+1);
  assert.equal(new Set(detail.slice(1).map(x=>x.split(',')[0])).size,56);
  await act('forget',0);
  await p.setInputFiles('#import',{name:'fixture.json',mimeType:'application/json',buffer:Buffer.from(file)});
  await p.waitForFunction(()=>document.querySelector('details summary')?.textContent.includes('1'));
  await act('undo');assert((await p.innerText('details summary')).includes('0'));
  await sizes('流向与轨迹',served);
  mark('manual decisions, undo, reload, exports, import, regrouping');
  await tab('find');await act('pickLost');await p.waitForSelector('.candidate');
  const old=await p.inputValue('#anchor');
  await sizes('同镜找回',served);await act('continue');
  assert.notEqual(await p.inputValue('#anchor'),old);
  await act('trackreview');await p.waitForSelector('#manualPeer');
  mark('lost track recommendations');
 }

 await tab('compare');await waitCams();
 const f=await p.inputValue('#seek');await act('advance',1);await waitCams();
 assert.equal(+await p.inputValue('#seek'),+f+1);
 await act('jump',1);await waitCams();
 assert.equal(await p.locator('.heroimg svg').count(),3);
 await p.check('#zoomToggle');assert((await p.getAttribute('#camB9 img','style')).includes('scale'));
 await p.uncheck('#focusToggle');assert.equal(await p.locator('.heroimg svg').count(),0);
 await p.check('#zoomToggle');
 await act('zoom','B9');await p.waitForSelector('#detail[open]');await p.click('#close');await p.waitForFunction(()=>!document.querySelector('#detail-body img'));mark('synchronized highlight and magnifier');
 const before=+await p.inputValue('#seek');
 await act('play');await p.waitForFunction(b=>+document.querySelector('#seek').value>=b+2,before);
 await act('play');await waitCams();mark('pausing at a synced frame');
 for(const c of ['12','15','24','23']){
  await p.selectOption('#camera',c);
  await waitCams();
  const imgs=await p.locator('.heroimg img').evaluateAll(a=>a.map(i=>[i.src,i.naturalWidth,i.closest('button').dataset.frame]));
  assert.equal(new Set(imgs.map(a=>a[2])).size,1);
  assert(imgs.every(r=>r[0].includes('/cam_'+c+'/frame/')&&r[1]>400));
 }
 mark('all video endpoints');
 await act('eventver','B9-S');await waitCams();
 assert.equal(await p.locator('#camB9-S img').count(),1);
 assert((await p.getAttribute('#camB9-S img','src')).includes('_b9s/'));
 await act('eventver','B7');await waitCams();
 await act('eventver','B9');await waitCams();
 await p.check('#crowds');await waitCams();
 await p.locator('button[data-do=case]').filter({hasText:'CAM 15'}).click();await waitCams();
 assert.equal(await p.inputValue('#seek'),'232');assert.equal(await p.locator('#camB9-S img').count(),1);assert((await p.innerText('#einfo')).includes('28 帧'));
 await act('third','B9');await waitCams();await act('third','B9-S');await waitCams();
 await p.locator('button[data-do=case]').filter({hasText:'CAM 24'}).click();await waitCams();
 assert.equal(await p.inputValue('#seek'),'358');assert((await p.innerText('#einfo')).includes('17 帧'));
 await p.locator('button[data-do=case]').filter({hasText:'CAM 23'}).click();await waitCams();
 mark('B9-S view and cross-version cases');
 await sizes('换号诊断',true);
 const inView=await p.evaluate(()=>{const box=document.querySelector('.events').getBoundingClientRect(),r=document.querySelector('.events tr.focus').getBoundingClientRect();return r.top>=box.top&&r.bottom<=box.bottom});
 assert(inView,'current event is outside its table');
 await act('episode');await p.waitForSelector('#anchor');
 assert((await p.inputValue('#anchor')).startsWith('cam_23:T'));
 mark('synchronized videos, four cameras, switch events and recovery links');
 const models=await p.evaluate(()=>Object.values(JSON.parse(document.querySelector('#results').textContent).models).map(m=>{
  const t=m.tracks.find(t=>m.lost[t.key].length>0&&t.points.length>25&&m.tracks.filter(x=>x.number===t.number).length===1);
  return {run:m.run,tag:m.version,person:t.number,key:t.key}
 }));
 for(const m of models){
  await p.goto(base+'/?run='+m.run+'&follow='+m.person+'#sync',{waitUntil:'domcontentloaded'});
  await p.waitForFunction(m=>document.querySelector('#run-select')?.value===m.run&&document.querySelector('#dataset-badge')?.textContent.includes(m.tag)&&document.querySelectorAll('.camera .screen img').length===2&&[...document.querySelectorAll('.camera .screen img')].every(i=>i.naturalWidth>0),m);
  await p.waitForSelector('#follow-find');
  const u=new URL(await p.getAttribute('#follow-find','href'),base);
  assert.equal(u.searchParams.get('v'),m.tag);assert.equal(u.searchParams.get('track'),m.key);
  assert.equal(await p.locator('a[href="/static/b9.html"]').count(),1);await over();
  if(m.tag==='B9'&&m.run.includes('plaza'))await shot('双镜跟随',false);
  mark(m.run+' follow link');
 }
 await p.goto(base+'/',{waitUntil:'domcontentloaded'});await p.waitForFunction(()=>{const s=document.querySelector('#run-select');return s&&!s.disabled&&s.options.length>1&&document.querySelectorAll('.camera .screen img').length===2});
 assert.equal(await p.inputValue('#run-select'),'scout_plaza_b8');mark('default stable B8');
 assert.deepEqual(errors,[]);console.log('B9 WEB CHECKS PASS');

 }catch(e){const page=browser.contexts()[0]?.pages()[0];if(page){try{console.error('URL',page.url(),(await page.innerText('body')).slice(0,440));await page.screenshot({path:path.join(scratch,'debug.png')})}catch{}}throw e}
 finally{fs.writeFileSync(path.join(output,'browser_checks.json'),JSON.stringify({checks,errors},null,2));await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})