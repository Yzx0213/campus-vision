'use strict';
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url'),{chromium}=require('playwright'),assert=require('node:assert/strict');
const port=+process.argv[2]||8020,base='http://127.0.0.1:'+port;
const output=path.resolve('../evaluation/B8'), scratch=path.resolve('.cache/b8/qa');
for(const p of [output,scratch])fs.mkdirSync(p,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
 const checks=[],errors=[];
 try{
 const context=await browser.newContext({viewport:{width:1440,height:1024},acceptDownloads:true,reducedMotion:'reduce'});
 const p=await context.newPage();
 p.on('pageerror',err=>{errors.push(String(err));console.error('PAGE',String(err))});
 p.setDefaultTimeout(55000);
 const offline=pathToFileURL(path.resolve('../00_B8_同人跟踪与跨镜复核.html')).href;
 await context.route('**/*',r=>{
    let req=r.request(),url=req.url();
    if((url.startsWith(base+'/')||url.startsWith('blob:')||url.startsWith(offline))&&['GET','HEAD'].includes(req.method()))return r.continue();
    errors.push(req.method()+' external blocked');return r.abort();
 });
 const over=async()=>{const x=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);assert(x<2,'overflow '+x)};
 for(const url of [offline,base+'/static/b8.html']){
    await p.goto(url);await p.waitForSelector('.card');
    assert.equal(await p.locator('.card').count(),4);
    assert((await p.innerText('#summary')).includes('48.32%'));
    for(const split of ['fresh','hold','transfer','test']){
      await p.selectOption('#split',split);
      assert.equal(await p.locator('#cross tbody tr').count(),4);
      if(split==='hold')assert((await p.innerText('#cross')).includes('—'));
      for(const s of [1,10,3,5])await p.click('button[data-sec="'+s+'"]');
    }
    assert((await p.innerText('#summary')).includes('146 / 674'));
    for(const w of [1440,390,820]){
      await p.setViewportSize({width:w,height:w===390?844:1024});await over();
      if(url!==offline&&w!==820)await p.screenshot({path:path.join(output,'结果_'+w+'.png'),fullPage:true});
    }
    await p.setViewportSize({width:1440,height:1024});
    await p.click('.nav [data-tab=review]');
    await p.waitForSelector('.candidate');
    for(const scene of ['corridor','plaza']){
        await p.selectOption('#place',scene);
        for(const tracker of ['B7','B8']){
           await p.selectOption('#version',tracker);
           await p.selectOption('#filter','mutual');
           for(const k of ['1','0']){
             await p.selectOption('#dir',k);await p.click('#next');await p.click('#prev');
             assert.equal(await p.locator('.candidate').count(),5);
             await p.click('[data-rank="3"]');
             await p.waitForFunction(()=>Array.from(document.querySelectorAll('#review img')).every(i=>i.complete&&i.naturalWidth>0));
             await p.click('[data-rank="0"]');await over();
           }
        }
    }
    await p.selectOption('#filter','auto');
    assert.equal(await p.locator('#query option').count(),4);
    if(!(await p.isDisabled('#alt'))){
        await p.click('#alt');assert.equal(await p.inputValue('#version'),'B7');
        await p.selectOption('#version','B8');await p.selectOption('#filter','auto');
    }
    if(url!==offline){
       const side=await context.newPage();
       side.setDefaultTimeout(45000);
       await side.goto(new URL(await p.locator('.profile a').first().getAttribute('href'),base).href);
       await side.waitForSelector('#follow-session:not([hidden]) .follow-caption');
       await side.goto(new URL(await p.locator('#pair-link').getAttribute('href'),base).href);
       await side.waitForSelector('#modal[open] #pair-story');
       checks.push('focus and pair links');
       await side.close();
    }
    await p.click('[data-note="unsure"]');
    assert((await p.innerText('#progress')).includes('1'));
    const dl=p.waitForEvent('download');await p.click('#export');const f=await dl;
    const csv=fs.readFileSync(await f.path(),'utf8');assert(csv.includes('unsure'));assert.equal(csv.trim().split(/\r?\n/).length,2);
    if(url!==offline)fs.writeFileSync(path.join(scratch,'ui_fixture.csv'),csv);
    await p.click('#undo');
    assert((await p.innerText('#progress')).includes('0'));await p.click('#next');await p.click('#prev');
    for(const w of [1440,390,820]){
       await p.setViewportSize({width:w,height:w===390?844:1024});await over();
       if(url!==offline&&w!==820)await p.screenshot({path:path.join(output,'复核_'+w+'.png'),fullPage:true});
    }
    checks.push(url===offline?'offline page':'served page');console.log('OK',checks.at(-1));
 }
 await p.setViewportSize({width:1376,height:960});
 for(const run of ['scout_plaza_b8','scout_corridor_b8']){
   await p.goto(base+'/?run='+run+'&frame=60#sync');
   await p.waitForFunction(id=>document.querySelector('#run-select')?.value===id&&document.querySelector('#dataset-badge')?.textContent.includes('B8')&&document.querySelectorAll('.camera .screen img').length===2&&[...document.querySelectorAll('.camera .screen img')].every(i=>i.naturalWidth>0),run);
   await over();checks.push(run);console.log('OK',run);
   await p.screenshot({path:path.join(output,run+'.png')});
 }
 assert.equal(await p.locator('a[href="/static/b8.html"]').count(),1);
 assert.deepEqual(errors,[]);
 console.log('B8 WEB CHECKS PASS');
 }finally{fs.writeFileSync(path.join(output,'browser_checks.json'),JSON.stringify({checks,errors},null,2));await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})