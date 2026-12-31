'use strict';
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const port=Number(process.argv[2]||8019),origin='http://127.0.0.1:'+port;
const out=process.env.QA_ROOT||path.resolve('../evaluation');
fs.mkdirSync(out,{recursive:true});
(async()=>{
const b=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
try{
 const c=await b.newContext({viewport:{width:1380,height:950},reducedMotion:'reduce',acceptDownloads:true});
 const p=await c.newPage(),errors=[],metrics=[];
 p.setDefaultTimeout(45000);p.on('pageerror',e=>errors.push(String(e)));
 await c.route('**/*',route=>{const req=route.request();
    if(req.url().startsWith(origin+'/')&&['GET','HEAD'].includes(req.method()))return route.continue();
    if(req.url().startsWith('blob:'))return route.continue();
    errors.push('Blocked '+req.method()+' '+req.url().slice(0,45));return route.abort();
 });
 await p.goto(origin+'/?run=phase1_2_demo#evidence');
 await p.waitForSelector('#b6-compare details');
 for(const [width,height] of [[1380,950],[390,844],[1040,790]]){
   await p.setViewportSize({width,height});
   await p.waitForTimeout(300);
   const row=await p.evaluate(()=>({overflow:document.documentElement.scrollWidth-innerWidth,bars:document.querySelectorAll('#b6-compare .b6-line').length,body:document.getElementById('b6-compare').innerText}));
   assert(row.body.includes('19.56 个百分点')&&row.body.includes('44.34%')&&row.body.includes('45.75%')&&row.body.includes('33.07%'));assert.equal(row.bars,6);
   assert(row.body.includes('80.29%')&&row.body.includes('没有重合'));
   assert.equal(await p.locator('#b6-retrieval tbody tr').count(),4);
   metrics.push({width,overflow:row.overflow,bars:row.bars});
   assert(row.overflow<=1);
   if(width===1380||width===390)await p.screenshot({path:path.join(out,'metrics_'+width+'.png')});
 }
 await p.setViewportSize({width:1366,height:820});
 await p.click('#b6-compare summary');
 assert.equal(await p.locator('#b6-compare details tbody tr').count(),4);
 assert((await p.innerText('#b6-compare details')).includes('19.75%'));
 const dl=p.waitForEvent('download');await p.getByRole('button',{name:'下载改进对照'}).click();
 const file=await dl;assert.equal(file.suggestedFilename(),'SCOUT_B5_B6.csv');
 const data=fs.readFileSync(await file.path(),'utf-8');assert.equal(data.trim().split(/\r?\n/).length,13);assert(data.includes('44.34%')&&data.includes('80.29%')&&data.includes('19.75%'));
 console.log('METRICS & DOWNLOAD PASS',metrics);
 await p.click('nav [data-tab="overview"]');
 await p.waitForSelector('option[value="b6_selected"]',{state:'attached'});
 await p.selectOption('#preset-select','b6_selected');
 await p.waitForTimeout(400);
 assert.equal(await p.inputValue('#preset-select'),'b6_selected');
 assert(!await p.locator('#preset-select option:checked').isDisabled());
 console.log('PRESET',(await p.innerText('#preset-note')).slice(0,160));
 await p.goto(origin+'/?run=scout_plaza_replay#sync');
 const ready=async rid=>{await p.waitForFunction(id=>document.querySelector('#run-select')?.value===id&&document.querySelectorAll('.camera .screen img').length===2&&[...document.querySelectorAll('.camera .screen img')].every(i=>i.naturalWidth>0),rid);};
 await ready('scout_plaza_replay');
 for(const id of ['scout_plaza_a3','scout_plaza_replay']){
   const button=p.locator('button[data-id="'+id+'"][aria-pressed]');
   await button.first().click();
   await p.waitForFunction(id=>document.querySelector('button[aria-pressed="true"][data-id="'+id+'"]')&&new URL(location.href).searchParams.get('run')===id,id);
   await ready(id);console.log('SWITCH',id,await p.innerText('#dataset-badge'));
 }
 let b6=[];
 for(const id of ['scout_corridor_b6','scout_plaza_b6']){
  if(await p.locator('#run-select option[value="'+id+'"]').count()){
    await p.selectOption('#run-select',id);await ready(id);
    await p.waitForFunction(id=>document.querySelector('#dataset-badge')?.textContent.includes('B6')&&new URL(location.href).searchParams.get('run')===id,id);
    let badge=await p.innerText('#dataset-badge');
    assert(badge.includes('B6'));b6.push(id);
  }
 }
 if(process.env.B6_COMPLETE==='1')assert.equal(b6.length,2);
 assert.deepEqual(errors,[]);
 fs.writeFileSync(path.join(out,'B6_UI.json'),JSON.stringify({metrics,b6,errors,validPresets:true,downloadRows:12,A0_A3_switch:true},null,2));
 console.log('UI B6 PASS',b6);await c.close();
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
