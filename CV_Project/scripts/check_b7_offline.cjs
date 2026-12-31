'use strict';
// Edge smoke tests in disposable, offline contexts. Never modify team review files.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),{fileURLToPath,pathToFileURL}=require('node:url'),assert=require('node:assert/strict');
const o=path.resolve(__dirname,'../..'),qa=process.env.QA_ROOT||path.join(o,'evaluation');
const port=Number(process.argv[2]||8019),origin='http://127.0.0.1:'+port;
const report=path.join(o,'00_实验结果与答辩速查.html');
const review=path.join(o,'evaluation/anonymous_review/review.html');
const sheet=path.join(o,'evaluation/anonymous_review/b7_review_sheet.csv');
const original=fs.readFileSync(sheet);
const acceptance=JSON.parse(fs.readFileSync(path.join(o,'CV_Project/experiments/b7/acceptance.json')));
fs.mkdirSync(qa,{recursive:true});
(async()=>{
  const b=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
  const errors=[],stats={};
  async function localPage(){
    const context=await b.newContext({viewport:{width:1440,height:1010},acceptDownloads:true,reducedMotion:'reduce'});
    const p=await context.newPage();
    p.setDefaultTimeout(45000);
    p.on('pageerror',e=>errors.push(String(e)));
    p.on('dialog',async d=>{await d.accept()});
    await context.route('**/*',route=>{
      const req=route.request(),u=req.url();
      if((u.startsWith('file:')||u.startsWith('blob:')||u.startsWith('data:')||u.startsWith(origin+'/'))&&['GET','HEAD'].includes(req.method()))return route.continue();
      errors.push(req.method()+' blocked');return route.abort();
    });
    return p;
  }
  try{
    const p=await localPage();
    await p.goto(pathToFileURL(report).href);
    const links=await p.locator('a').evaluateAll(nodes=>nodes.map(a=>a.href));
    for(const href of links){
      if(href.startsWith('file:'))assert(fs.existsSync(fileURLToPath(href)),href);
      else assert(href.startsWith(origin+'/'));
    }
    const phases=JSON.parse(fs.readFileSync(path.join(o,'CV_Project/experiments/b7/published.json')));
    assert(phases.digests['summary.csv']);
    stats.localLinks=links.length;stats.reportWidths=[];
    for(const [width,height] of [[1440,1010],[390,844],[820,1000]]){
      await p.setViewportSize({width,height});
      for (const phase of ['fresh','test']){
        await p.click('[data-phase="'+phase+'"]');
        const kpi=await p.innerText('#scores');
        assert(kpi.includes(phase==='test'?'70.71%':'67.61%'));
        assert(kpi.includes(phase==='test'?'47.68%':'52.99%'));
        const delta=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
        assert(delta<=1,'report overflow '+width+' '+delta);
      }
      stats.reportWidths.push(width);
      if(width!==820)await p.screenshot({path:path.join(qa,'答辩页_'+width+'.png')});
    }
    await p.setViewportSize({width:1380,height:910});
    stats.exampleFrames=[];
    for(const href of links.filter(l=>l.includes('&frame='))){
      const n=new URL(href).searchParams.get('frame');
      await p.goto(href);
      await p.waitForFunction(n=>document.querySelector('#timeline-slider')?.value===n&&document.querySelectorAll('.camera .screen img').length===2&&[...document.querySelectorAll('.camera .screen img')].every(i=>i.naturalWidth>0),n);
      stats.exampleFrames.push(Number(n));
    }
    assert.deepEqual(stats.exampleFrames,[680,650]);
    await p.context().close();
    console.log('REPORT',stats);
    let rev=await localPage();
    await rev.goto(pathToFileURL(review).href);
    await rev.waitForSelector('[data-j="uncertain"]');
    const imgs=await rev.locator('#case-card img').evaluateAll(nodes=>nodes.map(i=>[i.src.startsWith('data:image/'),i.naturalWidth]));
    assert(imgs.length>=2&&imgs.every(x=>x[0]&&x[1]>0));
    const code=await rev.locator('#review-data').textContent();
    assert(!/PRIVATE_KEY_DO_NOT_OPEN|raw_to_stitched|src_key|dst_key|cosine_sim|tracklet_key|global_identities\.json|file:\/\//i.test(code));
    stats.reviewCases=acceptance.unlabeled_predictions;
    stats.reviewWidths=[];
    for(const width of [1280,390]){
      await rev.setViewportSize({width,height:810});
      const overflow=await rev.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
      assert(overflow<=1,'review overflow '+width+' '+overflow);
      stats.reviewWidths.push(width);
    }
    const note='QA only, 临时"测试"';
    await rev.fill('#case-notes',note);
    await rev.click('[data-j="uncertain"]');
    const got=rev.waitForEvent('download');
    await rev.click('#btn-export');
    const file=await got;
    assert.equal(file.suggestedFilename(),'b7_review_sheet.csv');
    const data=fs.readFileSync(await file.path());
    assert(data.toString('utf8').includes('uncertain'));
    assert.equal(data.toString('utf8').trim().split(/\r?\n/).length,stats.reviewCases+1);
    await rev.context().close();
    rev=await localPage();
    await rev.goto(pathToFileURL(review).href);
    await rev.waitForSelector('#case-notes');
    assert.equal(await rev.inputValue('#case-notes'),'');
    await rev.setInputFiles('#file-import',{name:'smoke.csv',mimeType:'text/csv',buffer:data});
    await rev.waitForFunction(value=>document.getElementById('case-notes')?.value===value,note);
    assert.equal(await rev.locator('[data-j="uncertain"].active').count(),1);
    await rev.context().close();
    assert.deepEqual(fs.readFileSync(sheet),original);
    assert.deepEqual(errors,[]);
    stats.reviewCsvRoundTrip=true;stats.publishedTemplateUnchanged=true;stats.errors=errors;
    fs.writeFileSync(path.join(qa,'B7_offline_browser.json'),JSON.stringify(stats,null,2));
    console.log('PASS',stats);
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
