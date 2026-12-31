'use strict';
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const port=Number(process.argv[2]||8019),origin='http://127.0.0.1:'+port, out=process.env.QA_ROOT||path.resolve('../evaluation');
fs.mkdirSync(out,{recursive:true});
(async()=>{
  const b=await chromium.launch({channel:'msedge',headless:true,chromiumSandbox:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    const ctx=await b.newContext({viewport:{width:1420,height:1024},reducedMotion:'reduce',acceptDownloads:true});
    const p=await ctx.newPage(),errors=[],checks=[];
    p.setDefaultTimeout(45000);
    p.on('pageerror',e=>errors.push(String(e)));
    await ctx.route('**/*',r=>{
      const q=r.request(),url=q.url();
      if((url.startsWith(origin+'/')||url.startsWith('blob:'))&&['GET','HEAD'].includes(q.method()))return r.continue();
      errors.push('Unexpected request '+q.method());return r.abort();
    });
    const j=await (await ctx.request.get(origin+'/api/course/b7')).json();
    assert(j.available);assert.equal(j.rows.length,15);assert.equal(j.retrieval.length,4);
    const pct=x=>(Math.round(x*10000+1e-8)/100).toFixed(2)+'%';
    const primary=j.rows.find(r=>r.split==='test'&&r.scene==='all'&&r.version==='B7');
    const fresh=j.rows.find(r=>r.split==='fresh'&&r.scene==='all'&&r.version==='B7');
    await p.goto(origin+'/?run=phase1_2_demo#evidence');
    await p.waitForSelector('#b7-compare');
    for(const [width,height] of [[1420,1024],[390,844],[1024,780]]){
      await p.setViewportSize({width,height});await p.waitForTimeout(300);
      const body=await p.innerText('#b7-compare');
      for(const s of [primary,fresh]){
        for(const field of ['AP50','IDF1','MOTA','recall'])assert(body.includes(pct(s[field])),field+' '+pct(s[field]));
      }
      const over=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
      assert(over<=1);checks.push({width,over});
      if(width!==1024)await p.screenshot({path:path.join(out,'B7_'+width+'.png')});
    }
    await p.setViewportSize({width:1400,height:920});
    await p.click('#b7-more summary');
    assert.equal(await p.locator('#b7-more tbody tr').count(),14);
    assert.equal(j.spatial.length,2);
    for(const item of j.spatial)assert((await p.innerText('#b7-more')).includes(pct(item.geometry)));
    for(const item of j.supplement)assert((await p.innerText('#b7-more')).includes(pct(item.F1)));
    await p.click('#b7-more summary');
    await p.click('#b7-compare summary');
    assert.equal(await p.locator('#b7-compare details tbody tr').count(),8);
    const download=p.waitForEvent('download');await p.getByRole('button',{name:'下载 B7'}).click();
    const f=await download;
    assert.equal(f.suggestedFilename(),'SCOUT_B7.csv');
    const text=fs.readFileSync(await f.path(),'utf8');
    assert.equal(text.trim().split(/\r?\n/).length,16);
    for(const s of [primary,fresh])assert(text.includes(pct(s.AP50)));
    await p.click('nav [data-tab="overview"]');
    await p.waitForSelector('#preset-select option[value="b7_selected"]',{state:'attached'});
    await p.selectOption('#preset-select','b7_selected');
    await p.selectOption('#cfg-select','demo_cameras.yaml');
    await p.waitForFunction(()=>document.querySelector('#preset-note').textContent.includes('仅适用'));
    assert(await p.isDisabled('#submit-task-btn'));
    for(const [file,tip] of [['scout_corridor_cam12_15.yaml','走廊时空规则'],['scout_plaza_cam23_24.yaml','广场空间约束']]){
      await p.selectOption('#cfg-select',file);
      await p.waitForFunction(t=>document.querySelector('#preset-note').textContent.includes(t),tip);
    }
    for(const scene of ['corridor','plaza']){
      const rid='scout_'+scene+'_b7';
      await p.goto(origin+'/?run='+rid+'#sync');
      await p.waitForFunction(id=>document.querySelector('#run-select')?.value===id &&
        document.querySelector('#dataset-badge')?.textContent.includes('B7')&&document.querySelectorAll('.camera .screen img').length===2 &&
        [...document.querySelectorAll('.camera .screen img')].every(i=>i.naturalWidth>0),rid);
      console.log('loaded',rid);
    }
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,'B7_browser.json'),JSON.stringify({checks,errors,versions:['B6','B7'],presets:true,dual_replay:true,csv_rows:15},null,2));
    console.log('PASS',checks);
    await ctx.close();
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
