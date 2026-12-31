'use strict';
/*
 * Run node scripts/check_pause_ui.cjs 8015 with the course service running.
 * Optional Playwright + Edge regression test. Read-only, localhost only.
 * The synthetic run suffices. Exercise authorized real replays if installed.
 */
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const port=Number(process.argv[2]||8015);
assert(Number.isInteger(port)&&port>0&&port<=65535);
const base='http://127.0.0.1:'+port,out=process.env.QA_ROOT;
const log=[],errors=[];
function record(test,detail){
  log.push({test,detail});
  console.log(test,JSON.stringify(detail));
  if(out){
    fs.mkdirSync(out,{recursive:true});
    fs.writeFileSync(path.join(out,'暂停验收.json'),JSON.stringify({log,errors},null,2));
  }
}
(async()=>{
  const browser=await chromium.launch({channel:'msedge',chromiumSandbox:true,headless:true,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  let block;
  try{
    const ctx=await browser.newContext({viewport:{width:1366,height:768}});
    await ctx.route('**/*',async route=>{
      const req=route.request(),url=req.url();
      if(!url.startsWith(base+'/')||!['GET','HEAD'].includes(req.method()))return route.abort();
      // Hold one actual camera response. The other camera can finish independently.
      const lock=block;
      if(lock&&/\/cameras\/[^/]+\/frame\/\d+\?mode=/.test(url)&&!lock.caught){
        lock.caught=true;
        await lock.wait;
      }
      return route.continue();
    });
    const p=await ctx.newPage();
    p.setDefaultTimeout(10000);
    p.on('pageerror',e=>errors.push(e.message));
    p.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url().slice(base.length)])});
    const play=p.locator('#play-toggle-btn');
    const read=()=>p.evaluate(()=>{
      const get=id=>document.getElementById(id);
      return {
        status:get('sync-status-pill').textContent,action:get('play-toggle-btn').getAttribute('aria-label'),
        frame:get('frame-index').textContent,time:get('frame-readout').textContent,
        slider:get('timeline-slider').value,follow:get('follow-now')?.dataset.index,
        cameras:[...document.querySelectorAll('#sync-cams-grid .screen')].map(c=>c.dataset.frame)
      };
    });
    const demo='phase1_2_demo',plaza='scout_plaza_replay',corridor='scout_corridor_replay';
    const runs=(await (await ctx.request.get(base+'/api/runs')).json()).runs;
    const available=id=>runs.some(r=>r.run_id===id&&r.has_video);
    assert(available(demo));
    const go=async(id,query='')=>{
      await p.goto(base+'/?run='+id+query+'#sync');
      await p.waitForFunction(()=>[...document.querySelectorAll('#sync-cams-grid .screen img')]
        .filter(i=>i.complete&&i.naturalWidth>0).length===2);
      assert.equal(await p.inputValue('#run-select'),id);
      if(query.includes('&follow='))await p.waitForSelector('#follow-now[data-index]');
      await play.scrollIntoViewIfNeeded();
    };
    const advance=async prev=>p.waitForFunction(before=>{
      const cursor=document.getElementById('follow-now')?.dataset.index;
      return cursor===undefined?document.getElementById('timeline-slider').value!==before.slider:cursor!==before.follow;
    },prev);
    const frozen=async(ms=180,status='已暂停')=>{
      const now=await read();
      assert.equal(now.action,'播放');assert.equal(now.status,status);
      // Negative assertion: the frame pair, timeline and follow cursor must stay put.
      await p.waitForTimeout(ms);
      assert.deepEqual(await read(),now);
      return now;
    };
    const start=async()=>{if((await read()).action==='播放')await play.click()};
    async function holdAcrossFrame(dx){
      await play.scrollIntoViewIfNeeded();
      const b=await play.boundingBox();
      await p.mouse.move(b.x+b.width/2+dx,b.y+b.height/2);
      await p.mouse.down();
      const before=await read();
      assert.equal(before.action,'暂停');
      await advance(before);
      await p.mouse.up();
      return before;
    }
    function gate(){
      block={caught:false};
      block.wait=new Promise(resolve=>{block.release=resolve});
      return p.waitForRequest(req=>/\/cameras\/[^/]+\/frame\/\d+\?mode=/.test(req.url()));
    }
    function release(){block.release();block=null}
    const scenes=[
      [demo,'&frame=30'],[demo,'&follow=Anon-001'],
      [plaza,'&frame=120'],[corridor,'&follow=Anon-042']
    ];
    for(const [id,query] of scenes.filter(([id])=>available(id))){
      await go(id,query);
      const positions=[];
      for(const [speed,offset] of [[1,0],[2,-4],[1.5,4],[0.5,13],[0.25,0]]){
        await p.selectOption('#speed-select',String(speed));
        if(speed===1.5)await p.click('#focus-btn');
        await start();
        const before=await holdAcrossFrame(offset);
        const after=await frozen(130);
        assert.notDeepEqual(before.cameras,after.cameras);
        positions.push({speed,offset,slider:after.slider});
      }
      record(id+query+' 换帧点击',positions);
      await p.selectOption('#speed-select','1');
      const arrived=gate();
      await start();await arrived;
      const prior=await read();
      await play.click();release();
      const still=await frozen(360);
      assert.deepEqual(still.cameras,prior.cameras);
      const frame=still.frame;
      await play.click();await advance(still);await play.click();await frozen();
      record(id+query+' 延迟一侧画面后暂停与继续',frame);
    }
    await go(demo,'&frame=30');
    await p.click('[data-mode=local]');
    await p.waitForSelector('#frame-cam_01[data-frame="30"] img');
    const waiting=gate();
    await p.click('#step-next-btn');await waiting;
    await play.click();await play.click();
    release();
    await p.waitForSelector('#frame-cam_02[data-frame="31"] img');
    const step=await frozen(300);
    assert.deepEqual(step.cameras,['31','31']);
    await p.click('#step-prev-btn');
    await p.waitForSelector('#frame-cam_02[data-frame="30"] img');
    await play.click();await holdAcrossFrame(0);await frozen();
    record('单镜模式明确逐帧操作与暂停',step.cameras);

    await go(demo,'&frame=118');
    await p.selectOption('#speed-select','0.25');
    await play.click();await holdAcrossFrame(0);
    const end=await frozen(220,'已结束');
    assert.equal(end.slider,'119');
    await play.click();await p.waitForSelector('#frame-cam_01[data-frame="0"]');
    await play.click();await frozen();
    record('在末帧松开保持停止，再次主动点击可重播',end.slider);

    await go(demo,'&frame=30');
    await p.locator('#frame-readout').click();
    const before=await read();
    await p.keyboard.press('Space');await advance(before);
    await p.keyboard.down('Space');await p.keyboard.down('Space');await p.keyboard.up('Space');
    const key=await frozen(350);
    await play.focus();
    await p.keyboard.press('Space');await advance(key);await p.keyboard.press('Space');await frozen();
    record('空格键重复与聚焦按钮的键盘操作','通过');

    await go(demo,'&follow=Anon-001');
    await p.selectOption('#speed-select','2');
    await p.waitForFunction(()=>document.querySelector('#follow-now')?.textContent.includes('自动跳过'));
    await play.click();
    const gap=await frozen(1000);
    await play.click();await advance(gap);await play.click();await frozen();
    record('跟随空档中暂停可保持，继续后才跨过空档',gap.follow);

    await go(demo,'&pair=Anon-001');
    await p.click('#story-run');
    await p.waitForSelector('#pair-story[data-phase="0"]');
    await p.click('#story-run');
    await p.waitForTimeout(2700);
    assert.equal(await p.getAttribute('#pair-story','data-phase'),'0');
    record('弹窗独立暂停','通过');
    assert.deepEqual(errors,[]);
    record('结论','通过');
  }finally{
    block?.release();
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
