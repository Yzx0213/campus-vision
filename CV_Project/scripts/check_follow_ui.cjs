'use strict';
/* Run from the project directory with a local server: node scripts/check_follow_ui.cjs 8015
   Requires the optional Node Playwright package and Edge. Uses only the local service. */
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),R=require('../web/static/replay-model.js');
const port=Number(process.argv[2]||8015);
assert(Number.isInteger(port)&&port>0&&port<65536);
const base='http://127.0.0.1:'+port, out=process.env.QA_ROOT;
if(out)fs.mkdirSync(out,{recursive:true});
const report=[];
function log(key,value){
  report.push({key,value});console.log(key,JSON.stringify(value));
  if(out)fs.writeFileSync(path.join(out,'跟随验收.json'),JSON.stringify(report,null,2));
}
function checkData(d){
  let seen=0,ticks=0;
  const idx=R.index(d);
  for(const person of idx.people.values()){
    const seq=R.steps(d,person,'global');
    const expected=person.tracks.reduce((n,t)=>n+t.rows.length,0);
    assert.equal(seq.reduce((n,pt)=>n+pt.byCam.size,0),expected);
    for(const [i,pt] of seq.entries()){
      if(i)assert(pt.sec>=seq[i-1].sec);
      for(const [cam,row] of pt.byCam){
        assert.equal(row.t.id,person.id);assert.equal(row.t.cam,cam);
        assert(R.rowsAt(d,cam,row.f).includes(row));
        assert(row.x>=0&&row.x+row.w<=d.cameras[cam].width);
        assert(row.y>=0&&row.y+row.h<=d.cameras[cam].height);
      }
    }
    ticks+=seq.length;seen+=expected;
  }
  for(const l of d.links){
    const pair=R.pair(d,l);assert(pair);
    for(const [i,side] of pair.sides.entries()){
      assert(side.every(t=>t.id===l.anon_id&&t.cam===(i?l.dst_cam:l.src_cam)));
    }
    if(!l.overlap)assert(Math.abs(pair.atEdge[1].sec-pair.atEdge[0].sec-l.dt_sec)<.011);
  }
  return {people:idx.people.size,ticks,seen,links:d.links.length};
}
(async()=>{
  const browser=await chromium.launch({channel:'msedge',chromiumSandbox:true,headless:true,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    const ctx=await browser.newContext({viewport:{width:1366,height:768}});
    await ctx.route('**/*',r=>r.request().url().startsWith(base+'/')?r.continue():r.abort());
    const p=await ctx.newPage(),errors=[];
    p.setDefaultTimeout(12000);
    p.on('pageerror',e=>errors.push(e.message));
    p.on('response',r=>{if(r.status()>=400)errors.push(r.url().slice(base.length))});
    const all=async selector=>p.waitForFunction(sel=>{
      const imgs=Array.from(document.querySelectorAll(sel));
      return imgs.length===2&&imgs.every(im=>im.complete&&im.naturalWidth>0);
    },selector);
    const cams=()=>all('#sync-cams-grid img'),pair=()=>all('#pair-story img');
    const go=async(id,extra='')=>{await p.goto(base+'/?run='+id+extra+'#sync');await cams()};
    const shot=async name=>{if(out)await p.screenshot({path:path.join(out,name+'.png'),animations:'disabled'})};
    const get=async url=>{const res=await ctx.request.get(base+url);assert.equal(res.status(),200);return res.json()};
    const runs=(await get('/api/runs')).runs;
    const demo='phase1_2_demo',plaza='scout_plaza_replay',corridor='scout_corridor_replay';
    const available=id=>runs.some(r=>r.run_id===id&&r.has_video);
    const details=new Map();
    for(const id of [demo,plaza,corridor].filter(available)){
      const data=await get('/api/runs/'+id);details.set(id,data);
      log(id,checkData(data));
    }
    assert(details.has(demo));
    await go(demo,'&frame=30');
    const target=p.locator('button[data-key="cam_01:T1"]');
    await target.waitFor({state:'visible'});
    const hit=await target.boundingBox();assert(hit.height>5&&hit.width>3);
    await p.selectOption('#speed-select','2');
    await target.click();
    await p.waitForSelector('#follow-now[data-cams="cam_01"]');
    assert.equal(await p.getAttribute('#follow-session','data-person'),'Anon-001');
    await shot('合成_单人跟随');
    await p.waitForSelector('#follow-now[data-cams="cam_02"]');
    await p.waitForFunction(()=>document.querySelector('#sync-status-pill').textContent==='已结束');
    assert.equal(await p.getAttribute('#frame-cam_02','data-frame'),'110');
    assert.equal(await p.locator('.person-emphasis').count(),1);
    await p.click('[data-action=followRestart]');
    await p.waitForSelector('#follow-now[data-cams="cam_01"]');
    await p.click('#play-toggle-btn');
    await p.click('[data-mode=local]');await cams();
    await p.waitForSelector('#follow-now[data-index]');
    assert.equal(await p.getAttribute('#follow-session','data-person'),'Anon-001');
    await p.click('#follow-session [data-action=pair]');await pair();
    await p.click('#story-run');await p.waitForSelector('#pair-story[data-phase="0"]');
    await p.waitForSelector('#pair-story[data-phase="1"]');
    assert((await p.innerText('.story-result')).includes('没有需要拼接'));
    await p.waitForSelector('#pair-story[data-phase="2"]');await pair();
    assert.equal(await p.innerText('.story-join b'),'Anon-001');await shot('合成_三步关联');
    await p.click('#modal-close');
    await p.locator('#timeline-slider').fill('30');await p.waitForSelector('#frame-cam_01[data-frame="30"]');await cams();
    assert(!await p.isVisible('#follow-session'));
    await p.click('#count-cam_02');await p.click('.pick-list [data-person="Anon-002"]');
    await p.waitForSelector('.single-view');await p.waitForSelector('#follow-now[data-cams="cam_02"]');
    assert(!await p.isVisible('#follow-session [data-action=pair]'));
    await p.click('[data-action=followLeave]');await cams();
    assert.equal(await p.locator('.person-emphasis').count(),0);
    await p.locator('#timeline-slider').fill('30');await p.waitForSelector('#frame-cam_01[data-frame="30"]');await cams();
    await p.click('[data-action=full][data-cam=cam_01]');
    await p.click('#follow-full [data-key="cam_01:T1"]');
    await p.waitForSelector('#follow-now[data-cams="cam_01"]');
    await p.click('[data-action=followLeave]');await cams();
    log('合成跟随、切换、逐步演示、单镜及放大选人','通过');
    if(available(corridor)){
      await go(corridor,'&pair=Anon-042');await pair();
      const label=()=>p.locator('.story-camera .story-id').allTextContents();
      assert.deepEqual(await label(),['Anon-042','Anon-042']);
      assert((await p.innerText('.story-evidence')).includes('10.305'));
      await shot('走廊_跨镜结果');
      await p.click('[data-action=storyPhase][data-value="1"]');await pair();
      assert.deepEqual(await label(),['T38','T51']);
      assert((await p.innerText('.story-result')).includes('1.90'));
      await shot('走廊_同镜拼接');
      await p.click('[data-action=storyPhase][data-value="2"]');await pair();
      await p.click('[data-action=storyTime][data-value=edge]');await pair();
      assert.deepEqual(await p.locator('.story-camera').evaluateAll(els=>els.map(x=>+x.dataset.frame)),[673,776]);
      await p.click('[data-action=storyZoom]');await pair();
      await p.click('#pair-story .side-0 [data-action=jump]');
      await p.waitForSelector('#frame-cam_15[data-frame="673"]');
      await p.click('nav [data-tab=matches]');await p.fill('#match-search','T51');
      assert((await p.innerText('#match-cards')).includes('Anon-042'));
      await p.locator('#match-cards [data-action=pair]').first().click();await pair();
      await p.click('#pair-story [data-action=followId]');
      await p.waitForSelector('#follow-now[data-cams="cam_15"]');
      await p.selectOption('#run-select',demo);
      await p.waitForSelector('#frame-cam_01[data-frame="30"]');
      assert(!await p.isVisible('#follow-session'));
      assert(!new URL(p.url()).searchParams.has('pair'));
      log('走廊跨镜时间、同镜拼接、按原编号搜索与切换任务','通过');
    }
    if(available(plaza)){
      await go(plaza,'&pair=Anon-002');await pair();
      assert((await p.innerText('.story-timing')).includes('近同步'));
      await shot('广场_双角度');
      await p.click('#pair-story [data-action=followId]');
      await p.selectOption('#speed-select','2');
      await p.waitForFunction(()=>document.querySelectorAll('.person-emphasis').length===2);
      await shot('广场_双镜高亮');
      await p.click('[data-action=followLeave]');await cams();
      log('广场重叠时段','双镜同时高亮');
    }
    const archive=runs.find(r=>!r.has_video);
    if(archive){
      await p.selectOption('#run-select',archive.run_id);await p.waitForSelector('.player.missing');
      assert.equal(await p.locator('.person-hit,[data-action=showStory]').count(),0);
      assert.equal(Object.keys((await get('/api/runs/'+archive.run_id)).replay_tracks).length,0);
    }
    assert.deepEqual(errors,[]);log('结论','通过');await ctx.close();
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
