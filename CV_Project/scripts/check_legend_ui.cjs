'use strict';
/* 中文图例回归检查。用本地运行的课程版执行 node scripts/check_legend_ui.cjs 8015。
 * 仅需可选的 Node.js、Playwright 和 Edge。只向本机服务发送只读请求。 */
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const path=require('node:path'),fs=require('node:fs'),R=require('../web/static/replay-model.js');
const port=Number(process.argv[2]||8015);
assert(Number.isInteger(port)&&port>0&&port<65536);
const base='http://127.0.0.1:'+port,out=process.env.QA_ROOT;
const report={},errors=[];
if(out)fs.mkdirSync(out,{recursive:true});
function mark(name,value){
  report[name]=value;
  console.log(name,JSON.stringify(value).slice(0,205));
  if(out)fs.writeFileSync(path.join(out,'中文图例验收.json'),JSON.stringify({report,errors},null,2));
}
function checkModel(d){
  let total=0,breaks=0;
  for(const l of d.links)for(const side of ['src','dst']){
    const key=l[side+'_key'],cam=l[side+'_cam'],ts=d.cameras[cam].frame_timestamps_sec;
    const stats=R.intervalStats(d,key);
    const frames=Object.entries(d.replay_tracks||{})
      .filter(([k,v])=>(v.stitched_key||k)===key&&d.tracklet_info[k]?.camera_id===cam&&d.tracklet_to_anon[k]===l.anon_id)
      .flatMap(([,v])=>v.boxes.map(b=>b[0])).sort((a,b)=>a-b);
    if(frames.length){
      assert.equal(stats.first,ts[frames[0]]);
      assert.equal(stats.last,ts[frames.at(-1)]);
      let kept=0,gaps=0;
      for(let i=1;i<frames.length;i++){
        const a=frames[i-1],b=frames[i],elapsed=ts[b]-ts[a];
        if(b===a+1&&elapsed<=Math.max(0.45,1.5/d.cameras[cam].fps))kept+=elapsed;
        else if(elapsed>0)gaps++;
      }
      assert(Math.abs(stats.recorded-kept)<1e-6,key);
      assert.equal(stats.gaps.length,gaps);
    }
    assert(stats.last>=stats.first&&stats.span>=0);
    if(stats.recorded!=null)assert(Math.abs(stats.recorded+stats.missing-stats.span)<1e-6);
    total++;breaks+=stats.gaps.length;
  }
  return {intervals:total,gaps:breaks};
}
(async()=>{
  const browser=await chromium.launch({channel:'msedge',chromiumSandbox:true,headless:true,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    async function make(viewport,touch=false){
      const ctx=await browser.newContext({viewport,hasTouch:touch,isMobile:touch,reducedMotion:'reduce'});
      await ctx.route('**/*',r=>{
        const req=r.request(),u=new URL(req.url());
        if(u.origin!==base||!['GET','HEAD'].includes(req.method()))return r.abort();
        return r.continue();
      });
      const page=await ctx.newPage();
      page.setDefaultTimeout(7000);
      page.on('pageerror',e=>errors.push(e.message));
      page.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url().slice(base.length)])});
      return page;
    }
    const p=await make({width:1440,height:920});
    const get=async url=>{const r=await p.request.get(base+url);assert.equal(r.status(),200);return r.json()};
    const runs=(await get('/api/runs')).runs;
    const demo='phase1_2_demo',plaza='scout_plaza_replay',corridor='scout_corridor_replay';
    const available=id=>runs.some(r=>r.run_id===id);
    const names={cam_01:'广场',cam_02:'步道',cam_12:'主走廊',cam_15:'相邻通道',cam_19:'外侧入口',cam_23:'广场 A',cam_24:'广场 B'};
    const open=async(page,id)=>{
      await page.goto(base+'/?run='+id+'#sync');
      await page.waitForSelector('.track-key');
      assert.equal(await page.inputValue('#run-select'),id);
      if(runs.find(r=>r.run_id===id).has_video)await page.waitForSelector('.camera .screen img');
    };
    const shot=async(page,name,selector)=>{
      if(!out)return;
      const opts={path:path.join(out,name+'.png'),animations:'disabled'};
      if(selector)await page.locator(selector).screenshot(opts);
      else await page.screenshot(opts);
    };
    const tooltip=async page=>{
      const el=page.locator('#track-tip');
      await el.waitFor({state:'visible'});
      const text=await el.innerText();
      assert(text.includes('首次出现')&&text.includes('最后出现')&&text.includes('号机位'));
      assert(!/undefined|NaN|[a-z]{2}/i.test(text),text);
      const r=await el.boundingBox(),size=page.viewportSize();
      assert(r.x>=0&&r.y>=0&&r.x+r.width<=size.width+1&&r.y+r.height<=size.height+1,JSON.stringify({r,size}));
      return text;
    };
    const bar=i=>p.locator('.lane .interval').nth(i);
    const check=async i=>{await bar(i).hover();return tooltip(p)};
    assert(available(demo));
    for(const id of [plaza,corridor,demo,'scout_3cam_b5','scout_plaza_b5','scout_corridor_b5'].filter(available)){
      const d=await get('/api/runs/'+id),stats=checkModel(d);
      await open(p,id);
      const legend=await p.locator('.track-key').innerText(),video=runs.find(r=>r.run_id===id).has_video;
      assert(legend.includes('行人编号'));
      assert.equal(legend.includes('播放位置'),video);
      assert.equal(legend.includes('记录空档'),Boolean(await p.locator('.record-gap').count()));
      const list=await p.locator('.track-key .key-camera').evaluateAll(els=>els.map(el=>[el.textContent,el.querySelector('i').style.getPropertyValue('--co')]));
      const colors=new Map(list);assert.equal(new Set(colors.values()).size,list.length);
      if(video)await shot(p,id+'_图例','.links');
      const count=await p.locator('.interval').count();
      assert.equal(count,2*Math.min(3,d.links.length));
      for(let j=0;j<count;j++){
        const link=d.links[Math.floor(j/2)],key=j%2?'dst':'src',cid=link[key+'_cam'],target=link[key+'_start_frame'];
        const el=bar(j),name=names[cid];
        assert.equal(await el.getAttribute('data-cam'),cid);
        assert.equal(await el.getAttribute('data-f'),String(target));
        assert.equal(await el.evaluate(e=>e.style.getPropertyValue('--co')),colors.get(name));
        assert.equal(await el.getAttribute('title'),null);
        const text=await check(j);
        assert(text.includes(name));
        const stats=R.intervalStats(d,link[key+'_key']);
        const ms=val=>Math.round(val*1000)/1000;
        assert(text.includes(ms(stats.span)+' 秒'),text);
        assert.equal(await el.locator('.record-gap').count(),stats.gaps.length);
        if(stats.gaps.length)assert(text.includes(ms(stats.recorded)+' 秒')&&text.includes('已扣除 '+stats.gaps.length+' 处'),text);
        else if(stats.recorded!=null)assert(text.includes('持续时长'));
        if(id===plaza&&j===2){
          for(const token of ['00:02.817','00:17.313','14.496 秒','11.577 秒','2.919 秒'])assert(text.includes(token));
          await shot(p,'广场_分段时间');
        }
        if(id===demo&&j===0)await shot(p,'合成_连续时间');
        await p.keyboard.press('Escape');
        await p.waitForSelector('#track-tip',{state:'hidden'});
        const label=p.locator('.route button').nth(j);
        await label.hover();assert.equal(await tooltip(p),text);
        if(video){
          await el.click();
          await p.waitForSelector('#frame-'+cid+'[data-frame="'+target+'"] img');
        }else{
          assert.equal(await el.getAttribute('data-action'),null);
          assert.equal(await el.getAttribute('aria-disabled'),'true');
        }
      }
      mark(id,{...stats,displayed:count,cameras:list,video});
    }
    const scene=available(plaza)?plaza:demo;
    await open(p,scene);
    await p.mouse.move(0,0);
    await p.locator('.route button').nth(1).focus();
    await p.keyboard.press('Tab');
    assert.equal(await p.evaluate(()=>document.activeElement.classList.contains('interval')),true);
    await tooltip(p);
    await p.keyboard.press('Escape');assert(!await p.isVisible('#track-tip'));
    await p.keyboard.press('Tab');await tooltip(p);
    await p.keyboard.press('Enter');await p.waitForSelector('#track-tip',{state:'hidden'});
    await check(1);await p.keyboard.press('f');await p.waitForSelector('html.cinema');
    assert(!await p.isVisible('#track-tip'));
    await p.keyboard.press('Escape');await p.waitForSelector('html:not(.cinema)');
    mark('键盘焦点、关闭、定位和专注模式','通过');
    const windows=[];
    for(const theme of ['light','dark']){
      if(theme==='dark'){
        await p.click('[data-action="theme"]:visible');
        assert.equal(await p.getAttribute('html','data-theme'),'dark');
      }
      for(const [width,height] of [[1366,768],[1920,1080],[1100,730],[965,720],[768,910],[600,720],[430,840],[390,844],[360,800],[320,650]]){
        await p.setViewportSize({width,height});
        await p.mouse.move(0,0);
        for(const i of [0,1,3])await check(i);
        const stats=await p.evaluate(()=>{
          const r=document.querySelector('.links').getBoundingClientRect();
          const legend=[...document.querySelectorAll('.path-head span,.path-head button,.path-head h2')];
          const clipped=legend.filter(e=>{
            const a=e.getBoundingClientRect();
            return a.width>0&&(a.right>r.right+1||a.left<r.left-1);
          }).map(e=>e.textContent);
          return {extra:document.documentElement.scrollWidth-innerWidth,clipped};
        });
        assert(stats.extra<=1&&!stats.clipped.length,JSON.stringify({theme,width,stats}));
        windows.push([theme,width,height]);
        if(width===390||width===1366)await shot(p,'图例_'+theme+'_'+width);
      }
    }
    mark('明暗主题与窗口尺寸',windows);
    const touch=await make({width:390,height:844},true);
    await open(touch,demo);
    const first=touch.locator('.interval').first();
    await first.scrollIntoViewIfNeeded();
    const start=await touch.inputValue('#timeline-slider');
    await first.dispatchEvent('pointerdown',{pointerType:'touch',bubbles:true,isPrimary:true});
    await tooltip(touch);
    await first.dispatchEvent('pointerup',{pointerType:'touch',bubbles:true,isPrimary:true});
    await first.dispatchEvent('click',{detail:1,bubbles:true,cancelable:true});
    assert.equal(await touch.inputValue('#timeline-slider'),start);
    await tooltip(touch);
    await shot(touch,'触屏_长按时间卡');
    await first.tap();
    await touch.waitForSelector('#frame-cam_01[data-frame="6"] img');
    assert(!await touch.isVisible('#track-tip'));
    mark('触屏长按查看与轻点定位','通过');
    assert.deepEqual(errors,[]);
    mark('结论','通过');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
