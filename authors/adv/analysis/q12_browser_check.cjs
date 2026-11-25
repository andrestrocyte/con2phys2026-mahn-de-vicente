// Use the established bundled Playwright runtime; no network or server.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

(async()=>{
  const root=path.resolve(__dirname,'..'), output=path.join(root,'output/q12-decoding');
  const qa=path.join(root,'output/playwright/q12');fs.mkdirSync(qa,{recursive:true});
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--disable-background-networking','--disable-component-update','--disable-sync']});
  try {
    const context=await browser.newContext({viewport:{width:1100,height:1000},offline:true});
    const page=await context.newPage(), errors=[], requests=[];
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('request',r=>{if(/^https?:/i.test(r.url()))requests.push(r.url())});
    await page.goto(pathToFileURL(path.join(output,'index.html')).href);
    const primary=await page.locator('#q12-cohort').innerText();
    for(const value of ['47.12%','67.82%','61.44%'])if(!primary.includes(value))throw Error('Primary cohort: '+value);
    await page.locator('#q12-mouse').selectOption('17');
    const singleton=await page.locator('#q12-confusion').innerText();
    const singletonNote=await page.locator('#q12-detail').innerText();
    if(!singleton.includes('C=1 (1 trials)')||!singletonNote.includes('no training example'))throw Error('Sparse label visibility');
    const diagonal=await page.locator('#q12-confusion tbody tr').nth(1).locator('td').nth(1).innerText();
    if(diagonal!=='0.0%')throw Error('Unseen class cannot be predicted');
    await page.locator('#q12-condition').selectOption('common_labels');
    if(await page.locator('#q12-confusion tbody tr').count()!==2)throw Error('Common labels must have 2 rows');
    if(!(await page.locator('#q12-score').innerText()).includes('50.0%'))throw Error('Two-class chance');
    const checked=[];
    // Exercise all 378 selectors and compare displayed values to embedded source records.
    for(let m=1;m<=18;m++){
      await page.locator('#q12-mouse').selectOption(String(m));
      const conditions=await page.locator('#q12-condition option').evaluateAll(es=>es.map(e=>e.value));
      for(const c of conditions){
        await page.locator('#q12-condition').selectOption(c);
        for(let e=0;e<3;e++){
          await page.locator('#q12-epoch').selectOption(String(e));
          const expected=await page.evaluate(({m,c,e})=>JSON.parse(document.getElementById('q12-data').textContent).scores.find(r=>r.mouse===m&&r.condition===c&&r.epoch===e),{m,c,e});
          const displayed=await page.locator('#q12-score').innerText();
          if(!displayed.includes(`Balanced accuracy ${expected.balanced_accuracy.toFixed(2)}%`))throw Error('Score mismatch');
          if(await page.locator('#q12-confusion tbody tr').count()!==expected.n_labels)throw Error('Class count');
          checked.push([m,c,e]);
        }
      }
    }
    await page.locator('#q12-mouse').selectOption('1');
    await page.locator('#q12-condition').selectOption('full_epoch');
    await page.locator('#q12-epoch').selectOption('1');
    await page.locator('img').evaluateAll(images=>images.forEach(im=>im.loading='eager'));
    await page.evaluate(()=>Promise.all(Array.from(document.images).map(im=>im.decode())));
    const imageCount=await page.locator('figure img').count();if(imageCount!==6)throw Error('Figure images');
    await page.locator('header').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(qa,'desktop.png')});
    await page.locator('#q12-confusion').screenshot({path:path.join(qa,'confusion-inspector.png')});
    const desktopOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    await page.setViewportSize({width:375,height:1000});
    await page.locator('header').scrollIntoViewIfNeeded();await page.screenshot({path:path.join(qa,'mobile.png')});
    const mobileOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    if(desktopOverflow||mobileOverflow||errors.length||requests.length)throw Error(JSON.stringify({desktopOverflow,mobileOverflow,errors,requests}));
    const result={offline:true,externalRequests:requests,errors,desktopOverflow,mobileOverflow,
      primaryReadout:primary,selectorCombinationsChecked:checked.length,singletonLabelCorrect:true,
      chanceChangesWithClassCount:true,decodedFigureImages:imageCount,desktopViewport:[1100,1000],mobileViewport:[375,1000]};
    fs.writeFileSync(path.join(output,'browser_checks.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result,null,2));
  } finally {await browser.close()}
})().catch(error=>{console.error(error);process.exit(1)});
