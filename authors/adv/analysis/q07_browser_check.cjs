// Use the project's existing bundled Playwright runtime, entirely offline.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

(async()=>{
  const root=path.resolve(__dirname,'..');
  const output=path.join(root,'output/q07-waveforms');
  const qa=path.join(root,'output/playwright/q07');
  fs.mkdirSync(qa,{recursive:true});
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--disable-background-networking','--disable-component-update','--disable-sync']});
  try {
    const context=await browser.newContext({viewport:{width:1100,height:1000},offline:true});
    const page=await context.newPage();
    const errors=[],requests=[];
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('request',r=>{if(/^https?:/i.test(r.url()))requests.push(r.url())});
    await page.goto(pathToFileURL(path.join(output,'index.html')).href);
    await page.locator('#q7-estimates tr').first().waitFor();
    const primary=await page.locator('#q7-estimates').innerText();
    for(const value of ['7.79%','18.65%','25.39%'])if(!primary.includes(value))throw Error('Primary readout: '+value);
    await page.locator('#q7-alternate').click();
    const alternate=await page.locator('#q7-estimates').innerText();
    for(const value of ['24.30%','25.66%','40.89%'])if(!alternate.includes(value))throw Error('Alternate readout: '+value);
    if(!(await page.locator('#q7-comparison').innerText()).includes('15.23'))throw Error('Paired comparison');
    await page.locator('#q7-cutoff').focus();await page.keyboard.press('ArrowRight');
    if(!(await page.locator('#q7-cutoff-value').innerText()).includes('0.46'))throw Error('Keyboard cutoff control');
    await page.locator('#q7-primary').click();
    await page.locator('#q7-mouse').selectOption('14');await page.locator('#q7-area').selectOption('1');
    await page.locator('#q7-unit').selectOption('250');
    if(!(await page.locator('#q7-unit-detail').innerText()).includes('Unclassifiable'))throw Error('Excluded unit treatment');
    await page.locator('#q7-mouse').selectOption('1');await page.locator('#q7-area').selectOption('2');
    await page.locator('#q7-unit').selectOption('713');
    const detail=await page.locator('#q7-unit-detail').innerText();
    if(!detail.includes('Narrow-waveform proxy')||!detail.includes('Area 2 · cluster 713'))throw Error('Recorded unit readout: '+detail);
    await page.locator('img').evaluateAll(images=>images.forEach(im=>im.loading='eager'));
    await page.evaluate(()=>Promise.all(Array.from(document.images).map(im=>im.decode())));
    await page.locator('header').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(qa,'desktop.png')});
    await page.locator('#q7-wave-container').screenshot({path:path.join(qa,'waveform-inspector.png')});
    await page.setViewportSize({width:375,height:1000});
    await page.locator('header').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(qa,'mobile.png')});
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    const invalidGeometry=await page.locator('svg').evaluateAll(s=>s.some(el=>/NaN|Infinity/.test(el.outerHTML)));
    if(overflow||invalidGeometry||errors.length||requests.length)throw Error(JSON.stringify({overflow,invalidGeometry,errors,requests}));
    const result={offline:true,externalRequests:requests,errors,overflow,invalidGeometry,
      primaryReadout:primary,alternateReadout:alternate,keyboardCutoff:true,
      excludedUnitCorrect:true,recordedUnitDetail:detail,decodedFigureImages:await page.locator('figure img').count(),
      desktopViewport:[1100,1000],mobileViewport:[375,1000]};
    fs.writeFileSync(path.join(output,'browser_checks.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result,null,2));
  } finally {await browser.close()}
})().catch(error=>{console.error(error);process.exit(1)});
