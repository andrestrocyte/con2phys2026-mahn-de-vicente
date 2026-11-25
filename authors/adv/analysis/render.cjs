// The same local document supplies both the browser edition and the print edition.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');
async function main() {
  const root = path.resolve(process.argv[2] || path.join(__dirname,'..'));
  const output = path.join(root,'output');
  const qa = path.join(root,'tmp','pdfs');
  fs.mkdirSync(qa,{recursive:true});
  const browser = await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-component-update','--disable-sync']});
  const context = await browser.newContext({viewport:{width:1200,height:980},deviceScaleFactor:1,offline:true});
  const page = await context.newPage();
  const errors=[], requests=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/i.test(r.url()))requests.push(r.url())});
  await page.goto(pathToFileURL(path.join(output,'con2phys-micropaper.html')).href);
  await page.locator('select.mouse').selectOption('12');
  if(await page.locator('.subject.selected[data-mouse="12"]').count()!==1)throw Error('Mouse selector');
  await page.locator('select.mouse').selectOption('0');
  await page.screenshot({path:path.join(qa,'desktop.png')});
  await page.locator('#jump').selectOption('s6');
  await page.waitForFunction(()=>location.hash==='#s6');
  await page.emulateMedia({media:'print',reducedMotion:'reduce'});
  await page.pdf({path:path.join(output,'pdf','con2phys-micropaper.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true});
  const layout = await page.locator('.sheet').evaluateAll(els=>els.map(e=>({id:e.id,height:e.getBoundingClientRect().height})));
  await page.emulateMedia({media:'screen',reducedMotion:'reduce'});
  await page.setViewportSize({width:390,height:844});await page.goto(pathToFileURL(path.join(output,'con2phys-micropaper.html')).href);
  await page.screenshot({path:path.join(qa,'mobile.png')});
  const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  if(overflow || errors.length || requests.length)throw Error(JSON.stringify({overflow,errors,requests}));
  console.log(JSON.stringify({layout,offline:true,overflow,errors,requests}));
  await browser.close();
}
main().catch(e=>{console.error(e);process.exit(1)});
