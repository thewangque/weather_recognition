import { pathToFileURL } from 'node:url'
import { homedir } from 'node:os'
import { join } from 'node:path'
const { chromium } = await import('playwright').catch(()=>import(pathToFileURL(join(homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs')).href))
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
const server=spawn(process.execPath,['node_modules/vite/bin/vite.js','--host','127.0.0.1','--port','5181','--strictPort'],{cwd:'system/frontend',windowsHide:true,stdio:['ignore','pipe','pipe']})
await new Promise((resolve,reject)=>{server.stdout.on('data',chunk=>{if(String(chunk).includes('ready'))resolve()});server.once('error',reject);server.once('exit',code=>reject(new Error(`Vite exited: ${code}`)))})
const answer=JSON.parse(readFileSync('system/test/weather-answer-smoke.json','utf8'))
const data = Object.fromEntries(['350200','340100'].map(code=>[code,JSON.parse(readFileSync(`system/test/weather-${code}.json`,'utf8'))]))
const browser = await chromium.launch({channel:'msedge',headless:true})
const errors=[]
const page = await browser.newPage({viewport:{width:1440,height:1050},deviceScaleFactor:1})
try {
page.on('pageerror',error=>errors.push(error.message))
page.on('console',message=>{if(message.type()==='error')console.log('CONSOLE',message.text())})
page.on('requestfailed',request=>console.log('REQUEST_FAILED',request.url(),request.failure()?.errorText))
page.on('response',response=>{if(response.status()>=400)console.log('HTTP',response.status(),response.url())})
await page.route('**/api/**', async route=>{
 const url=new URL(route.request().url())
 if(!url.pathname.startsWith('/api/')) return route.continue()
 if(url.pathname.endsWith('/questions/')) return route.fulfill({status:202,json:{id:'test-answer',state:'queued'}})
 if(url.pathname.endsWith('/jobs/test-answer/')) return route.fulfill({json:{state:'completed',result:answer}})
 if(url.pathname.includes('/assets/')) return route.fulfill({status:200,contentType:'image/png',body:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jF9sAAAAASUVORK5CYII=','base64')})
 if(url.pathname.endsWith('/health/')) return route.fulfill({json:{status:'ok'}})
 if(url.pathname.endsWith('/weather/cities/')) return route.fulfill({json:{cities:Object.values(data).map(row=>row.city)}})
 if(url.pathname.endsWith('/weather/forecast/')) {
  const city=url.searchParams.get('city')
  if(city==='\u6d4b\u8bd5\u9519\u8bef') return route.fulfill({status:503,json:{error:'The weather service is temporarily unavailable. Try again later.'}})
  return route.fulfill({json:/\u5408\u80a5|340100/.test(city)?data['340100']:data['350200']})
 }
 return route.fulfill({status:404,json:{error:'Not found'}})
})
await page.goto('http://127.0.0.1:5181/')
page.setDefaultTimeout(8000)
await page.getByRole('heading',{name:'\u53a6\u95e8\u5e02',exact:true}).waitFor()
assert.equal(await page.locator('.forecast-day').count(),7)
assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
await page.screenshot({path:'system/test/weather-platform-desktop.png',fullPage:true})
await page.screenshot({path:'system/test/weather-home.png'})
await page.getByRole('button',{name:'Next 24 hours',exact:true}).click()
assert.equal(await page.locator('.hourly-scroll>div').count(),24)
await page.getByRole('button',{name:'Hefei',exact:true}).click()
await page.getByRole('heading',{name:'\u5408\u80a5\u5e02',exact:true}).waitFor()
await page.getByRole('button',{name:'Seven days',exact:true}).click()
await page.setViewportSize({width:390,height:844})
assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
await page.screenshot({path:'system/test/weather-platform-mobile.png',fullPage:true})
await page.getByLabel('Select forecast city').fill('\u6d4b\u8bd5\u9519\u8bef')
await page.getByRole('button',{name:'Get forecast',exact:true}).click()
await page.getByRole('alert').filter({hasText:'weather service is temporarily unavailable'}).waitFor()
assert.equal(await page.locator('.current-weather').count(),0)
await page.getByRole('button',{name:'Xiamen',exact:true}).click()
await page.getByRole('heading',{name:'\u53a6\u95e8\u5e02',exact:true}).waitFor()
await page.getByLabel('Enter a city or rainfall question').fill('2026\u5e7410\u670820\u65e514\u70b912\u5206\u5408\u80a5\u96e8\u5927\u4e0d\u5927？')
await page.getByRole('button',{name:'Send',exact:true}).click()
await page.locator('.chat-advice').waitFor()
assert.equal(await page.locator('.answer-text').innerText(),answer.summary)
assert.ok((await page.locator('.chat-scope').innerText()).includes('\u5386\u53f2\u96f7\u8fbe\u56fe'))
assert.ok((await page.locator('.chat-time').innerText()).includes('2026-10-20'))
assert.deepEqual(errors,[])
} catch(error) {console.log('UI_ERRORS',JSON.stringify(errors));console.log('UI_TEXT',(await page.locator('body').innerText()).slice(0,1800));await page.screenshot({path:'system/test/weather-ui-failure.png',fullPage:true});throw error} finally {await browser.close();server.kill()}
console.log('PASS: desktop/mobile layout, 7-day and 24-hour tabs, city switch, error/recovery, answer/advice rendering, no overflow or runtime errors')
