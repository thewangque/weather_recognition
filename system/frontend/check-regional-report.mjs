import { pathToFileURL } from 'node:url'
import { homedir } from 'node:os'
import { join } from 'node:path'
import assert from 'node:assert/strict'
const { chromium } = await import('playwright').catch(() => import(pathToFileURL(join(homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs')).href))
const browser = await chromium.launch({ channel: 'msedge', headless: true })
const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } })
const errors = []
page.on('pageerror', e => errors.push(e.message))
let completed
page.on('response', async response => {
  if (/\/api\/jobs\/[^/]+\/$/.test(new URL(response.url()).pathname) && response.ok()) {
    const value = await response.json()
    if (value.state === 'completed') completed = value.result
  }
})
try {
  const base = process.env.FRONTEND_URL || 'http://127.0.0.1:5173/'
  for (let i = 0; i < 40; i++) {
    try { if ((await page.request.get(new URL('/api/health/', base).href)).ok()) break } catch {}
    await new Promise(resolve => setTimeout(resolve, 500))
  }
  await page.goto(base, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => document.querySelector('.radar-stage img')?.naturalWidth > 0)
  await page.getByLabel('Query location', { exact: true }).selectOption('340100')
  await page.getByLabel('Query time', { exact: true }).selectOption('2026-10-20T14:12:00')
  await page.getByRole('button', { name: 'Query', exact: true }).click()
  await page.getByRole('heading', { name: 'Regional rainfall report for \u5408\u80a5\u5e02', exact: true }).waitFor({ timeout: 120000 })
  const report = page.getByRole('article', { name: 'Regional rainfall report', exact: true })
  assert.equal(await report.locator('.report-section').count(), 3)
  assert.ok((await report.locator('.report-meta').innerText()).includes('2026-10-20 14:12:00'))
  assert.equal(await report.locator('.report-metrics>div').count(), 4)
  await report.getByText('Observation and tile details', { exact: true }).click()
  assert.ok((await report.locator('.report-observation').innerText()).includes('960 × 859'))
  await page.locator('.conversation').evaluate(element => { element.scrollTop = 0 })
  await page.screenshot({ path: 'system/test/regional-report-desktop.png', fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.screenshot({ path: 'system/test/regional-report-mobile.png', fullPage: true })
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false)
  assert.deepEqual(errors, [])
  assert.equal(completed.report.observation_time, '2026-10-20T14:12:00')
  assert.equal(completed.report.rainfall_class, completed.recognition.rainfall_class)
  console.log('PASS report title, time, three sections, factual metrics, spatial records, mobile layout; source:', completed.answer_source)
} finally { await browser.close() }
