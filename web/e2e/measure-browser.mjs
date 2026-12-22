// Browser-side cost of each page: bytes transferred, JS heap and (for the replay) frame rate.
//   node e2e/measure-browser.mjs http://127.0.0.1:8600/guardianswarm/ > browser.json
// Headless Chromium with software WebGL (SwiftShader), so frame rates are a pessimistic floor, not a real GPU's.
import { chromium } from '@playwright/test';

const base = process.argv[2] ?? 'http://127.0.0.1:8600/guardianswarm/';
const pages = ['', 'replay', 'analytics', 'evaluation', 'models', 'lab?tab=play', 'methodology'];
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--enable-precise-memory-info'] });
const out = { browser: `Chromium ${browser.version()} headless, software WebGL`, viewport: '1440x900', pages: [] };
for (const path of pages) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  let bytes = 0, requests = 0;
  page.on('response', async (r) => { requests++; try { bytes += Number((await r.allHeaders())['content-length'] ?? (await r.body()).length); } catch { /* aborted */ } });
  const t = Date.now();
  await page.goto(base + path, { waitUntil: 'networkidle' });
  const loadMs = Date.now() - t;
  let fps = null;
  if (path === 'replay') {
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    fps = await page.evaluate(() => new Promise((done) => { let n = 0; const s = performance.now(); const f = () => { n++; if (performance.now() - s < 5000) requestAnimationFrame(f); else done(Math.round(n / 5)); }; requestAnimationFrame(f); }));
  }
  const heap = await page.evaluate(() => performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null);
  out.pages.push({ page: '/' + path, load_ms: loadMs, requests, transferred_kb: Math.round(bytes / 1024), js_heap_mib: heap, ...(fps != null && { frames_per_second_software_gl: fps }) });
  await context.close();
}
await browser.close();
console.log(JSON.stringify(out, null, 1));
