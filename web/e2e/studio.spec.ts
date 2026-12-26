import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { seconds, settled, watch } from './helpers';

test.describe('replay', () => {
  test.beforeEach(async ({ page }) => { await page.goto('replay'); await expect(page.locator('canvas')).toBeVisible(); await expect(page.getByRole('button', { name: 'Play', exact: true })).toBeEnabled(); });

  test('plays, pauses, restarts, and drives the table and chart from one clock', async ({ page }) => {
    const table = page.getByTestId('agents'), before = await table.innerText();
    await page.getByLabel('Playback speed').selectOption('4');
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    await expect.poll(() => seconds(page)).toBeGreaterThan(2);
    await page.getByRole('button', { name: 'Pause' }).click();
    const t = await seconds(page);
    expect(await table.innerText()).not.toBe(before);
    await page.waitForTimeout(400);
    expect(await seconds(page)).toBe(t);
    await page.getByRole('button', { name: 'Restart' }).click();
    expect(await seconds(page)).toBe(0);
    expect(await table.innerText()).toBe(before);
  });

  test('clicking the chart moves the timeline to the same moment', async ({ page }) => {
    const chart = page.getByRole('img', { name: /Distance to nearest/ }), box = (await chart.boundingBox())!;
    await chart.click({ position: { x: box.width / 2, y: box.height / 2 } });
    const end = parseFloat((await page.getByTestId('time').textContent())!.split('/')[1]), t = await seconds(page);
    expect(t / end).toBeGreaterThan(0.42); expect(t / end).toBeLessThan(0.55);
    expect(Number(await page.getByRole('slider', { name: 'Timeline' }).inputValue())).toBeCloseTo(t, 0);
  });

  test('events jump to the right state, and keys step and play', async ({ page }) => {
    const event = page.getByTestId('events').getByRole('button', { name: /(Interception|Breach), Intruder/ }).first();
    const [, at, kind, who] = /([\d.]+) s\s*(\w+), (Intruder \d)/.exec(await event.innerText())!;
    await event.click();
    expect(await seconds(page)).toBeCloseTo(+at, 0);
    await expect(page.getByTestId('agents').getByRole('row', { name: new RegExp(who) })).toContainText(kind);
    await page.getByRole('heading', { level: 1 }).click();
    const t = await seconds(page);
    await page.keyboard.press('ArrowLeft'); expect(await seconds(page)).toBeCloseTo(t - 0.5, 1);
    await page.keyboard.press('Space'); await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();
  });

  test('compares two policies on one seed, and the link restores the moment', async ({ page, context }) => {
    test.slow(); // two software-rendered 3D views
    await context.grantPermissions(['clipboard-read', 'clipboard-write']);
    await page.getByLabel('Compare with').selectOption('pursuit');
    await expect(page.locator('canvas')).toHaveCount(2);
    await page.getByRole('slider', { name: 'Timeline' }).fill('5');
    await page.getByRole('button', { name: 'Copy a link to this moment' }).click();
    const link = await page.evaluate(() => navigator.clipboard.readText());
    expect(link).toContain('vs=pursuit'); expect(link).toContain('t=5.0');
    await page.goto(link);
    await expect(page.locator('canvas')).toHaveCount(2);
    expect(await seconds(page)).toBe(5);
  });

  test('draws a non-blank scene and changes camera, layers and selection', async ({ page }) => {
    const shot = () => page.locator('canvas').screenshot();
    const first = await shot();
    await page.getByText('Top', { exact: true }).click();
    await expect.poll(async () => (await shot()).equals(first)).toBe(false);
    await page.getByText('Layers').click();
    await page.getByLabel('Sensor range').check();
    await page.getByRole('button', { name: 'Defender 2' }).click();
    await expect(page.getByRole('button', { name: 'Defender 2' })).toHaveAttribute('aria-pressed', 'true');
    const colours = await page.locator('canvas').evaluate((c: HTMLCanvasElement) => {
      const o = document.createElement('canvas'); o.width = o.height = 64; const g = o.getContext('2d')!; g.drawImage(c, 0, 0, 64, 64);
      const d = g.getImageData(0, 0, 64, 64).data, s = new Set<number>(); for (let i = 0; i < d.length; i += 4) s.add(d[i] << 16 | d[i + 1] << 8 | d[i + 2]); return s.size;
    });
    expect(colours).toBeGreaterThan(20);
  });

  test('exports a screenshot, telemetry and the full replay', async ({ page }) => {
    const save = async (name: string | RegExp) => { const d = page.waitForEvent('download'); await page.getByRole(name === 'Replay JSON' ? 'link' : 'button', { name }).click(); const f = await d; return [f.suggestedFilename(), await readFile(await f.path())] as const; };
    const [png, image] = await save('Save a screenshot');
    expect(png).toMatch(/\.png$/); expect(image.subarray(1, 4).toString()).toBe('PNG');
    const [, csv] = await save('Telemetry CSV'), [, json] = await save('Replay JSON');
    const replay = JSON.parse(json.toString()), rows = csv.toString().trim().split('\n');
    expect(rows).toHaveLength(replay.track.step.length + 1);
  });

  test('bookmarks a moment for the next visit', async ({ page }) => {
    await page.getByRole('slider', { name: 'Timeline' }).fill('3');
    await page.getByRole('button', { name: /^Bookmark 3\.0/ }).click();
    await page.reload();
    await page.getByRole('button', { name: '3.0 s', exact: true }).click();
    expect(await seconds(page)).toBe(3);
  });
});

test('an unknown replay or page explains itself', async ({ page }) => {
  await page.goto('replay?id=nope');
  await expect(page.getByRole('alert')).toContainText('no replay called');
  await page.getByRole('button', { name: /try again/i }).click();
  await expect(page.locator('canvas')).toBeVisible();
  expect((await page.goto('nonsense'))!.status()).toBe(404);
  await expect(page.getByRole('heading', { name: 'Page not found' })).toBeVisible();
});

test('a failed request shows an error that retrying fixes', async ({ page }) => {
  let down = true;
  await page.route('**/api/models', (r) => (down ? r.fulfill({ status: 500, body: '{}' }) : r.continue()));
  await page.goto('models');
  await expect(page.getByRole('alert')).toBeVisible();
  down = false;
  await page.getByRole('button', { name: /try again/i }).click();
  await expect(page.getByRole('table')).toBeVisible();
});

test('works without WebGL: the replay falls back to a plan view', async ({ page }) => {
  await page.addInitScript(() => { const get = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, k: string, ...a: unknown[]) { return /webgl/.test(k) ? null : (get as (...x: unknown[]) => unknown).call(this, k, ...a); } as typeof get; });
  await page.goto('replay');
  await expect(page.getByRole('img', { name: /^Top-down/ })).toBeVisible();
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect.poll(() => seconds(page)).toBeGreaterThan(1);
});

test('analytics: runs toggle, warnings appear, CSV downloads', async ({ page }) => {
  const problems = watch(page);
  await page.goto('analytics'); await settled(page);
  await expect(page.getByText('one training seed per recipe')).toBeVisible();
  await page.locator('fieldset', { hasText: '12k warm start' }).getByRole('checkbox').first().check();
  await expect(page.getByText(/different budgets, reward shaping and starting weights/)).toBeVisible();
  await expect(page).toHaveURL(/runs=.*ippo-dagger-12k/);
  const file = page.waitForEvent('download');
  await page.getByRole('link', { name: 'IPPO 250k validation' }).click();
  expect((await readFile(await (await file).path())).toString().split('\n')[0]).toContain('weighted_protection_score');
  expect(problems).toEqual([]);
});

test('models: search, open one, and see where it came from', async ({ page }) => {
  await page.goto('models');
  await page.getByLabel('Search').fill('mappo v3');
  await expect(page.locator('tbody tr')).toHaveCount(1);
  await page.locator('tbody tr').getByRole('button').first().click();
  await expect(page.getByText('SHA-256').last()).toBeVisible();
  await expect(page.locator('a[href$=".pt"]')).toHaveCount(0);
});

test('lab: a trained network clears a layout, and Q-learning learns in the browser', async ({ page }) => {
  const problems = watch(page);
  await page.goto('lab?tab=play');
  await page.getByRole('slider', { name: 'Steps per second' }).fill('20');
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect(page.getByText(/Cleared in \d+ steps/)).toBeVisible();
  await page.getByText('Train live').click();
  await page.getByRole('slider', { name: 'Episodes' }).fill('1500');
  await page.getByRole('button', { name: 'Start training' }).click();
  const done = page.getByText(/^Finished\. From \d+% collected before training to \d+% after/);
  await expect(done).toBeVisible({ timeout: 45_000 });
  const [a, b] = (await done.innerText()).match(/\d+/g)!.map(Number);
  expect(b).toBeGreaterThan(a);
  expect(problems).toEqual([]);
});
