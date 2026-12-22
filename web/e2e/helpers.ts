import { expect, type Page } from '@playwright/test';

export const PAGES = [
  ['', 'Three drones learn'], ['replay', 'Replay'], ['analytics', 'Training analytics'], ['evaluation', 'Evaluation'],
  ['models', 'Model registry'], ['lab', 'Learning lab'], ['lab?tab=play', 'Learning lab'], ['lab?tab=train', 'Learning lab'], ['lab?tab=results', 'Learning lab'], ['methodology', 'Methodology'],
] as const;

/** Collects anything a user would call broken: script errors, console errors, failed or off-prefix requests. */
export function watch(page: Page) {
  const problems: string[] = [];
  page.on('pageerror', (e) => problems.push(`error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  page.on('response', (r) => { if (r.status() >= 400) problems.push(`${r.status()} ${r.url()}`); });
  page.on('request', (r) => { const u = new URL(r.url()); if (u.protocol.startsWith('http') && !u.pathname.startsWith('/guardianswarm/')) problems.push(`outside the subpath: ${u.href}`); });
  return problems;
}
export async function settled(page: Page) {
  await page.waitForLoadState('networkidle');
  await expect(page.getByText(/^(Loading|Opening|Preparing)/)).toHaveCount(0);
}
export const seconds = async (page: Page) => parseFloat((await page.getByTestId('time').textContent())!);
