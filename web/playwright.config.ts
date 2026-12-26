import { defineConfig } from '@playwright/test';

// Tests run against a production build at the production subpath.
//   npm run build && npm run e2e                                       starts the API itself (needs requirements-server.txt)
//   GS_E2E_URL=http://127.0.0.1:8600/guardianswarm/ npm run e2e        tests a running container
const url = process.env.GS_E2E_URL ?? 'http://127.0.0.1:8611/guardianswarm/';
const gl = { args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }; // software WebGL, so CI needs no GPU

export default defineConfig({
  testDir: 'e2e',
  fullyParallel: true,
  workers: process.env.CI ? 2 : 3,
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  forbidOnly: !!process.env.CI,
  reporter: [['list']],
  use: { baseURL: url, launchOptions: gl, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true }, testMatch: /pages\.spec/ },
  ],
  webServer: process.env.GS_E2E_URL ? undefined : {
    command: `${process.env.GS_PYTHON ?? 'python3'} -m uvicorn server.app:app --port 8611 --log-level warning`,
    cwd: '..', url: `${url}api/ready`, timeout: 30_000,
    env: { GS_BASE_PATH: '/guardianswarm', GS_WEB_DIR: 'web/dist', GS_RATE_PER_MINUTE: '100000', GS_DATA_DIR: process.env.GS_DATA_DIR ?? 'data/studio' },
  },
});
