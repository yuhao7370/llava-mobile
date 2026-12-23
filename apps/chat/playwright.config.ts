import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  fullyParallel: false,
  workers: 1,
  timeout: 25000,
  expect: { timeout: 7000 },
  use: { baseURL: 'http://127.0.0.1:1420', channel: 'chrome', viewport: { width: 1280, height: 900 }, screenshot: 'only-on-failure' },
  outputDir: '../../.dev/ui-test-results',
  webServer: { command: 'npm run dev', url: 'http://127.0.0.1:1420', reuseExistingServer: !process.env.CI, timeout: 20000 },
});
