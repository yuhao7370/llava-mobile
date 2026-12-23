import { chromium, expect } from '@playwright/test';
import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import { seedHistory } from '../tests/helpers/history.mjs';

const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage({ baseURL: 'http://127.0.0.1:1420', viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' });
  await seedHistory(page, 40);
  await page.waitForTimeout(300);
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Performance.enable');
  const before = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(m => [m.name, m.value]));
  const samples = await page.evaluate(async () => {
    const field = document.querySelector('textarea');
    const setValue = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
    const samples = []; field.focus();
    for (let i = 0; i < 24; i++) {
      const started = performance.now();
      setValue.call(field, `render sample ${i}`);
      field.dispatchEvent(new Event('input', { bubbles: true }));
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      samples.push(performance.now() - started);
    }
    return samples;
  });
  const after = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(m => [m.name, m.value]));
  await page.waitForTimeout(300);
  await page.reload();
  await expect(page.getByRole('textbox', { name: '消息', exact: true })).toHaveValue('render sample 23');
  const sorted = [...samples].sort((a, b) => a - b);
  const record = { timestamp: new Date().toISOString(), browser: browser.version(), node: process.version,
    scope: 'Local Vite development build, isolated Chrome profile, 40 completed turns / 80 messages / 40 Markdown tables, 24 draft updates. Not a phone FPS benchmark.',
    medianUpdateMs: sorted[Math.floor(sorted.length / 2)], p95UpdateMs: sorted[Math.floor(sorted.length * .95)],
    scriptMs: (after.ScriptDuration - before.ScriptDuration) * 1000,
    taskMs: (after.TaskDuration - before.TaskDuration) * 1000,
    layoutMs: (after.LayoutDuration - before.LayoutDuration) * 1000, samplesMs: samples };
  const destination = path.resolve('../../.dev', `rendering-${process.argv[2] || 'current'}.json`);
  await writeFile(destination, JSON.stringify(record, null, 2));
  console.log(JSON.stringify(record));
} finally { await browser.close(); }
