import { chromium, expect } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const root = path.resolve('../..');
const images = path.join(root, 'docs/ui-screenshots');
await mkdir(images, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const records = [];
try {
  const page = await browser.newPage({ viewport: { width: 393, height: 852 }, deviceScaleFactor: 1 });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 44, bottom: 34, left: 0, right: 0 } });
  await page.goto('http://127.0.0.1:1420');
  await page.getByRole('button', { name: '打开示例对话' }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(images, 'mobile-safe-area.png') });
  records.push({ name: 'portrait-safe-area', header: await page.locator('.chat-header').boundingBox(), composer: await page.locator('.composer').boundingBox() });
  await page.setViewportSize({ width: 640, height: 360 });
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 0, bottom: 24, left: 52, right: 24 } });
  await expect.poll(async () => (await page.locator('.chat-header').boundingBox()).x).toBe(52);
  await page.screenshot({ animations: 'disabled', path: path.join(images, 'mobile-landscape-safe-area.png') });
  records.push({ name: 'landscape-safe-area', header: await page.locator('.chat-header').boundingBox(), composer: await page.locator('.composer').boundingBox() });
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 0, bottom: 0, left: 0, right: 0 } });
  await page.setViewportSize({ width: 1280, height: 560 });
  await page.getByRole('button', { name: '新建对话', exact: true }).click();
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await page.locator('input[type=file]').setInputFiles(path.resolve('public/example-pier.png'));
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('请帮我描述这张图片。\n保留图片和多行草稿，输入框按可见高度调整。\n'.repeat(4));
  await page.getByRole('button', { name: '模拟键盘', exact: true }).click();
  const composer = await page.locator('.composer').boundingBox();
  const keyboard = await page.locator('.simulated-keyboard').boundingBox();
  expect(composer.y + composer.height).toBeLessThanOrEqual(keyboard.y);
  await page.screenshot({ animations: 'disabled', path: path.join(images, 'mobile-short-keyboard.png') });
  records.push({ name: 'short-preview-with-attachment', composer, keyboard });
  await writeFile(path.join(root, '.dev/mobile-viewport-layout.json'), JSON.stringify({ timestamp: new Date().toISOString(), scope: 'Desktop Chrome safe-area emulation and phone preview, not an Android device', records }, null, 2));
  console.log(JSON.stringify(records));
} finally { await browser.close(); }
