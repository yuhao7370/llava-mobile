import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';

const directory = path.resolve('../../docs/ui-screenshots');
await mkdir(directory, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  await page.goto('http://127.0.0.1:1420');
  await page.getByRole('heading', { level: 1 }).waitFor();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'desktop-home.png') });
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'phone-home.png') });
  await page.getByRole('button', { name: '返回桌面' }).click();
  await page.getByRole('button', { name: '打开示例对话' }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'desktop-chat.png') });
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await page.locator('.messages-scroll').evaluate(element => { element.scrollTop = 0; });
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'phone-preview.png') });
  await page.getByRole('button', { name: '模拟键盘', exact: true }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'phone-keyboard.png') });
  await page.getByRole('button', { name: '返回桌面' }).click();
  await page.getByRole('button', { name: '设置', exact: true }).click();
  await page.getByRole('button', { name: '深色', exact: true }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'dark-settings.png') });
  await page.getByRole('button', { name: '关闭设置' }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'desktop-dark.png') });
  await page.setViewportSize({ width: 393, height: 852 });
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'mobile-dark.png') });
  await page.getByRole('button', { name: '打开侧栏' }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'mobile-drawer.png') });
  await page.getByRole('button', { name: '设置', exact: true }).click();
  await page.getByRole('button', { name: '浅色', exact: true }).click();
  await page.getByRole('button', { name: '关闭设置' }).click();
  await page.getByRole('button', { name: '收起侧栏' }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(directory, 'mobile-chat.png') });
  console.log(directory);
} finally { await browser.close(); }
