import { chromium, expect } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdir, writeFile, readFile } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { createHash } from 'node:crypto';

const root = path.resolve('../..');
const binary = process.argv[2] || path.join(root, '.cache/cargo-target/debug/llava-chat.exe');
const binarySha256 = createHash('sha256').update(await readFile(binary)).digest('hex');
const evidence = path.join(root, '.dev/native-ui-check', String(Date.now()));
await mkdir(evidence, { recursive: true });
const port = await new Promise((resolve, reject) => {
  const server = net.createServer(); server.on('error', reject);
  server.listen(0, '127.0.0.1', () => { const address = server.address(); server.close(() => resolve(address.port)); });
});
const child = spawn(binary, [], { windowsHide: true, stdio: 'ignore', env: {
  ...process.env, LLAVA_UI_DATA_DIR: path.join(evidence, 'data'),
  LLAVA_UI_QA_MODE: '1',
  WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${port} --remote-debugging-address=127.0.0.1`,
} });
let browser;
try {
  let connected = false;
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`Native app exited: ${child.exitCode}`);
    try { const response = await fetch(`http://127.0.0.1:${port}/json/version`); if (response.ok) { connected = true; break; } } catch {}
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  if (!connected) throw new Error('WebView2 debug endpoint did not appear');
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  const page = browser.contexts()[0].pages()[0];
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible({ timeout: 15000 });
  const origin = new URL(page.url());
  if (origin.hostname !== 'tauri.localhost') throw new Error(`Built app depends on development server: ${page.url()}`);
  const info = await page.evaluate(() => window.__TAURI_INTERNALS__.invoke('get_app_info'));
  const identifier = await page.evaluate(() => window.__TAURI_INTERNALS__.invoke('plugin:app|identifier'));
  if (identifier !== 'dev.llava.localchat') throw new Error(`Unexpected desktop application identifier: ${identifier}`);
  if (info.platform !== 'windows' || info.mode !== 'ui-preview' || path.resolve(info.dataDirectory) !== path.join(evidence, 'data')) throw new Error('Unexpected native bridge result');
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-desktop.png') });
  await page.locator('input[type=file]').setInputFiles(path.resolve('public/example-pier.png'));
  await expect(page.getByRole('button', { name: '移除图片' })).toBeVisible();
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('原生窗口交互检查');
  await page.getByRole('button', { name: '发送消息', exact: true }).click();
  // Cancel while the request is pending. Waiting for fixture wording races
  // completion when the intentionally concise demonstration reply is short.
  await page.getByRole('button', { name: '停止生成' }).click();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: evidence, eventsEnabled: true });
  await page.getByRole('button', { name: '当前对话选项' }).click();
  const downloadPromise = page.waitForEvent('download', { timeout: 10000 });
  await page.getByRole('button', { name: '导出文字记录' }).click();
  const download = await downloadPromise;
  const failure = await download.failure();
  if (failure) throw new Error(`Native download failed: ${failure}`);
  // The CDP override routes WebView2 downloads directly to this E: directory;
  // Playwright's usual temporary artifact path is not used in this mode.
  const downloadPath = path.join(evidence, path.basename(download.suggestedFilename()));
  if (!(await readFile(downloadPath, 'utf8')).includes('原生窗口交互检查')) throw new Error('Exported text did not match conversation');
  await page.waitForTimeout(300);
  await page.reload();
  await expect(page.getByText('原生窗口交互检查', { exact: true }).last()).toBeVisible();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '设置', exact: true }).click();
  await expect(page.getByTestId('native-info')).toContainText('Tauri · windows · v0.6.0');
  await page.getByRole('button', { name: '深色', exact: true }).click();
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-settings.png') });
  await page.getByRole('button', { name: '关闭设置' }).click();
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await page.getByRole('button', { name: '430', exact: true }).click();
  await page.getByRole('button', { name: '模拟键盘', exact: true }).click();
  await expect(page.getByRole('textbox', { name: '消息', exact: true })).toBeVisible();
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-phone-keyboard.png') });
  if (createHash('sha256').update(await readFile(binary)).digest('hex') !== binarySha256) throw new Error('Executable changed during native verification');
  const record = { status: 'passed', binary, binarySha256, origin: origin.origin, identifier, nativeInfo: info,
    checks: ['embedded assets without Vite', 'native Rust command', 'image upload', 'send and cancel', 'reload persistence', 'Markdown export', 'theme', '430px phone preview and keyboard'],
    timestamp: new Date().toISOString(), evidence };
  await writeFile(path.join(root, '.dev/native-ui-verification.json'), JSON.stringify(record, null, 2));
  console.log(JSON.stringify(record, null, 2));
} finally {
  if (browser) await browser.close().catch(() => {});
  // Only the exact app process created by this test is terminated.
  child.kill();
}
