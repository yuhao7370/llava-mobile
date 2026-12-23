import { test, expect, type Page } from '@playwright/test';
import path from 'node:path';

async function box(page: Page, selector: string) {
  const bounds = await page.locator(selector).boundingBox();
  expect(bounds).not.toBeNull();
  return bounds!;
}

async function mockVisualViewport(page: Page) {
  await page.addInitScript(() => {
    const viewport = Object.assign(new EventTarget(), { width: 393, height: 852, offsetTop: 0, offsetLeft: 0, pageTop: 0, pageLeft: 0, scale: 1 });
    Object.defineProperty(window, 'visualViewport', { value: viewport, configurable: true });
    (window as any).resizeVisualViewport = (height: number, top: number, scale = 1) => {
      Object.assign(viewport, { height, offsetTop: top, scale });
      viewport.dispatchEvent(new Event('resize')); viewport.dispatchEvent(new Event('scroll'));
    };
  });
}

test('system safe areas protect header, drawer, composer and dialogs', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 44, bottom: 24, left: 12, right: 16 } });
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  expect((await box(page, '.chat-header')).y).toBeGreaterThanOrEqual(44);
  const composer = await box(page, '.composer');
  expect(composer.y + composer.height).toBeLessThanOrEqual(828);
  expect(composer.x).toBeGreaterThanOrEqual(12);
  await page.getByRole('button', { name: '打开侧栏', exact: true }).click();
  const sidebar = await box(page, '.sidebar');
  expect(sidebar.y).toBeGreaterThanOrEqual(44);
  expect(sidebar.y + sidebar.height).toBeLessThanOrEqual(828);
  await page.getByRole('button', { name: '设置', exact: true }).click();
  const modal = await box(page, '.modal');
  expect(modal.y).toBeGreaterThanOrEqual(44);
  expect(modal.y + modal.height).toBeLessThanOrEqual(828);
  await page.getByRole('button', { name: '关闭设置', exact: true }).click();
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 44, bottom: 60, left: 12, right: 16 } });
  await page.locator('input[type=file]').setInputFiles({ name: 'note.txt', mimeType: 'text/plain', buffer: Buffer.from('invalid image') });
  await expect(page.locator('.toast')).toBeVisible();
  const toast = await box(page, '.toast');
  expect(toast.y + toast.height).toBeLessThanOrEqual(792);
  await page.setViewportSize({ width: 640, height: 360 });
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 0, bottom: 24, left: 52, right: 24 } });
  await expect.poll(async () => (await box(page, '.chat-header')).x).toBeGreaterThanOrEqual(52);
  const rotated = await box(page, '.chat-header');
  expect(rotated.x + rotated.width).toBeLessThanOrEqual(616);
});

test('visual-only keyboard resize keeps the shell and latest reply inside the visible viewport', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  // Desktop automation has no OS IME. Substitute only that platform boundary;
  // assertions exercise the real layout, focus and scrolling behavior.
  await mockVisualViewport(page);
  await page.goto('/');
  await page.getByRole('button', { name: '打开示例对话' }).click();
  const input = page.getByRole('textbox', { name: '消息', exact: true });
  await input.fill('键盘打开后保留草稿');
  await input.focus();
  await page.locator('.messages-scroll').evaluate(el => { el.scrollTop = el.scrollHeight; });
  await page.evaluate(() => (window as any).resizeVisualViewport(420, 38));
  await expect.poll(async () => { const b = await box(page, '.composer'); return b.y + b.height; }).toBeLessThanOrEqual(458);
  expect((await box(page, '.chat-header')).y).toBeGreaterThanOrEqual(38);
  await expect(input).toBeFocused();
  await expect(input).toHaveValue('键盘打开后保留草稿');
  await expect.poll(() => page.locator('.messages-scroll').evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop)).toBeLessThanOrEqual(2);
  // Dismissal must restore the full area without leftover keyboard spacing.
  await page.evaluate(() => (window as any).resizeVisualViewport(852, 0));
  await expect.poll(async () => (await box(page, '.app-shell')).height).toBe(852);
  expect((await box(page, '.chat-header')).y).toBe(0);
});

test('pinch zoom preserves layout but does not freeze its height on rotation', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  await mockVisualViewport(page);
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await page.evaluate(() => (window as any).resizeVisualViewport(426, 90, 2));
  expect((await box(page, '.app-shell')).height).toBe(852);
  await page.setViewportSize({ width: 640, height: 360 });
  await page.evaluate(() => (window as any).resizeVisualViewport(180, 30, 2));
  await expect.poll(async () => (await box(page, '.app-shell')).height).toBe(360);
  expect((await box(page, '.chat-header')).y).toBe(0);
});

test('short phone preview fits a long draft and attachment above the keyboard', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 560 });
  await page.goto('/');
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await page.locator('input[type=file]').setInputFiles(path.resolve('public/example-pier.png'));
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('多行草稿\n'.repeat(20));
  await page.getByRole('button', { name: '模拟键盘', exact: true }).click();
  const keyboard = await box(page, '.simulated-keyboard');
  const composer = await box(page, '.composer');
  const status = await box(page, '.phone-status');
  const header = await box(page, '.chat-header');
  expect(header.y).toBeGreaterThanOrEqual(status.y + status.height);
  expect(composer.y).toBeGreaterThanOrEqual(header.y + header.height);
  expect(composer.y + composer.height).toBeLessThanOrEqual(keyboard.y);
  const send = await page.getByRole('button', { name: '发送消息', exact: true }).boundingBox();
  expect(send!.y + send!.height).toBeLessThanOrEqual(keyboard.y);
  await expect(page.getByRole('button', { name: '移除图片' })).toBeVisible();
});
