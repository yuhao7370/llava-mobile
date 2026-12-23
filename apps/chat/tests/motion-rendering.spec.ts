import { test, expect } from '@playwright/test';
import { seedHistory } from './helpers/history.mjs';

test('typing and streaming preserve completed Markdown table nodes', async ({ page }) => {
  await seedHistory(page, 8);
  const table = await page.locator('.table-scroll').first().elementHandle();
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('新的问题');
  expect(await table!.evaluate(el => el.isConnected)).toBe(true);
  await page.getByRole('button', { name: '发送消息', exact: true }).click();
  await expect(page.locator('.message-assistant').last().locator('.markdown')).not.toBeEmpty();
  expect(await table!.evaluate(el => el.isConnected)).toBe(true);
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
});

test('dialog close is inert while it fades, and immediate reopening keeps focus', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/');
  await page.getByRole('button', { name: '设置', exact: true }).waitFor();
  const animated = await page.evaluate(async () => {
    const opener = document.querySelector('button[aria-label="设置"]') as HTMLButtonElement;
    opener.focus(); opener.click();
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    return document.querySelector('.modal')!.getAnimations().some(animation => animation.playState === 'running');
  });
  expect(animated).toBe(true);
  await expect(page.getByRole('dialog', { name: '设置' })).toBeVisible();
  const inertWhileClosing = await page.getByRole('button', { name: '关闭设置' }).evaluate(async button => {
    (button as HTMLButtonElement).click();
    await new Promise(resolve => requestAnimationFrame(resolve));
    const layer = document.querySelector('.modal-layer');
    return !!layer?.closest('[inert]') && getComputedStyle(layer).pointerEvents === 'none';
  });
  expect(inertWhileClosing).toBe(true);
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '设置', exact: true })).toBeFocused();
  await page.getByRole('button', { name: '设置', exact: true }).click();
  await expect(page.getByRole('dialog')).toHaveCount(1);
  await expect(page.getByRole('button', { name: '关闭设置' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.locator('.modal-layer')).toHaveCount(0);
});

test('mobile drawer and modal motion honor reduced-motion preferences', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 393, height: 852 });
  await page.goto('/');
  await page.getByRole('button', { name: '打开侧栏', exact: true }).click();
  await page.getByRole('button', { name: '设置', exact: true }).click();
  const moving = await page.locator('.modal-layer, .modal, .sidebar').evaluateAll(elements => elements.some(el =>
    el.getAnimations().some(animation => animation.playState === 'running')));
  expect(moving).toBe(false);
  await page.getByRole('button', { name: '关闭设置' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
});
