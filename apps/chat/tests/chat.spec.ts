import { test, expect } from '@playwright/test';
import path from 'node:path';
import { readFile } from 'node:fs/promises';

test('desktop and mobile preview share the same conversation', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await page.getByRole('button', { name: '打开示例对话' }).click();
  await expect(page.getByText('一条木栈桥从近处延伸', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: '手机预览', exact: true }).click();
  await expect(page.getByText('手机布局预览', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '360', exact: true }).click();
  await page.getByRole('button', { name: '模拟键盘', exact: true }).click();
  await expect(page.getByRole('textbox', { name: '消息', exact: true })).toBeVisible();
  const composer = await page.locator('.composer').boundingBox();
  const keyboard = await page.locator('.simulated-keyboard').boundingBox();
  expect(composer!.y + composer!.height).toBeLessThanOrEqual(keyboard!.y);
  expect(await page.locator('.app-shell').evaluate(e => e.scrollWidth <= e.clientWidth)).toBe(true);
});

test('streaming stops and history survives a reload', async ({ page }) => {
  await page.goto('/');
  const input = page.getByRole('textbox', { name: '消息', exact: true });
  await input.fill('界面测试对话');
  await input.press('Enter');
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
  await page.waitForTimeout(700);
  await page.reload();
  await expect(page.getByText('界面测试对话', { exact: true }).last()).toBeVisible();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: '停止生成', exact: true })).toHaveCount(0);
});

test('upload, remove, invalid file and IME composition are handled', async ({ page }) => {
  await page.goto('/');
  const input = page.getByRole('textbox', { name: '消息', exact: true });
  await page.locator('input[type=file]').setInputFiles(path.resolve('public/example-pier.png'));
  await expect(page.getByRole('button', { name: '移除图片' })).toBeVisible();
  await page.getByRole('button', { name: '移除图片' }).click();
  await page.locator('input[type=file]').setInputFiles({ name: 'note.txt', mimeType: 'text/plain', buffer: Buffer.from('text') });
  await expect(page.getByText('请选择 JPG、PNG 或 WebP 图片')).toBeVisible();
  await input.fill('中文输入');
  await input.dispatchEvent('keydown', { key: 'Enter', code: 'Enter', isComposing: true });
  await expect(input).toHaveValue('中文输入');
  await expect(page.getByRole('button', { name: '停止生成' })).toHaveCount(0);
});

test('reloading during generation preserves the question and marks the reply interrupted', async ({ page }) => {
  await page.goto('/');
  const input = page.getByRole('textbox', { name: '消息', exact: true });
  await input.fill('生成过程中保留的问题');
  await input.press('Enter');
  await expect(page.locator('.markdown')).toContainText('收到');
  await page.reload();
  await expect(page.getByText('生成过程中保留的问题', { exact: true }).last()).toBeVisible();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
});

test('theme, rename and deletion have persistent visible effects', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: '设置', exact: true }).click();
  await page.getByRole('button', { name: '深色', exact: true }).click();
  await page.getByRole('button', { name: '关闭设置' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.getByRole('button', { name: '更多操作：湖畔的一张照片' }).click();
  await page.getByRole('button', { name: '重命名', exact: true }).click();
  await page.getByLabel('对话名称').fill('我的风景记录');
  await page.getByRole('button', { name: '保存名称' }).click();
  await expect(page.getByText('我的风景记录', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '更多操作：我的风景记录' }).click();
  await page.getByRole('button', { name: '删除对话', exact: true }).click();
  await page.getByRole('button', { name: '确认删除' }).click();
  await expect(page.getByText('我的风景记录', { exact: true })).toHaveCount(0);
});

test('narrow window opens an accessible drawer and keeps the composer reachable', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  await page.goto('/');
  await page.getByRole('button', { name: '打开侧栏' }).click();
  await page.getByPlaceholder('搜索对话').fill('湖畔');
  await page.getByRole('button', { name: '湖畔的一张照片', exact: true }).click();
  await expect(page.getByPlaceholder('搜索对话')).not.toBeVisible();
  await expect(page.getByRole('textbox', { name: '消息', exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('keyboard focus follows modal steps and Escape dismisses confirmation', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: '更多操作：湖畔的一张照片' }).click();
  await page.getByRole('button', { name: '删除对话', exact: true }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog', { name: '删除这段对话？' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '更多操作：湖畔的一张照片' })).toBeFocused();
});

test('export uses the completed reply even when its menu was opened during generation', async ({ page }, testInfo) => {
  await page.goto('/');
  const input = page.getByRole('textbox', { name: '消息', exact: true });
  await input.fill('完整导出测试');
  await input.press('Enter');
  await page.getByRole('button', { name: '当前对话选项' }).click();
  await expect(page.getByRole('button', { name: '停止生成', exact: true, includeHidden: true })).toHaveCount(0);
  const replyTail = (await page.locator('.markdown').innerText()).slice(-24);
  expect(replyTail.length).toBe(24);
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name: '导出文字记录' }).click();
  const download = await pending;
  const file = testInfo.outputPath('conversation.md');
  await download.saveAs(file);
  expect(await readFile(file, 'utf8')).toContain(replyTail);
});
