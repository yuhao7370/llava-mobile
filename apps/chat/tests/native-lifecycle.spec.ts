import { test, expect } from '@playwright/test';

async function mockNative(page: import('@playwright/test').Page, initiallyBusy = false) {
  await page.addInitScript((busy) => {
    let active: any, cancels = 0;
    const mock = { busy, starts: 0, commands: [] as string[], finish: () => {
      mock.busy = false;
      active?.onEvent.onmessage({ type: 'cancelled', requestId: active.request.requestId });
    } };
    Object.assign(window, { isTauri: true, nativeMock: mock, __TAURI_INTERNALS__: {
      transformCallback: () => 1,
      invoke: async (command: string, args: any) => {
        mock.commands.push(command);
        if (command === 'get_app_info') return { version: '0.3.0', platform: 'windows', mode: 'desktop-inference' };
        if (command === 'get_runtime_status') return { mode: 'native', available: true, busy: mock.busy, model: 'LLaVA', engine: 'test', message: '' };
        if (command === 'start_generation') { active = args; mock.starts++; mock.busy = true; return; }
        if (command === 'cancel_generation') {
          if (++cancels === 1) throw '模型仍在清理，请稍后重试。';
          mock.finish(); return;
        }
        throw new Error(`Unexpected command: ${command}`);
      },
    } });
  }, initiallyBusy);
  await page.goto('/');
  await expect(page.getByTestId('runtime-mode')).toHaveText('本机');
}

test('failed cancellation keeps a retryable stop and blocks a second request', async ({ page }) => {
  await mockNative(page);
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('hello');
  await page.getByRole('button', { name: '发送消息', exact: true }).click();
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
  await expect(page.getByText('模型仍在清理，请稍后重试。', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: '停止生成', exact: true })).toBeVisible();
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('second request');
  await page.getByRole('textbox', { name: '消息', exact: true }).press('Enter');
  expect(await page.evaluate(() => (window as any).nativeMock.starts)).toBe(1);
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
  await expect(page.getByRole('button', { name: '发送消息', exact: true })).toBeEnabled();
  expect(await page.evaluate(() => (window as any).nativeMock.starts)).toBe(1);
  expect(await page.evaluate(() => (window as any).nativeMock.commands.filter((c: string) => c === 'cancel_generation').length)).toBe(2);
});

test('late terminal event recovers after a cancellation timeout', async ({ page }) => {
  await mockNative(page);
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('hello');
  await page.getByRole('button', { name: '发送消息', exact: true }).click();
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
  await expect(page.getByText('模型仍在清理，请稍后重试。', { exact: true })).toBeVisible();
  await page.evaluate(() => (window as any).nativeMock.finish());
  await expect(page.getByRole('button', { name: '停止生成', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: '发送消息', exact: true })).toBeVisible();
});

test('reload waits for the previous native task to finish cleaning up', async ({ page }) => {
  await mockNative(page, true);
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('hello');
  await expect(page.getByRole('button', { name: '正在停止', exact: true })).toBeVisible();
  await page.getByRole('textbox', { name: '消息', exact: true }).press('Enter');
  expect(await page.evaluate(() => (window as any).nativeMock.starts)).toBe(0);
  await page.evaluate(() => (window as any).nativeMock.finish());
  await expect(page.getByRole('button', { name: '发送消息', exact: true })).toBeEnabled();
});
