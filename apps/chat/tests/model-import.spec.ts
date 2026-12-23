import { test, expect } from '@playwright/test';

async function android(page: import('@playwright/test').Page) {
  await page.setViewportSize({ width: 393, height: 852 });
  await page.addInitScript(() => {
    let ready = false, busy = false, resolve: (() => void) | null = null, reject: ((e: string) => void) | null = null;
    const model = { progress: (_: number) => {}, complete: () => { ready = true; busy = false; resolve?.(); }, fail: () => { busy = false; reject?.('模型校验失败：text/layer-00.pte'); } };
    Object.assign(window, { isTauri: true, modelMock: model, __TAURI_INTERNALS__: {
      transformCallback: () => 1,
      invoke: async (command: string, args: any) => {
        if (command === 'get_app_info') return { version: '0.4.0', platform: 'android', mode: 'android-inference' };
        if (command === 'get_runtime_status') return { mode: ready ? 'native' : 'unavailable', available: ready, busy, canImport: true, model: 'LLaVA', engine: 'ExecuTorch · CPU', message: ready ? '模型已就绪，离线运行。' : '导入模型文件夹后即可离线使用。' };
        if (command === 'import_model') { busy = true; model.progress = current => args.onEvent.onmessage({ current, total: 100 }); return new Promise<void>((res, rej) => { resolve = res; reject = rej; }); }
        if (command === 'cancel_model_import') { busy = false; resolve?.(); return; }
        throw new Error(`Unexpected command: ${command}`);
      },
    } });
  });
  await page.goto('/');
  await expect(page.getByTestId('runtime-mode')).toHaveText('未就绪');
  await page.locator('.model-selector').click();
}

test('Android import progress survives closing dialog and enables real mode only after success', async ({ page }) => {
  await android(page);
  await page.getByRole('button', { name: '导入模型', exact: true }).click();
  await page.evaluate(() => (window as any).modelMock.progress(42));
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '42');
  await page.getByRole('button', { name: '关闭模型', exact: true }).click();
  await expect(page.getByTestId('runtime-mode')).toHaveText('未就绪');
  await page.locator('.model-selector').click();
  await expect(page.getByRole('progressbar')).toHaveAttribute('value', '42');
  await page.evaluate(() => (window as any).modelMock.complete());
  await expect(page.getByRole('button', { name: '知道了', exact: true })).toBeVisible();
  await page.getByRole('button', { name: '知道了', exact: true }).click();
  await expect(page.getByTestId('runtime-mode')).toHaveText('本机');
});

test('bad model and cancelled import stay unavailable and allow retry', async ({ page }) => {
  await android(page);
  await page.getByRole('button', { name: '导入模型', exact: true }).click();
  await page.evaluate(() => (window as any).modelMock.fail());
  await expect(page.getByRole('alert').filter({ hasText: '模型校验失败' })).toBeVisible();
  await page.getByRole('button', { name: '导入模型', exact: true }).click();
  await page.getByRole('button', { name: '取消导入', exact: true }).click();
  await expect(page.getByRole('button', { name: '导入模型', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: '关闭模型', exact: true }).click();
  await expect(page.getByTestId('runtime-mode')).toHaveText('未就绪');
});

test('model and CPU mode selection preserves state and locks during import', async ({ page }) => {
  await page.setViewportSize({ width: 393, height: 852 });
  await page.addInitScript(() => {
    let selection = { modelId: 'qwen', backend: 'compact' }, importing = false;
    let resolveImport: (() => void) | undefined;
    const models = [{ id: 'qwen', name: 'Qwen3.5 0.8B', bytes: 2946351007, installed: false }, { id: 'llava', name: 'LLaVA 1.5 7B', bytes: 7484873039, installed: true }];
    const status = () => ({ mode: selection.modelId === 'llava' ? 'native' : 'unavailable', available: selection.modelId === 'llava', busy: importing, model: models.find(m => m.id === selection.modelId)!.name, engine: 'ExecuTorch · CPU', message: '', canImport: true, selection, models,
      backends: [{ id: 'compact', name: '省内存', description: '逐层加载' }, { id: 'hybrid', name: '平衡', description: '保留部分层' }, { id: 'resident', name: '标准', description: '全部常驻' }] });
    Object.assign(window, { isTauri: true, __TAURI_INTERNALS__: { transformCallback: () => 1, invoke: async (command: string, args: any) => {
      if (command === 'get_app_info') return { platform: 'android', version: '0.5.0' };
      if (command === 'get_runtime_status') return status();
      if (command === 'set_runtime_selection') { if (importing) throw 'busy'; selection = args.selection; return status(); }
      if (command === 'import_model') { importing = true; return new Promise<void>(resolve => { resolveImport = resolve; }); }
      if (command === 'cancel_model_import') { importing = false; resolveImport?.(); return; }
      throw new Error(command);
    } } });
  });
  await page.goto('/');
  await page.locator('.model-selector').click();
  await expect(page.getByRole('button', { name: '省内存 逐层加载' })).toHaveAttribute('aria-pressed', 'true');
  await page.getByLabel('选择模型').selectOption('llava');
  await page.getByRole('button', { name: '平衡 保留部分层' }).click();
  await page.getByRole('button', { name: '关闭模型', exact: true }).click();
  await page.locator('.model-selector').click();
  await expect(page.getByLabel('选择模型')).toHaveValue('llava');
  await expect(page.getByRole('button', { name: '平衡 保留部分层' })).toHaveAttribute('aria-pressed', 'true');
  await page.getByLabel('选择模型').selectOption('qwen');
  await page.getByRole('button', { name: '导入模型', exact: true }).click();
  await expect(page.getByLabel('选择模型')).toBeDisabled();
  await expect(page.getByRole('button', { name: '标准 全部常驻' })).toBeDisabled();
  await page.getByRole('button', { name: '取消导入', exact: true }).click();
  await expect(page.getByLabel('选择模型')).toBeEnabled();
  await page.screenshot({ path: '../../.dev/mobile-backends.png' });
});
