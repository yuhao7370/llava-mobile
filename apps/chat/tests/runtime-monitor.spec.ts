import { test, expect, type Page } from '@playwright/test';

async function monitor(page: Page) {
  await page.setViewportSize({ width: 393, height: 852 });
  await page.addInitScript(() => {
    const MiB = 1024 * 1024;
    let active: any;
    const mock: any = { calls: 0, hidden: false, busy: false, fail: false, hold: false, pending: [] as (() => void)[],
      snapshot: {
        memory: { processRssBytes: 832 * MiB, processPeakRssBytes: 900 * MiB, systemAvailableBytes: 2048 * MiB, systemTotalBytes: 16384 * MiB },
        run: { requestId: null, model: 'Qwen/Qwen3.5-0.8B', backend: 'compact', status: 'idle', phase: 'idle', action: null, component: null,
          currentLayer: null, current: null, total: null, inputTokens: 0, generatedTokens: 0, maxNewTokens: 64, elapsedMs: 0, layers: [], loadedComponents: [], entries: [] },
      },
      finish: () => {
        mock.busy = false;
        Object.assign(mock.snapshot.run, { status: 'complete', phase: 'complete', currentLayer: null, component: null, loadedComponents: [] });
        mock.snapshot.run.layers.forEach((l: any) => { l.loaded = false; l.state = 'unloaded'; });
        active?.onEvent.onmessage({ type: 'complete', requestId: active.request.requestId, text: '你好', metrics: {} });
      },
    };
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => mock.hidden });
    Object.assign(window, { isTauri: true, telemetryMock: mock, __TAURI_INTERNALS__: {
      transformCallback: () => 1,
      invoke: async (command: string, args: any) => {
        if (command === 'get_app_info') return { version: '0.6.0', platform: 'android' };
        if (command === 'get_runtime_status') return { mode: 'native', available: true, busy: mock.busy, model: 'Qwen3.5 0.8B', engine: 'ExecuTorch · CPU', message: '', canMonitor: true, startMemoryMiB: 1536, stopMemoryMiB: 512 };
        if (command === 'get_runtime_telemetry') {
          mock.calls++;
          if (mock.fail) throw 'sample error';
          if (mock.hold) { const held = structuredClone(mock.snapshot); return new Promise(resolve => { mock.pending.push(() => resolve(held)); }); }
          return structuredClone(mock.snapshot);
        }
        if (command === 'start_generation') {
          active = args; mock.busy = true;
          Object.assign(mock.snapshot.run, { requestId: args.request.requestId, status: 'running', phase: 'prefill', action: 'computing', component: 'layer-01', currentLayer: 1, current: 16, total: 80, inputTokens: 80, elapsedMs: 1234,
            layers: Array.from({ length: 24 }, (_, index) => ({ index, state: index === 0 ? 'unloaded' : index === 1 ? 'computing' : 'waiting', loads: index < 2 ? 1 : 0, executions: index < 2 ? 1 : 0, loaded: index === 1 })),
            loadedComponents: ['tied_weights', 'layer-01'], entries: [{ sequence: 1, elapsedMs: 1230, action: 'loaded', component: 'layer-01', layer: 1 }],
          }); return;
        }
        if (command === 'cancel_generation') { mock.finish(); return; }
        throw new Error(command);
      },
    } });
  });
  await page.goto('/');
  await expect(page.getByTestId('runtime-mode')).toHaveText('本机');
}

test('live memory and layer lifecycle are visible, finish releases layers, closing stops polling', async ({ page }) => {
  await monitor(page);
  expect(await page.evaluate(() => (window as any).telemetryMock.calls)).toBe(0);
  await page.getByRole('textbox', { name: '消息', exact: true }).fill('你好');
  await page.getByRole('button', { name: '发送消息', exact: true }).click();
  await page.getByRole('button', { name: '运行状态', exact: true }).click();
  await expect(page.getByTestId('memory-rss')).toHaveText('832 MiB');
  await expect(page.getByText('所选模式：启动需 1.50 GiB 可用，低于 512 MiB 停止。')).toBeVisible();
  await expect(page.getByTestId('current-operation')).toHaveText('正在计算 · 第 2 层');
  await expect(page.getByTestId('loaded-layers')).toHaveText('已加载 1 / 24 · 已执行 2');
  await expect(page.getByTestId('layer-0')).toHaveAttribute('data-state', 'visited');
  await expect(page.getByTestId('layer-1')).toHaveAttribute('data-state', 'current');
  await page.evaluate(() => { const s = (window as any).telemetryMock.snapshot; s.memory.processRssBytes = 910 * 1024 * 1024; s.memory.processPeakRssBytes = 950 * 1024 * 1024; s.run.current = null; s.run.total = null; s.run.phase = 'generating'; s.run.generatedTokens = 2; });
  await expect(page.getByTestId('memory-rss')).toHaveText('910 MiB');
  await expect(page.getByText('已生成 2 / 64')).toBeVisible();
  await page.setViewportSize({ width: 360, height: 560 });
  const box = await page.getByRole('dialog', { name: '运行状态' }).boundingBox();
  expect(box!.y).toBeGreaterThanOrEqual(0); expect(box!.y + box!.height).toBeLessThanOrEqual(560);
  expect(await page.getByRole('dialog', { name: '运行状态' }).evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await page.getByTestId('runtime-monitor').getByRole('button', { name: '停止生成', exact: true }).scrollIntoViewIfNeeded();
  await expect(page.getByTestId('runtime-monitor').getByRole('button', { name: '停止生成', exact: true })).toBeInViewport();
  await page.setViewportSize({ width: 393, height: 852 });
  await page.screenshot({ path: '../../.dev/runtime-monitor-phone.png' });
  await page.evaluate(() => (window as any).telemetryMock.finish());
  await expect(page.getByText('已完成', { exact: true })).toBeVisible();
  await expect(page.getByTestId('loaded-layers')).toHaveText('已加载 0 / 24 · 已执行 2');
  await page.getByRole('button', { name: '关闭运行状态', exact: true }).click();
  await page.waitForTimeout(220);
  const stopped = await page.evaluate(() => (window as any).telemetryMock.calls);
  await page.waitForTimeout(800);
  expect(await page.evaluate(() => (window as any).telemetryMock.calls)).toBe(stopped);
  await expect(page.getByText('你好', { exact: true }).last()).toBeVisible();
});

test('monitor pauses in background and recovers from unavailable samples without inventing zero memory', async ({ page }) => {
  await monitor(page);
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.snapshot.memory.processRssBytes = null; });
  await page.getByRole('button', { name: '运行状态', exact: true }).click();
  await expect(page.getByTestId('memory-rss')).toHaveText('—');
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.hidden = true; document.dispatchEvent(new Event('visibilitychange')); });
  const paused = await page.evaluate(() => (window as any).telemetryMock.calls);
  await page.waitForTimeout(750);
  expect(await page.evaluate(() => (window as any).telemetryMock.calls)).toBe(paused);
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.hidden = false; m.fail = true; document.dispatchEvent(new Event('visibilitychange')); });
  await expect(page.getByText('暂时无法读取运行状态，正在重试。')).toBeVisible();
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.fail = false; m.snapshot.memory.processRssBytes = 600 * 1024 * 1024; });
  await expect(page.getByTestId('memory-rss')).toHaveText('600 MiB');
  await expect(page.getByText('暂时无法读取运行状态，正在重试。')).toHaveCount(0);
});

test('a slow poll is not repeated, and a late response cannot replace a reopened snapshot', async ({ page }) => {
  await monitor(page);
  await page.evaluate(() => { (window as any).telemetryMock.hold = true; });
  await page.getByRole('button', { name: '运行状态', exact: true }).click();
  // React dev StrictMode probes an extra mount; neither mounted instance may schedule a second request while its first is pending.
  await expect.poll(() => page.evaluate(() => (window as any).telemetryMock.calls)).toBeGreaterThan(0);
  await page.waitForTimeout(100);
  const firstMount = await page.evaluate(() => (window as any).telemetryMock.calls);
  await page.waitForTimeout(1100);
  expect(await page.evaluate(() => (window as any).telemetryMock.calls)).toBe(firstMount);
  await page.getByRole('button', { name: '关闭运行状态', exact: true }).click();
  await page.waitForTimeout(220);
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.hold = false; m.snapshot.memory.processRssBytes = 700 * 1024 * 1024; });
  await page.getByRole('button', { name: '运行状态', exact: true }).click();
  await expect(page.getByTestId('memory-rss')).toHaveText('700 MiB');
  await page.evaluate(() => { const m = (window as any).telemetryMock; m.pending.forEach((resolve: () => void) => resolve()); });
  await page.waitForTimeout(100);
  await expect(page.getByTestId('memory-rss')).toHaveText('700 MiB');
  await expect(page.getByRole('dialog', { name: '运行状态' })).toHaveCount(1);
});
