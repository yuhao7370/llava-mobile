import { test, expect, type Page } from '@playwright/test';
import { historyFixture } from './helpers/history.mjs';

const photo = { name: 'original.png', url: 'data:image/png;base64,iVBORw0KGgo=', width: 1, height: 1 };
function fixture() { const state = historyFixture(2); state.sessions[0].messages[0].image = photo; return state; }
async function open(page: Page) {
  await page.goto('/tests/helpers/storage.html');
  await page.waitForLoadState('networkidle');
  await page.evaluate(async () => { const modulePath = '/src/storage.ts'; (window as any).storageApi = await import(modulePath); });
}
async function legacy(page: Page, state: ReturnType<typeof fixture>) {
  await page.goto('/tests/helpers/storage.html');
  await page.waitForLoadState('networkidle');
  await page.evaluate(async value => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open('llava-chat', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('state');
      request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error);
    });
    await new Promise<void>((resolve, reject) => { const tx = db.transaction('state', 'readwrite'); tx.objectStore('state').put(value, 'current'); tx.oncomplete = () => resolve(); tx.onabort = () => reject(tx.error); });
    db.close();
    const modulePath = '/src/storage.ts'; (window as any).storageApi = await import(modulePath);
  }, state);
}

test('draft checkpoints do not clone previously saved pictures or message bodies', async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async state => {
    const api = (window as any).storageApi; await api.saveState(state);
    const original = IDBObjectStore.prototype.put; let imageWrites = 0, oldBodyWrites = 0;
    IDBObjectStore.prototype.put = function (value, key) {
      const encoded = JSON.stringify(value);
      if (encoded.includes('data:image/')) imageWrites++;
      if (encoded.includes('栈桥延伸至湖面')) oldBodyWrites++;
      return original.call(this, value, key!);
    };
    try { await api.saveState({ ...state, sessions: [{ ...state.sessions[0], draft: 'new draft' }] }); }
    finally { IDBObjectStore.prototype.put = original; }
    return { imageWrites, oldBodyWrites, restored: await api.loadState() };
  }, fixture());
  expect(result.imageWrites).toBe(0); expect(result.oldBodyWrites).toBe(0);
  expect(result.restored.sessions[0].draft).toBe('new draft');
  expect(result.restored.sessions[0].messages[0].image).toEqual(photo);
});

test('legacy snapshots migrate without losing images, history, draft or interrupted text', async ({ page }) => {
  const state = fixture(); state.sessions[0].draft = 'old draft'; state.sessions[0].messages.at(-1)!.status = 'streaming';
  await legacy(page, state);
  await page.evaluate(async () => { const api = (window as any).storageApi; await api.saveState(await api.loadState()); });
  await open(page);
  const restored = await page.evaluate(() => (window as any).storageApi.loadState());
  expect(restored.sessions[0].messages).toHaveLength(4);
  expect(restored.sessions[0].messages[0].image).toEqual(photo);
  expect(restored.sessions[0].messages[3]).toMatchObject({ text: state.sessions[0].messages[3].text, status: 'stopped' });
  expect(restored.sessions[0].draft).toBe('old draft');
});

test('failed image write rolls back metadata and can be retried', async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async state => {
    const api = (window as any).storageApi; await api.saveState(state);
    const next = { ...state, sessions: [{ ...state.sessions[0], draft: 'changed', messages: state.sessions[0].messages.map((m, i) => i ? m : { ...m, image: { ...m.image!, name: 'replacement.png' } }) }] };
    const original = IDBObjectStore.prototype.put; let failed = false;
    IDBObjectStore.prototype.put = function (value, key) { if (this.name === 'images') throw new DOMException('simulated quota', 'QuotaExceededError'); return original.call(this, value, key!); };
    try { await api.saveState(next); } catch { failed = true; } finally { IDBObjectStore.prototype.put = original; }
    const afterFailure = await api.loadState(); await api.saveState(next);
    return { failed, afterFailure, afterRetry: await api.loadState() };
  }, fixture());
  expect(result.failed).toBe(true);
  expect(result.afterFailure.sessions[0].messages[0].image.name).toBe('original.png');
  expect(result.afterFailure.sessions[0].draft).toBe('');
  expect(result.afterRetry.sessions[0].messages[0].image.name).toBe('replacement.png');
  expect(result.afterRetry.sessions[0].draft).toBe('changed');
});

test('migration failure leaves the complete legacy snapshot readable', async ({ page }) => {
  await legacy(page, fixture());
  const result = await page.evaluate(async () => {
    const api = (window as any).storageApi; const state = await api.loadState(); const original = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (value, key) { if (this.name === 'images') throw new DOMException('simulated quota', 'QuotaExceededError'); return original.call(this, value, key!); };
    let failed = false;
    try { await api.saveState(state); } catch { failed = true; } finally { IDBObjectStore.prototype.put = original; }
    return { failed, restored: await api.loadState() };
  });
  expect(result.failed).toBe(true); expect(result.restored.sessions[0].messages).toHaveLength(4);
  expect(result.restored.sessions[0].messages[0].image).toEqual(photo);
});

test('queued saves retain the newest state and delete unreferenced photos', async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async state => {
    const api = (window as any).storageApi; await api.saveState(state);
    const first = { ...state, sessions: [{ ...state.sessions[0], draft: 'first' }] };
    const last = { ...state, sessions: [{ ...state.sessions[0], draft: 'last', messages: [] }] };
    await Promise.all([api.saveState(first), api.saveState(last)]);
    const restored = await api.loadState();
    const db = await new Promise<IDBDatabase>(resolve => { const request = indexedDB.open('llava-chat'); request.onsuccess = () => resolve(request.result); });
    const images = await new Promise<number>(resolve => { const request = db.transaction('images').objectStore('images').count(); request.onsuccess = () => resolve(request.result); }); db.close();
    return { restored, images };
  }, fixture());
  expect(result.restored.sessions[0].draft).toBe('last'); expect(result.restored.sessions[0].messages).toHaveLength(0); expect(result.images).toBe(0);
});

test('a stale writer after another window resets history cannot create broken image references', async ({ page, context }) => {
  await open(page);
  await page.evaluate(async state => { (window as any).savedFixture = state; await (window as any).storageApi.saveState(state); }, fixture());
  const other = await context.newPage(); await open(other);
  await other.evaluate(async () => { const api = (window as any).storageApi; const state = await api.loadState(); await api.saveState({ ...state, sessions: [], activeId: null }); });
  await page.evaluate(async () => { const state = (window as any).savedFixture; await (window as any).storageApi.saveState({ ...state, sessions: [{ ...state.sessions[0], draft: 'latest full snapshot' }] }); });
  await open(other);
  const restored = await other.evaluate(() => (window as any).storageApi.loadState());
  expect(restored.sessions[0].draft).toBe('latest full snapshot'); expect(restored.sessions[0].messages[0].image).toEqual(photo);
  await other.close();
});

test('a photo referenced by a message survives removing its draft attachment', async ({ page }) => {
  await open(page);
  const result = await page.evaluate(async state => {
    const api = (window as any).storageApi;
    state.sessions[0].attachment = state.sessions[0].messages[0].image!;
    await api.saveState(state);
    await api.saveState({ ...state, sessions: [{ ...state.sessions[0], attachment: null }] });
    return api.loadState();
  }, fixture());
  expect(result.sessions[0].attachment).toBeNull();
  expect(result.sessions[0].messages[0].image).toEqual(photo);
});

test('blocked legacy upgrade can recover after the old connection closes', async ({ page, context }) => {
  await page.goto('/tests/helpers/storage.html'); await page.waitForLoadState('networkidle');
  await page.evaluate(async state => {
    const db = await new Promise<IDBDatabase>(resolve => {
      const request = indexedDB.open('llava-chat', 1); request.onupgradeneeded = () => request.result.createObjectStore('state'); request.onsuccess = () => resolve(request.result);
    });
    await new Promise<void>(resolve => { const tx = db.transaction('state', 'readwrite'); tx.objectStore('state').put(state, 'current'); tx.oncomplete = () => resolve(); });
    (window as any).legacyConnection = db;
  }, fixture());
  const upgraded = await context.newPage(); await open(upgraded);
  const message = await upgraded.evaluate(async () => { try { await (window as any).storageApi.loadState(); return ''; } catch (error) { return String(error); } });
  expect(message).toContain('旧版窗口');
  await upgraded.goto('/');
  await expect(upgraded.locator('.storage-error')).toContainText('旧版窗口');
  await page.evaluate(() => (window as any).legacyConnection.close());
  await upgraded.reload();
  await expect(upgraded.locator('.message-assistant')).toHaveCount(2);
  await expect(upgraded.locator('.storage-error')).toHaveCount(0);
  const restored = await upgraded.evaluate(async () => { const modulePath = '/src/storage.ts'; return (await import(modulePath)).loadState(); });
  expect(restored.sessions[0].messages[0].image).toEqual(photo);
  await upgraded.close();
});
