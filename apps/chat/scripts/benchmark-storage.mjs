import { chromium } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const root = path.resolve('../..');
process.env.TEMP = process.env.TMP = path.join(root, '.cache/ui-tmp');
await mkdir(process.env.TEMP, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:1420/tests/helpers/storage.html');
  await page.waitForLoadState('networkidle');
  const result = await page.evaluate(async () => {
    const storage = await import('/src/storage.ts');
    const blob = await (await fetch('/example-pier.png')).blob();
    const imageUrl = await new Promise(resolve => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.readAsDataURL(blob); });
    let state = { schema: 1, pending: null, activeId: 'session-0', preferences: { theme: 'light', fontSize: 'standard', enterToSend: true },
      sessions: Array.from({ length: 64 }, (_, i) => ({ id: `session-${i}`, title: `照片 ${i}`, titlePinned: false, createdAt: i, updatedAt: i, draft: '', attachment: null,
        messages: [{ id: 'user', role: 'user', text: '描述照片', status: 'complete', image: { name: `pier-${i}.png`, url: imageUrl, width: 336, height: 336 } },
          { id: 'answer', role: 'assistant', text: '栈桥、湖面与远山。', status: 'complete', source: 'demo' }] })) };
    await storage.saveState(state);
    let writes = 0, imageCharacters = 0, synchronousPutMs = 0;
    const stores = {};
    const original = IDBObjectStore.prototype.put;
    function imageSize(value) {
      if (typeof value === 'string') return value.startsWith('data:image/') ? value.length : 0;
      if (!value || typeof value !== 'object') return 0;
      return Object.values(value).reduce((sum, v) => sum + imageSize(v), 0);
    }
    IDBObjectStore.prototype.put = function (...args) {
      const started = performance.now();
      const request = original.apply(this, args);
      synchronousPutMs += performance.now() - started;
      writes++; stores[this.name] = (stores[this.name] || 0) + 1;
      imageCharacters += imageSize(args[0]);
      return request;
    };
    const samples = [];
    try {
      for (let i = 0; i < 12; i++) {
        state = { ...state, sessions: [{ ...state.sessions[0], draft: `saved draft ${i}` }, ...state.sessions.slice(1)] };
        const started = performance.now(); await storage.saveState(state); samples.push(performance.now() - started);
      }
    } finally { IDBObjectStore.prototype.put = original; }
    const restored = await storage.loadState();
    if (restored.sessions.length !== 64 || restored.sessions[0].draft !== 'saved draft 11' || restored.sessions[63].messages[0].image.url !== imageUrl) throw new Error('Storage benchmark lost data');
    const sorted = [...samples].sort((a, b) => a - b);
    return { sessions: 64, saves: 12, imageDataUrlCharacters: imageUrl.length, writes, stores, imageCharactersSubmitted: imageCharacters,
      synchronousPutMs, medianSaveMs: sorted[6], totalSaveMs: samples.reduce((a, b) => a + b, 0), samplesMs: samples };
  });
  const record = { timestamp: new Date().toISOString(), browser: browser.version(), scope: 'Isolated browser storage, 64 photo conversations, 12 one-draft updates. Image characters count submitted payload, not physical disk bytes. Save duration includes instrumentation and transaction completion; put time measures only synchronous native put.', ...result };
  await writeFile(path.join(root, '.dev', `storage-${process.argv[2] || 'current'}.json`), JSON.stringify(record, null, 2));
  console.log(JSON.stringify(record));
} finally { await browser.close(); }
