import { chromium, expect } from '@playwright/test';
import { spawn } from 'node:child_process';
import { mkdir, writeFile, readFile, readdir } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { createHash } from 'node:crypto';

// Opt-in integration check: this uses the real CPU model under the project's
// normal resource policy. UI state and request records stay in isolated E: data.
const root = path.resolve('../..');
const binary = process.argv[2] || path.join(root, 'dist/chat-ui/llava-chat.exe');
const lifecycleOnly = process.argv.includes('--lifecycle-only');
const binarySha256 = createHash('sha256').update(await readFile(binary)).digest('hex');
const evidence = path.join(root, '.dev/native-model-check', String(Date.now()));
await mkdir(evidence, { recursive: true });
const port = await new Promise((resolve, reject) => {
  const server = net.createServer(); server.on('error', reject);
  server.listen(0, '127.0.0.1', () => { const address = server.address(); server.close(() => resolve(address.port)); });
});
const child = spawn(binary, [], { windowsHide: true, stdio: 'ignore', env: {
  ...process.env, LLAVA_UI_DATA_DIR: path.join(evidence, 'data'), LLAVA_UI_QA_MODE: '0', LLAVA_PROJECT_ROOT: root,
  WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${port} --remote-debugging-address=127.0.0.1`,
} });
const record = { status: 'running', binary, binarySha256, evidence, timestamp: new Date().toISOString(), cases: [] };
let browser, page;
try {
  await expect.poll(async () => {
    if (child.exitCode !== null) throw new Error(`Native app exited: ${child.exitCode}`);
    try { return (await fetch(`http://127.0.0.1:${port}/json/version`)).ok; } catch { return false; }
  }, { timeout: 25000 }).toBe(true);
  browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  page = browser.contexts()[0].pages()[0];
  await expect(page.getByTestId('runtime-mode')).toHaveText('本机', { timeout: 15000 });
  if (new URL(page.url()).hostname !== 'tauri.localhost') throw new Error('Expected embedded production assets');
  record.runtime = await page.evaluate(() => window.__TAURI_INTERNALS__.invoke('get_runtime_status'));
  if (record.runtime.mode !== 'native' || !record.runtime.available || record.runtime.busy) throw new Error('Native runtime not ready');
  await page.evaluate(() => {
    window.renderedModelTexts = [];
    new MutationObserver(() => {
      const text = document.querySelector('.message-assistant:last-child .markdown.streaming')?.textContent;
      if (text && window.renderedModelTexts.at(-1)?.text !== text) window.renderedModelTexts.push({ text, at: Date.now() });
    }).observe(document.body, { childList: true, subtree: true, characterData: true });
  });
  async function send(prompt, newChat = true, image = false) {
    const previous = new Set(await readdir(path.join(root, '.dev/ui-requests')).catch(() => []));
    if (newChat) await page.getByRole('button', { name: '新建对话', exact: true }).click();
    if (image) await page.locator('input[type=file]').setInputFiles(path.resolve('public/example-pier.png'));
    await page.getByRole('textbox', { name: '消息', exact: true }).fill(prompt);
    await page.getByRole('button', { name: '发送消息', exact: true }).click();
    await expect(page.locator('.inference-progress').last()).toBeVisible();
    let id;
    await expect.poll(async () => {
      const fresh = (await readdir(path.join(root, '.dev/ui-requests'))).filter(id => !previous.has(id));
      if (fresh.length > 1) throw new Error('Concurrent UI requests would invalidate this isolated check');
      id = fresh[0]; return Boolean(id);
    }, { timeout: 10000 }).toBe(true);
    return id;
  }
  async function runFor(id) {
    for (const folder of (await readdir(path.join(root, 'runs'))).reverse()) {
      if (!folder.includes('infer-native')) continue;
      let run;
      try { run = JSON.parse(await readFile(path.join(root, 'runs', folder, 'run.json'), 'utf8')); } catch { continue; }
      if (run.parameters.ui_request_id === id) return run;
    }
  }
  async function eventsFor(run) {
    if (!run) return [];
    const text = await readFile(path.join(root, 'runs', run.run_id, 'events.jsonl'), 'utf8').catch(() => '');
    // A concurrent writer may not have finished the final JSON line yet.
    return text.split('\n').slice(0, -1).filter(Boolean).map(line => JSON.parse(line));
  }
  async function idle() {
    await expect.poll(() => page.evaluate(() => window.__TAURI_INTERNALS__.invoke('get_runtime_status').then(s => s.busy)), { timeout: 20000 }).toBe(false);
  }
  async function waitComplete(name, id) {
    let run;
    await expect.poll(async () => {
      run = await runFor(id);
      return run && run.status !== 'running';
    }, { timeout: 240000, intervals: [500, 1000] }).toBe(true);
    if (run.status !== 'succeeded') throw new Error(`${name}: ${run.status} / ${run.error_code} / ${run.error}`);
    await idle();
    const events = await eventsFor(run);
    if (run.status !== 'succeeded' || run.result.backend !== 'executorch_xnnpack_cpu' || run.parameters.ui_request_id !== id) throw new Error('Missing native model evidence');
    if (!events.some(e => e.type === 'text' && e.text)) throw new Error('No real text snapshots were streamed');
    await expect(page.getByRole('article', { name: 'LLaVA 的回复', exact: true }).last().locator('.markdown')).toHaveText(run.result.answer);
    const entry = { name, requestId: id, runId: run.run_id, answer: run.result.answer, metrics: Object.fromEntries(['input_tokens', 'generated_tokens_including_eos', 'cold_ttft_ms', 'decode_tokens_per_second', 'history_turns_used', 'finish_reason'].map(key => [key, run.result[key]])),
      elapsedSeconds: run.elapsed_seconds, peakJobMiB: run.peak_job_committed_mib,
      phases: [...new Set(events.filter(e => e.type === 'phase').map(e => e.phase))], textSnapshots: events.filter(e => e.type === 'text').length };
    record.cases.push(entry);
    await writeFile(path.join(evidence, `${name}-events.json`), JSON.stringify(events, null, 2));
    console.log(JSON.stringify(entry));
    return run;
  }

  if (lifecycleOnly) {
    const exited = pid => { try { process.kill(pid, 0); return false; } catch (error) { if (error.code === 'ESRCH') return true; throw error; } };
    const errorId = await send('word '.repeat(1000));
    await expect(page.locator('.generation-error')).toContainText('上下文限制', { timeout: 30000 });
    await idle();
    const errorRun = await runFor(errorId);
    if (errorRun?.status !== 'failed') throw new Error('Oversized context must be an explicit failed run');
    record.cases.push({ name: 'context-overflow', requestId: errorId, runId: errorRun.run_id, status: errorRun.status, friendlyErrorVisible: true });
    for (const action of ['reload', 'new-chat', 'parent-exit']) {
      const id = await send(`Lifecycle test: ${action}`);
      let run;
      await expect.poll(async () => { run = await runFor(id); return run?.status === 'running' && Number.isInteger(run.worker_pid); }, { timeout: 20000 }).toBe(true);
      const started = Date.now();
      if (action === 'reload') await page.reload();
      else if (action === 'new-chat') await page.getByRole('button', { name: '新建对话', exact: true }).click();
      else child.kill();
      if (action !== 'parent-exit') await idle();
      await expect.poll(async () => { run = await runFor(id); return run?.status !== 'running'; }, { timeout: 20000 }).toBe(true);
      // Closing a stdout pipe may be reported as OSError before ParentWatch's
      // next poll. Both paths must release the Job and may never claim success.
      if (!['aborted', 'failed'].includes(run.status)) throw new Error(`Unexpected lifecycle outcome: ${run.status}`);
      await expect.poll(() => exited(run.supervisor_pid) && exited(run.worker_pid), { timeout: 20000 }).toBe(true);
      record.cases.push({ name: action, requestId: id, runId: run.run_id, cleanupMs: Date.now() - started,
        status: run.status, errorCode: run.error_code, supervisorAndWorkerExited: true });
      console.log(JSON.stringify(record.cases.at(-1)));
      if (action === 'new-chat') await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    }
  } else {
  const cancelId = await send('What is 2+2? Answer only the number.');
  await expect.poll(async () => {
    const run = await runFor(cancelId);
    if (run && run.status !== 'running') throw new Error(`Model stopped before cancel check: ${run.status} / ${run.error_code}`);
    return (await eventsFor(run)).some(e => e.phase === 'loading_model');
  }, { timeout: 60000 }).toBe(true);
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-model-loading.png') });
  const cancelStarted = Date.now();
  await page.getByRole('button', { name: '停止生成', exact: true }).click();
  await expect(page.getByRole('button', { name: '正在停止', exact: true })).toHaveCount(0, { timeout: 20000 });
  await idle();
  await expect(page.getByText('已停止生成', { exact: true })).toBeVisible();
  const cancelledRun = await runFor(cancelId);
  if (cancelledRun?.status !== 'aborted' || cancelledRun.error_code !== 'cancelled') throw new Error('Cancellation did not reach the supervisor');
  record.cases.push({ name: 'cancel-during-load', requestId: cancelId, runId: cancelledRun.run_id, cancellationMs: Date.now() - cancelStarted, status: cancelledRun.status });
  console.log(JSON.stringify(record.cases.at(-1)));

  const textId = await send('What is 2+2? Answer only the number.');
  const textRun = await waitComplete('text-only', textId);
  if (textRun.parameters.image_path !== null || !/4/.test(textRun.result.answer)) throw new Error('Text-only model check failed');

  const imageId = await send('Describe this image in one short sentence.', true, true);
  const imageRun = await waitComplete('image-caption', imageId);
  if (!/pier|dock|boardwalk/i.test(imageRun.result.answer) || !/lake|water/i.test(imageRun.result.answer)) throw new Error('Unexpected scene caption');
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-model-caption.png') });

  const followupId = await send('What material is the pier made of? Answer in one word.', false);
  const followup = await waitComplete('image-followup', followupId);
  if (followup.result.history_turns_used !== 1 || !/wood/i.test(followup.result.answer)) throw new Error('Image/history follow-up check failed');
  await page.screenshot({ animations: 'disabled', path: path.join(root, 'docs/ui-screenshots/native-model-followup.png') });
  record.renderedStreamingTexts = await page.evaluate(() => window.renderedModelTexts);
  if (record.renderedStreamingTexts.length < 3) throw new Error('Did not observe real streaming text rendered in the native UI');
  await page.waitForTimeout(500);
  await page.reload();
  await expect(page.getByRole('article', { name: 'LLaVA 的回复', exact: true }).last().locator('.markdown')).toHaveText(followup.result.answer);
  }
  if (createHash('sha256').update(await readFile(binary)).digest('hex') !== binarySha256) throw new Error('Executable changed during model verification');
  record.status = 'passed';
} catch (error) {
  record.status = 'failed'; record.error = String(error);
  if (page) await page.screenshot({ animations: 'disabled', path: path.join(evidence, 'failure.png') }).catch(() => {});
  process.exitCode = 1;
} finally {
  if (browser) await browser.close().catch(() => {});
  // Only this test's exact desktop process; ParentWatch cancels its owned worker.
  child.kill();
  await writeFile(path.join(evidence, 'verification.json'), JSON.stringify(record, null, 2));
  await writeFile(path.join(root, lifecycleOnly ? '.dev/native-model-lifecycle-verification.json' : '.dev/native-model-verification.json'), JSON.stringify(record, null, 2));
  console.log(JSON.stringify(record, null, 2));
}
