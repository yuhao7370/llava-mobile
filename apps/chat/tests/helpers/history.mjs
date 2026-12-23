export function historyFixture(turns = 40) {
  const messages = Array.from({ length: turns }, (_, i) => [
    { id: `user-${i}`, role: 'user', text: `第 ${i + 1} 轮：整理图像观察结果`, status: 'complete' },
    { id: `answer-${i}`, role: 'assistant', source: 'demo', status: 'complete', text:
      `### 观察 ${i + 1}\n\n${'栈桥延伸至湖面，远处可以看到山峰和树林。'.repeat(10)}\n\n| 项目 | 观察 |\n|---|---|\n| 近景 | 木质栈桥 |\n| 中景 | 平静湖面 |\n| 远景 | 山峰树林 |\n\n[参考记录](https://example.com/)\n\n- 关注主体\n- 保留环境细节\n- 不推断图片外的内容` },
  ]).flat();
  return { schema: 1, activeId: 'render-fixture', pending: null,
    preferences: { theme: 'light', fontSize: 'standard', enterToSend: true },
    sessions: [{ id: 'render-fixture', title: '渲染测试会话', titlePinned: false, createdAt: 1, updatedAt: 1, draft: '', attachment: null, messages }] };
}

export async function seedHistory(page, turns = 40) {
  await page.goto('/');
  await page.getByRole('textbox', { name: '消息', exact: true }).waitFor();
  await page.evaluate(async state => {
    const db = await new Promise((resolve, reject) => {
      const request = indexedDB.open('llava-chat');
      request.onupgradeneeded = () => request.result.createObjectStore('state');
      request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error);
    });
    await new Promise((resolve, reject) => {
      const transaction = db.transaction('state', 'readwrite');
      transaction.objectStore('state').put(state, 'current');
      transaction.oncomplete = resolve; transaction.onerror = () => reject(transaction.error);
    });
    db.close();
  }, historyFixture(turns));
  await page.reload();
  await page.locator('.message-assistant').nth(turns - 1).waitFor({ state: 'attached' });
}
