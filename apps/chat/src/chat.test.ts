import { describe, expect, it } from 'vitest';

async function api() {
  const modules = import.meta.glob('./chat.ts');
  expect(modules['./chat.ts'], 'chat state implementation is missing').toBeTypeOf('function');
  return await modules['./chat.ts']() as typeof import('./chat');
}

describe('conversation lifecycle', () => {
  it('does not send whitespace or start a second generation', async () => {
    const { emptyState, chatReducer } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'draft', text: '   ' });
    const start = { type: 'start' as const, requestId: 'r', userId: 'u', assistantId: 'm', now: 2 };
    expect(chatReducer(s, start).pending).toBeNull();
    s = chatReducer(s, { type: 'draft', text: '你好' });
    s = chatReducer(s, start);
    expect(s.sessions[0].messages.map(m => m.role)).toEqual(['user', 'assistant']);
    expect(chatReducer(s, { ...start, requestId: 'other' }).sessions[0].messages).toHaveLength(2);
  });

  it('discards late chunks after stop and after switching conversations', async () => {
    const { emptyState, chatReducer } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'draft', text: '图片里有什么？' });
    s = chatReducer(s, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2 });
    s = chatReducer(s, { type: 'chunk', requestId: 'r', text: '可见内容' });
    s = chatReducer(s, { type: 'stop' });
    const stopped = chatReducer(s, { type: 'chunk', requestId: 'r', text: '不应出现' });
    expect(stopped.sessions[0].messages[1]).toMatchObject({ text: '可见内容', status: 'stopped' });
    s = chatReducer(stopped, { type: 'new', id: 'b', now: 3 });
    s = chatReducer(s, { type: 'chunk', requestId: 'r', text: '不得写到另一会话' });
    expect(s.sessions.find(c => c.id === 'b')?.messages).toHaveLength(0);
    expect(s.pending).toBeNull();
  });

  it('does not attach an image to a conversation switched during file reading', async () => {
    const { emptyState, chatReducer } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'b', now: 1 });
    s = chatReducer(s, { type: 'attach', sessionId: 'a', image: { name: 'old.png', url: 'data:image/png;base64,AA==', width: 1, height: 1 } });
    expect(s.sessions[0].attachment).toBeNull();
  });

  it('sends an image-only message with a useful default prompt', async () => {
    const { emptyState, chatReducer } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'attach', sessionId: 'a', image: { name: 'photo.png', url: 'data:image/png;base64,AA==', width: 1, height: 1 } });
    s = chatReducer(s, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2 });
    expect(s.sessions[0].messages[0].text).toBe('请描述这张图片。');
    expect(s.sessions[0].messages[0].image?.name).toBe('photo.png');
    expect(s.sessions[0].attachment).toBeNull();
  });

  it('preserves a renamed title and deletes the active conversation safely', async () => {
    const { emptyState, chatReducer } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'rename', id: 'a', title: '旅行记录' });
    s = chatReducer(s, { type: 'draft', text: '分析图片' });
    s = chatReducer(s, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2 });
    expect(s.sessions[0].title).toBe('旅行记录');
    s = chatReducer(s, { type: 'delete', id: 'a', replacementId: 'fresh', now: 3 });
    expect(s.activeId).toBe('fresh');
    expect(s.pending).toBeNull();
    expect(s.sessions.some(c => c.id === 'a')).toBe(false);
  });

  it('restores interrupted generation without reviving a running job', async () => {
    const { emptyState, chatReducer, restoreState } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'draft', text: 'hello' });
    s = chatReducer(s, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2 });
    const restored = restoreState(JSON.parse(JSON.stringify(s)));
    expect(restored.pending).toBeNull();
    expect(restored.sessions[0].messages[1].status).toBe('stopped');
    expect(() => restoreState({ schema: 99 })).toThrow();
  });

  it('exports text and image names without embedding private image bytes', async () => {
    const { emptyState, chatReducer, exportMarkdown } = await api();
    let s = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    s = chatReducer(s, { type: 'draft', text: '你好' });
    s = chatReducer(s, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2 });
    s = chatReducer(s, { type: 'chunk', requestId: 'r', text: '演示内容' });
    const text = exportMarkdown(s.sessions[0]);
    expect(text).toContain('你好');
    expect(text).toContain('演示内容');
    expect(text).not.toContain('data:image');
  });
});
