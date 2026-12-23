import { describe, expect, it } from 'vitest';
import { chatReducer, emptyState, type Conversation } from './chat';

async function api() {
  const modules = import.meta.glob('./inference.ts');
  expect(modules['./inference.ts'], 'missing model adapter').toBeTypeOf('function');
  return await modules['./inference.ts']() as typeof import('./inference');
}

describe('native request and state', () => {
  it('replaces text snapshots, including a revised unicode suffix', () => {
    let state = chatReducer(emptyState(), { type: 'new', id: 'a', now: 1 });
    state = chatReducer(state, { type: 'draft', text: 'hello' });
    state = chatReducer(state, { type: 'start', requestId: 'r', userId: 'u', assistantId: 'm', now: 2, source: 'native' });
    state = chatReducer(state, { type: 'text', requestId: 'r', text: '你�' });
    state = chatReducer(state, { type: 'text', requestId: 'r', text: '你好' });
    expect(state.sessions[0].messages[1]).toMatchObject({ text: '你好', source: 'native' });
    state = chatReducer(state, { type: 'stop' });
    state = chatReducer(state, { type: 'error', requestId: 'r', message: 'late failure' });
    expect(state.sessions[0].messages[1].status).toBe('stopped');
  });

  it('reuses the latest image and excludes demonstration answers from history', async () => {
    const { requestContext } = await api();
    const image = { name: 'lake.png', url: '/example-pier.png', width: 336, height: 336 };
    const session: Conversation = { id: 'a', title: 'chat', titlePinned: false, createdAt: 1, updatedAt: 2, draft: '', attachment: null, messages: [
      { id: 'u1', role: 'user', text: 'describe', image, status: 'complete' },
      { id: 'a1', role: 'assistant', text: 'demo text', status: 'complete', source: 'demo' },
      { id: 'u2', role: 'user', text: 'what material?', status: 'complete' },
      { id: 'a2', role: 'assistant', text: 'wood', status: 'complete', source: 'native' },
      { id: 'u3', role: 'user', text: 'what color?', status: 'complete' },
      { id: 'a3', role: 'assistant', text: '', status: 'streaming', source: 'native' },
    ] };
    expect(requestContext(session)).toEqual({ prompt: 'what color?', image, history: [{ user: 'what material?', assistant: 'wood' }] });
    session.messages[4].image = { ...image, name: 'new.png' };
    expect(requestContext(session).history).toEqual([]);
  });
});
