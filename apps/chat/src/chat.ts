export type Theme = 'light' | 'dark' | 'system';
export type ImageAttachment = { name: string; url: string; width: number; height: number };
export type Message = {
  id: string; role: 'user' | 'assistant'; text: string; image?: ImageAttachment;
  status: 'complete' | 'streaming' | 'stopped' | 'error'; feedback?: 'like' | 'dislike' | null;
  source?: 'demo' | 'native'; error?: string; runId?: string;
  activity?: { phase: string; current?: number; total?: number };
  metrics?: Record<string, unknown>;
};
export type Conversation = {
  id: string; title: string; titlePinned: boolean; createdAt: number; updatedAt: number;
  messages: Message[]; draft: string; attachment: ImageAttachment | null;
};
export type Preferences = { theme: Theme; fontSize: 'standard' | 'large'; enterToSend: boolean };
export type Pending = { requestId: string; sessionId: string; messageId: string };
export type ChatState = { schema: 1; sessions: Conversation[]; activeId: string | null; pending: Pending | null; preferences: Preferences };
export type ChatAction =
  | { type: 'replace'; state: ChatState }
  | { type: 'new'; id: string; now: number }
  | { type: 'select'; id: string }
  | { type: 'draft'; text: string }
  | { type: 'attach'; sessionId: string; image: ImageAttachment | null }
  | { type: 'start'; requestId: string; userId: string; assistantId: string; now: number; source?: 'native' | 'demo' }
  | { type: 'retry'; requestId: string; assistantId: string; now: number; source?: 'native' | 'demo' }
  | { type: 'chunk'; requestId: string; text: string }
  | { type: 'text'; requestId: string; text: string }
  | { type: 'phase'; requestId: string; phase: string; current?: number; total?: number }
  | { type: 'error'; requestId: string; message: string; runId?: string }
  | { type: 'finish'; requestId: string; runId?: string; metrics?: Record<string, unknown> }
  | { type: 'stop' }
  | { type: 'rename'; id: string; title: string }
  | { type: 'delete'; id: string; replacementId: string; now: number }
  | { type: 'clear'; replacementId: string; now: number }
  | { type: 'preferences'; value: Partial<Preferences> }
  | { type: 'feedback'; id: string; value: 'like' | 'dislike' | null };

export function emptyState(): ChatState {
  return { schema: 1, sessions: [], activeId: null, pending: null, preferences: { theme: 'light', fontSize: 'standard', enterToSend: true } };
}
function conversation(id: string, now: number): Conversation {
  return { id, title: '新对话', titlePinned: false, createdAt: now, updatedAt: now, messages: [], draft: '', attachment: null };
}
function updateActive(state: ChatState, update: (session: Conversation) => Conversation): ChatState {
  return { ...state, sessions: state.sessions.map(s => s.id === state.activeId ? update(s) : s) };
}
function settle(state: ChatState, status: Message['status']): ChatState {
  if (!state.pending) return state;
  const { sessionId, messageId } = state.pending;
  return { ...state, pending: null, sessions: state.sessions.map(s => s.id !== sessionId ? s : {
    ...s, messages: s.messages.map(m => m.id === messageId ? { ...m, status } : m),
  }) };
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.type) {
    case 'replace': return action.state;
    case 'new': {
      const stopped = settle(state, 'stopped');
      return { ...stopped, activeId: action.id, sessions: [conversation(action.id, action.now), ...stopped.sessions.filter(s => s.messages.length || s.titlePinned)] };
    }
    case 'select': return state.sessions.some(s => s.id === action.id) ? { ...settle(state, 'stopped'), activeId: action.id } : state;
    case 'draft': return updateActive(state, s => ({ ...s, draft: action.text.slice(0, 8000) }));
    case 'attach': return action.sessionId === state.activeId ? updateActive(state, s => ({ ...s, attachment: action.image })) : state;
    case 'start': {
      const session = state.sessions.find(s => s.id === state.activeId);
      if (state.pending || !session || (!session.draft.trim() && !session.attachment)) return state;
      const text = session.draft.trim() || '请描述这张图片。';
      const title = session.messages.length || session.titlePinned ? session.title : Array.from(text).slice(0, 22).join('');
      const messages: Message[] = [...session.messages,
        { id: action.userId, role: 'user', text, status: 'complete', ...(session.attachment ? { image: session.attachment } : {}) },
        { id: action.assistantId, role: 'assistant', text: '', status: 'streaming', source: action.source ?? 'demo' },
      ];
      return { ...state, pending: { requestId: action.requestId, sessionId: session.id, messageId: action.assistantId },
        sessions: [{ ...session, title, updatedAt: action.now, messages, draft: '', attachment: null }, ...state.sessions.filter(s => s.id !== session.id)] };
    }
    case 'retry': {
      const session = state.sessions.find(s => s.id === state.activeId);
      if (state.pending || !session || session.messages.at(-1)?.role !== 'assistant') return state;
      return { ...updateActive(state, s => ({ ...s, updatedAt: action.now,
        messages: [...s.messages.slice(0, -1), { id: action.assistantId, role: 'assistant', text: '', status: 'streaming', source: action.source ?? 'demo' }],
      })), pending: { requestId: action.requestId, sessionId: session.id, messageId: action.assistantId } };
    }
    case 'chunk': {
      if (state.pending?.requestId !== action.requestId) return state;
      const { sessionId, messageId } = state.pending;
      return { ...state, sessions: state.sessions.map(s => s.id !== sessionId ? s : { ...s,
        messages: s.messages.map(m => m.id === messageId ? { ...m, text: (m.text + action.text).slice(0, 40000) } : m),
      }) };
    }
    case 'text':
    case 'phase':
    case 'error':
    case 'finish': {
      if (state.pending?.requestId !== action.requestId) return state;
      const { sessionId, messageId } = state.pending;
      const next = { ...state, sessions: state.sessions.map(s => s.id !== sessionId ? s : { ...s, messages: s.messages.map(m => {
        if (m.id !== messageId) return m;
        if (action.type === 'text') return { ...m, text: action.text.slice(0, 40000) };
        if (action.type === 'phase') return { ...m, activity: { phase: action.phase, current: action.current, total: action.total } };
        if (action.type === 'error') return { ...m, error: action.message, runId: action.runId, activity: undefined };
        return { ...m, runId: action.runId, metrics: action.metrics, activity: undefined };
      }) }) };
      return action.type === 'error' ? settle(next, 'error') : action.type === 'finish' ? settle(next, 'complete') : next;
    }
    case 'stop': return settle(state, 'stopped');
    case 'rename': return action.title.trim() ? { ...state, sessions: state.sessions.map(s => s.id === action.id ? { ...s, title: action.title.trim().slice(0, 80), titlePinned: true } : s) } : state;
    case 'delete': {
      const next = state.pending?.sessionId === action.id ? settle(state, 'stopped') : state;
      const sessions = next.sessions.filter(s => s.id !== action.id);
      if (state.activeId !== action.id) return { ...next, sessions };
      return { ...next, sessions: sessions.length ? sessions : [conversation(action.replacementId, action.now)], activeId: sessions[0]?.id ?? action.replacementId };
    }
    case 'clear': return { ...emptyState(), preferences: state.preferences, sessions: [conversation(action.replacementId, action.now)], activeId: action.replacementId };
    case 'preferences': return { ...state, preferences: { ...state.preferences, ...action.value } };
    case 'feedback': return updateActive(state, s => ({ ...s, messages: s.messages.map(m => m.id === action.id ? { ...m, feedback: action.value } : m) }));
  }
}

export function restoreState(raw: unknown): ChatState {
  const value = raw as ChatState;
  if (!value || value.schema !== 1 || !Array.isArray(value.sessions) || !value.preferences) throw new Error('本地记录格式无法读取');
  const ids = new Set<string>();
  const imageValid = (a: ImageAttachment | null | undefined) => !a || (typeof a.name === 'string' && typeof a.url === 'string' &&
    (a.url === '/example-pier.png' || /^data:image\/(png|jpeg|webp);base64,/.test(a.url)) &&
    a.url.length <= 12 * 1024 * 1024 && Number.isFinite(a.width) && Number.isFinite(a.height));
  for (const s of value.sessions) {
    if (!s || typeof s.id !== 'string' || ids.has(s.id) || typeof s.title !== 'string' || typeof s.draft !== 'string' ||
        !Number.isFinite(s.createdAt) || !Number.isFinite(s.updatedAt) || !Array.isArray(s.messages) || !imageValid(s.attachment)) throw new Error('本地会话记录损坏');
    ids.add(s.id);
    for (const m of s.messages) {
      if (typeof m.id !== 'string' || !['user', 'assistant'].includes(m.role) || typeof m.text !== 'string' || !imageValid(m.image) ||
          !['streaming', 'complete', 'stopped', 'error'].includes(m.status) ||
          (m.source !== undefined && !['native', 'demo'].includes(m.source))) throw new Error('本地消息记录损坏');
    }
  }
  if (!['light', 'dark', 'system'].includes(value.preferences.theme) || !['standard', 'large'].includes(value.preferences.fontSize) ||
      typeof value.preferences.enterToSend !== 'boolean') throw new Error('本地设置格式无法读取');
  return { ...value, activeId: value.sessions.some(s => s.id === value.activeId) ? value.activeId : value.sessions[0]?.id ?? null,
    pending: null, sessions: value.sessions.map(s => ({ ...s, messages: s.messages.map(m => m.status === 'streaming' ? { ...m, status: 'stopped' } : m) })) };
}

export function exportMarkdown(session: Conversation): string {
  return `# ${session.title}\n\n> 导出包含文字和图片名称，不包含图片文件。\n\n` + session.messages.map(m =>
    `## ${m.role === 'user' ? '你' : m.source === 'native' ? `${m.metrics?.modelId?.toString().includes('Qwen') ? 'Qwen3.5' : 'LLaVA'}（本机模型）` : 'LLaVA（演示）'}\n\n${m.image ? `[图片：${m.image.name}]\n\n` : ''}${m.text}${m.status === 'stopped' ? '\n\n*已停止生成*' : m.status === 'error' ? `\n\n*生成失败：${m.error ?? '未知错误'}*` : ''}${m.runId ? `\n\n运行记录：${m.runId}` : ''}\n`).join('\n');
}
