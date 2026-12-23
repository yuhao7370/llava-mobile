import { chatReducer, emptyState, type ChatState, type Conversation } from './chat';

export const sampleImage = { name: '湖边的木栈桥.png', url: '/example-pier.png', width: 336, height: 336 };
export function exampleConversation(now = Date.now()): Conversation {
  return { id: 'example-lake', title: '湖畔的一张照片', titlePinned: true, createdAt: now, updatedAt: now,
    draft: '', attachment: null, messages: [
      { id: 'sample-user', role: 'user', text: '描述一下这张照片，留意画面里的细节。', image: sampleImage, status: 'complete' },
      { id: 'sample-assistant', role: 'assistant', text: '一条木栈桥从近处延伸向平静的湖面，远处是连绵的山峰与森林。画面开阔，整体氛围安静、放松。\n\n几处细节：\n\n- **近处**：木板的纹理和透视线，把视线引向湖心。\n- **水面**：映出天空与树木，只有轻微的波纹。\n- **远处**：山脉、森林与浅色天空形成清晰的层次。', status: 'complete' },
    ] };
}
export function initialDemoState(): ChatState {
  const state = chatReducer(emptyState(), { type: 'new', id: crypto.randomUUID(), now: Date.now() });
  return { ...state, sessions: [...state.sessions, exampleConversation()] };
}

// Deterministic fixtures for UI interaction. This adapter never calls a model.
export function demoReply(session: Conversation): string {
  const user = [...session.messages].reverse().find(m => m.role === 'user');
  if (user?.image?.url === sampleImage.url) return '画面里，一条木栈桥伸向平静的湖面，远处是森林和群山。木板的线条带来很强的纵深感。\n\n- 主体：湖面与木栈桥\n- 背景：森林、群山和天空\n- 氛围：安静、自然\n\n（演示回复，模型尚未接入。）';
  if (user?.image) return '图片已添加到这段对话。\n\n模型尚未接入，我还没有读取它的内容。接入后，图片和问题会通过同一个界面交给模型处理。';
  return '收到。模型尚未接入，这条回复是固定示例，用来预览聊天排版与交互。\n\n可以先添加一张图片、写下问题，或在桌面与手机布局之间切换。';
}
