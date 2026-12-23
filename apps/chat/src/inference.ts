import { Channel, invoke, isTauri } from '@tauri-apps/api/core';
import type { Conversation, ImageAttachment } from './chat';

export type RuntimeSelection = { modelId: string; backend: string };
export type ModelOption = { id: string; name: string; bytes: number; installed: boolean };
export type BackendOption = { id: string; name: string; description: string };
export type RuntimeStatus = { mode: 'checking' | 'native' | 'demo' | 'unavailable'; available: boolean; busy: boolean; model: string; engine: string; message: string; canImport?: boolean; canMonitor?: boolean; startMemoryMiB?: number; stopMemoryMiB?: number; selection?: RuntimeSelection; models?: ModelOption[]; backends?: BackendOption[] };
export type RuntimeTelemetry = {
  memory: { processRssBytes: number | null; processPeakRssBytes: number | null; systemAvailableBytes: number | null; systemTotalBytes: number | null };
  run: { requestId: string | null; model: string | null; backend: string | null; status: string; message?: string | null; phase: string; action: string | null;
    component: string | null; currentLayer: number | null; current: number | null; total: number | null;
    inputTokens: number; generatedTokens: number; maxNewTokens: number; elapsedMs: number;
    layers: { index: number; state: string; loads: number; executions: number; loaded: boolean }[];
    loadedComponents: string[];
    entries: { sequence: number; elapsedMs: number; action: string; component: string; layer: number | null }[];
  };
};
export async function runtimeTelemetry(): Promise<RuntimeTelemetry> { return invoke('get_runtime_telemetry'); }
export type NativeEvent = { type: 'phase' | 'text' | 'complete' | 'error' | 'cancelled'; requestId: string; phase?: string; current?: number; total?: number; text?: string; message?: string; code?: string; runId?: string; metrics?: Record<string, unknown> };
export type NativeController = { cancel: () => Promise<void> };
export const initialRuntime: RuntimeStatus = { mode: isTauri() ? 'checking' : 'demo', available: false, busy: false, model: 'LLaVA 1.5 7B', engine: 'ExecuTorch · CPU', message: isTauri() ? '正在检查本机环境。' : '浏览器界面演示，不运行模型。' };

export async function runtimeStatus(): Promise<RuntimeStatus> {
  return isTauri() ? invoke<RuntimeStatus>('get_runtime_status') : initialRuntime;
}

export async function selectRuntime(selection: RuntimeSelection): Promise<RuntimeStatus> {
  return invoke<RuntimeStatus>('set_runtime_selection', { selection });
}

export async function importModel(onProgress: (percent: number) => void): Promise<void> {
  const channel = new Channel<{ current: number; total: number }>();
  channel.onmessage = event => { if (event.total > 0) onProgress(Math.min(100, Math.floor(event.current * 100 / event.total))); };
  await invoke('import_model', { onEvent: channel });
}
export async function cancelModelImport(): Promise<void> { await invoke('cancel_model_import'); }

export function requestContext(session: Conversation) {
  let latest = -1, imageIndex = -1;
  for (let i = 0; i < session.messages.length; i++) {
    if (session.messages[i].role === 'user') {
      latest = i;
      if (session.messages[i].image) imageIndex = i;
    }
  }
  if (latest < 0) throw new Error('没有可发送的问题');
  const history: { user: string; assistant: string }[] = [];
  for (let i = Math.max(0, imageIndex); i < latest; i++) {
    const user = session.messages[i], assistant = session.messages[i + 1];
    if (user.role === 'user' && assistant?.role === 'assistant' && assistant.source === 'native' && assistant.status === 'complete' && assistant.text.trim()) {
      history.push({ user: user.text, assistant: assistant.text });
    }
  }
  return { prompt: session.messages[latest].text, image: imageIndex >= 0 ? session.messages[imageIndex].image! : null, history: history.slice(-6) };
}

async function imageData(image: ImageAttachment | null): Promise<string | null> {
  if (!image) return null;
  if (/^data:image\/(png|jpeg|webp);base64,/.test(image.url)) return image.url;
  if (image.url !== '/example-pier.png') throw new Error('图片引用不可用，请重新添加图片。');
  const response = await fetch(image.url);
  if (!response.ok) throw new Error('示例图片无法读取');
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('图片无法读取'));
    reader.readAsDataURL(blob);
  });
}

export function streamNative(session: Conversation, requestId: string, onEvent: (event: NativeEvent) => void): NativeController {
  let cancelled = false, started = false, terminal = false;
  const channel = new Channel<NativeEvent>();
  channel.onmessage = event => {
    if (event.requestId !== requestId) return;
    if (['complete', 'error', 'cancelled'].includes(event.type)) terminal = true;
    // The reducer ignores stale request IDs after Stop/navigation. Keep terminal
    // events flowing so a timed-out cancellation can still release the UI lock.
    onEvent(event);
  };
  const launching = (async () => {
    const context = requestContext(session);
    const imageDataUrl = await imageData(context.image);
    if (cancelled) return;
    started = true;
    await invoke('start_generation', { request: { requestId, prompt: context.prompt, imageDataUrl, history: context.history }, onEvent: channel });
  })().catch(error => {
    terminal = true;
    onEvent({ type: 'error', requestId, message: typeof error === 'string' ? error : error instanceof Error ? error.message : '无法启动模型' });
  });
  return { cancel: async () => {
    cancelled = true;
    await launching;
    if (started && !terminal) await invoke('cancel_generation', { requestId });
  } };
}

export function phaseLabel(phase?: string): string {
  return ({ preparing: '准备中', checking_model: '正在校验模型', loading_vision: '正在加载视觉模型', analyzing_image: '正在分析图片', loading_model: '正在加载模型', prefill: '正在处理输入', generating: '正在生成' } as Record<string, string>)[phase ?? ''] ?? '正在处理';
}
