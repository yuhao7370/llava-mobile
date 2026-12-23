import { Fragment, useCallback, useEffect, useReducer, useRef, useState, type ClipboardEvent } from 'react';
import { isTauri, invoke } from '@tauri-apps/api/core';
import { Activity, ChevronDown, Download, ImagePlus, Menu, Monitor, Moon, MoreHorizontal, Pencil, PenLine, Smartphone, Sun, Trash2, X, Check, AlertCircle, ChevronRight } from 'lucide-react';
import { chatReducer, emptyState, exportMarkdown, type Conversation, type ImageAttachment, type Theme } from './chat';
import { demoReply, exampleConversation, initialDemoState } from './demo';
import { loadState, saveState, StorageUpgradeBlocked } from './storage';
import { readImage } from './images';
import { useVisualViewport } from './useVisualViewport';
import { initialRuntime, runtimeStatus, streamNative, selectRuntime, importModel, cancelModelImport, type NativeController, type RuntimeStatus } from './inference';
import { Sidebar } from './components/Sidebar';
import { ChatView } from './components/ChatView';
import { Composer } from './components/Composer';
import { RuntimeMonitor } from './components/RuntimeMonitor';
import { PhonePreview } from './components/PhonePreview';
import { IconButton, Logo, Modal, Presence } from './components/ui';

type Dialog = { kind: 'settings' | 'model' | 'clear' | 'monitor' } | { kind: 'image'; image: ImageAttachment } |
  { kind: 'options' | 'rename' | 'delete'; session: Conversation };
type AppInfo = { version: string; platform: string; dataDirectory: string; mode: string };
const uid = () => crypto.randomUUID();

export default function App() {
  useVisualViewport();
  const [state, dispatch] = useReducer(chatReducer, undefined, emptyState);
  const latest = useRef(state); latest.current = state;
  const [ready, setReady] = useState(false);
  const [saveDisabled, setSaveDisabled] = useState(false);
  const [storageError, setStorageError] = useState('');
  const [notice, setNotice] = useState('');
  const [preview, setPreview] = useState(false);
  const [deviceWidth, setDeviceWidth] = useState(393);
  const [keyboard, setKeyboard] = useState(false);
  const [windowWidth, setWindowWidth] = useState(innerWidth);
  const [collapsed, setCollapsed] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [dialog, updateDialog] = useState<Dialog | null>(null);
  const dialogOrigin = useRef<HTMLElement | null>(null);
  const dialogSequence = useRef(0);
  const currentDialog = useRef(dialog); currentDialog.current = dialog;
  const [rename, setRename] = useState('');
  const [dragging, setDragging] = useState(false);
  const [reading, setReading] = useState(false);
  const [appInfo, setAppInfo] = useState<AppInfo | null>(null);
  const [runtime, setRuntime] = useState<RuntimeStatus>(initialRuntime);
  const [cancelling, setCancelling] = useState(false);
  const [nativeBusy, setNativeBusy] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importProgress, setImportProgress] = useState<number | null>(null);
  const [importError, setImportError] = useState('');
  const [importStopping, setImportStopping] = useState(false);
  const nativeRequest = useRef<{ id: string; controller: NativeController; cancellation?: Promise<void>; cancelRequested?: boolean } | null>(null);
  const upload = useRef(0);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const mobile = preview || windowWidth < 760 || appInfo?.platform === 'android' || appInfo?.platform === 'ios';
  const session = state.sessions.find(s => s.id === state.activeId);

  const setDialog = useCallback((next: Dialog | null) => {
    // Capture before the background becomes inert; after that the browser may
    // already have moved focus to body. Preserve it across nested dialog steps.
    if (next && !currentDialog.current) { dialogOrigin.current = document.activeElement as HTMLElement | null; dialogSequence.current++; }
    updateDialog(next);
    if (!next) requestAnimationFrame(() => {
      if (!currentDialog.current) (dialogOrigin.current?.isConnected ? dialogOrigin.current : textarea.current)?.focus();
    });
  }, []);

  useEffect(() => {
    let active = true;
    loadState().then(saved => { if (active) { dispatch({ type: 'replace', state: saved?.activeId ? saved : initialDemoState() }); setSaveDisabled(false); setStorageError(''); setReady(true); } })
      .catch(error => { if (active) { dispatch({ type: 'replace', state: initialDemoState() }); setSaveDisabled(true); setStorageError(error instanceof StorageUpgradeBlocked ? error.message : '历史记录无法读取，已暂停自动保存。可在设置中重置记录。'); setReady(true); } });
    if (isTauri()) invoke<AppInfo>('get_app_info').then(info => { if (active) setAppInfo(info); }).catch(() => { if (active) setNotice('无法读取原生宿主信息，界面仍可使用'); });
    runtimeStatus().then(status => { if (active) setRuntime(status); }).catch(() => {
      if (active) setRuntime({ ...initialRuntime, mode: 'unavailable', message: '本机推理接口不可用，请重启应用。' });
    });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (!runtime.busy) return;
    let active = true;
    const timer = setInterval(() => {
      runtimeStatus().then(status => { if (active) setRuntime(status); }).catch(() => {});
    }, 500);
    return () => { active = false; clearInterval(timer); };
  }, [runtime.busy]);
  useEffect(() => {
    if (!ready || saveDisabled || state.pending) return;
    const timer = setTimeout(() => { saveState(state).then(() => setStorageError('')).catch(() => setStorageError('本地保存失败。请导出文字记录，或移除较大的图片后重试。')); }, 120);
    return () => clearTimeout(timer);
  }, [state, ready, saveDisabled]);
  useEffect(() => {
    if (!ready || saveDisabled || !state.pending) return;
    // Save the sent question immediately, then checkpoint the stream without
    // resetting a debounce timer for every chunk (which would never fire).
    let saved: typeof state | null = null;
    const checkpoint = () => {
      if (saved === latest.current) return;
      const value = latest.current;
      saveState(value).then(() => { saved = value; setStorageError(''); }).catch(() => setStorageError('本地保存失败。请导出文字记录，或移除较大的图片后重试。'));
    };
    checkpoint();
    const timer = setInterval(checkpoint, 800);
    return () => clearInterval(timer);
  }, [ready, saveDisabled, state.pending?.requestId]);
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const update = () => { document.documentElement.dataset.theme = state.preferences.theme === 'system' ? media.matches ? 'dark' : 'light' : state.preferences.theme; };
    update(); media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, [state.preferences.theme]);
  useEffect(() => { const update = () => setWindowWidth(innerWidth); addEventListener('resize', update); return () => removeEventListener('resize', update); }, []);
  useEffect(() => { if (!notice) return; const timer = setTimeout(() => setNotice(''), 3400); return () => clearTimeout(timer); }, [notice]);

  const requestId = state.pending?.requestId;
  const cancelNative = useCallback((expectedId?: string, fromCleanup = false) => {
    const active = nativeRequest.current;
    if (!active || (expectedId && active.id !== expectedId) || active.cancellation || (fromCleanup && active.cancelRequested)) return;
    active.cancelRequested = true;
    setCancelling(true);
    active.cancellation = active.controller.cancel().then(() => {
      if (nativeRequest.current === active) { nativeRequest.current = null; setNativeBusy(false); }
    }).catch(error => setNotice(typeof error === 'string' ? error : '停止请求未完成，请稍后重试。')).finally(() => {
      active.cancellation = undefined;
      setCancelling(false);
    });
  }, []);
  useEffect(() => {
    const pending = latest.current.pending;
    if (!pending) return;
    const target = latest.current.sessions.find(s => s.id === pending.sessionId);
    if (!target) return;
    if (target.messages.find(m => m.id === pending.messageId)?.source === 'native') {
      setNativeBusy(true);
      const controller = streamNative(target, pending.requestId, event => {
        if (event.requestId !== pending.requestId) return;
        if (event.type === 'phase') dispatch({ type: 'phase', requestId: event.requestId, phase: event.phase ?? 'preparing', current: event.current, total: event.total });
        if (event.type === 'text' && typeof event.text === 'string') dispatch({ type: 'text', requestId: event.requestId, text: event.text });
        if (['complete', 'error', 'cancelled'].includes(event.type) && nativeRequest.current?.id === pending.requestId) { nativeRequest.current = null; setNativeBusy(false); }
        if (event.type === 'complete') {
          if (typeof event.text === 'string') dispatch({ type: 'text', requestId: event.requestId, text: event.text });
          dispatch({ type: 'finish', requestId: event.requestId, runId: event.runId, metrics: event.metrics });
        }
        if (event.type === 'error') dispatch({ type: 'error', requestId: event.requestId, message: event.message ?? '模型运行失败，请重试。', runId: event.runId });
        if (event.type === 'cancelled' && latest.current.pending?.requestId === pending.requestId) dispatch({ type: 'stop' });
      });
      nativeRequest.current = { id: pending.requestId, controller };
      return () => cancelNative(pending.requestId, true);
    }
    const text = demoReply(target);
    let index = 0;
    let interval: ReturnType<typeof setInterval> | undefined;
    const timer = setTimeout(() => {
      interval = setInterval(() => {
        dispatch({ type: 'chunk', requestId: pending.requestId, text: text.slice(index, index + 5) });
        index += 5;
        if (index >= text.length) { clearInterval(interval); dispatch({ type: 'finish', requestId: pending.requestId }); }
      }, 35);
    }, 450);
    return () => { clearTimeout(timer); clearInterval(interval); };
  }, [requestId]);

  const cancelImageRead = useCallback(() => { upload.current++; setReading(false); }, []);
  const stopGeneration = useCallback(() => { cancelNative(); dispatch({ type: 'stop' }); }, [cancelNative]);
  function newChat() { cancelImageRead(); cancelNative(); dispatch({ type: 'new', id: uid(), now: Date.now() }); setDrawer(false); setTimeout(() => textarea.current?.focus(), 0); }
  const selectChat = useCallback((id: string) => { setDrawer(false); if (id === latest.current.activeId) return; cancelImageRead(); cancelNative(); dispatch({ type: 'select', id }); }, [cancelImageRead, cancelNative]);
  useEffect(() => {
    const handle = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && !dialog) {
        e.preventDefault(); if (mobile) setDrawer(true); else setCollapsed(false);
        setTimeout(() => document.getElementById('conversation-search')?.focus(), 40);
      }
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'o' && !dialog) { e.preventDefault(); newChat(); }
      if (e.key === 'Escape' && !dialog) setDrawer(false);
    };
    addEventListener('keydown', handle); return () => removeEventListener('keydown', handle);
  }, [dialog, mobile]);

  async function attach(file: File) {
    const identity = ++upload.current;
    const sessionId = latest.current.activeId;
    if (!sessionId) return;
    setReading(true);
    try {
      const image = await readImage(file);
      if (identity === upload.current && latest.current.activeId === sessionId) dispatch({ type: 'attach', sessionId, image });
    } catch (error) { if (identity === upload.current) setNotice(error instanceof Error ? error.message : '无法读取图片'); }
    finally { if (identity === upload.current) setReading(false); }
  }
  function paste(event: ClipboardEvent) {
    const item = [...event.clipboardData.items].find(i => i.type.startsWith('image/'));
    const file = item?.getAsFile(); if (file) { event.preventDefault(); void attach(file); }
  }
  const [switchingModel, setSwitchingModel] = useState(false);
  const modelBlocked = switchingModel || runtime.mode === 'checking' || runtime.mode === 'unavailable' || runtime.busy || importing;
  async function changeRuntime(modelId: string, backend: string) {
    if (switchingModel || importing || nativeBusy || runtime.busy || cancelling || state.pending) return;
    setSwitchingModel(true); setImportError('');
    try { setRuntime(await selectRuntime({ modelId, backend })); }
    catch (error) { setImportError(typeof error === 'string' ? error : '切换失败，请重试。'); }
    finally { setSwitchingModel(false); }
  }
  async function chooseModel() {
    if (switchingModel || importing || nativeBusy || runtime.busy || cancelling || state.pending) return;
    setImporting(true); setImportError(''); setImportProgress(null); setImportStopping(false);
    try { await importModel(setImportProgress); }
    catch (error) { setImportError(typeof error === 'string' ? error : '模型导入失败，请重试。'); }
    finally {
      try { setRuntime(await runtimeStatus()); } catch { setImportError('无法读取模型状态，请重启应用。'); }
      setImporting(false); setImportStopping(false);
    }
  }
  function send() { if (!reading && ready && !nativeBusy && !cancelling && !modelBlocked) dispatch({ type: 'start', requestId: uid(), userId: uid(), assistantId: uid(), now: Date.now(), source: runtime.mode === 'native' ? 'native' : 'demo' }); }
  const retry = useCallback(() => { if (!nativeBusy && !cancelling && !modelBlocked) dispatch({ type: 'retry', requestId: uid(), assistantId: uid(), now: Date.now(), source: runtime.mode === 'native' ? 'native' : 'demo' }); }, [nativeBusy, cancelling, modelBlocked, runtime.mode]);
  const openExample = useCallback(() => {
    const snapshot = latest.current;
    if (snapshot.sessions.some(s => s.id === 'example-lake')) selectChat('example-lake');
    else { cancelNative(); dispatch({ type: 'replace', state: { ...chatReducer(snapshot, { type: 'stop' }), activeId: 'example-lake', sessions: [exampleConversation(), ...snapshot.sessions] } }); setDrawer(false); }
  }, [cancelNative, selectChat]);
  const choosePrompt = useCallback((text: string) => { dispatch({ type: 'draft', text }); textarea.current?.focus(); }, []);
  const showImage = useCallback((image: ImageAttachment) => setDialog({ kind: 'image', image }), [setDialog]);
  const giveFeedback = useCallback((id: string, value: 'like' | 'dislike' | null) => dispatch({ type: 'feedback', id, value }), []);
  function exportChat(target: Conversation) {
    const current = latest.current.sessions.find(s => s.id === target.id);
    if (!current) { setDialog(null); setNotice('这段对话已不存在'); return; }
    const url = URL.createObjectURL(new Blob([exportMarkdown(current)], { type: 'text/markdown;charset=utf-8' }));
    const link = document.createElement('a'); link.href = url; link.download = `${current.title.replace(/[<>:"/\\|?*\x00-\x1F]/g, '_').slice(0, 60) || '对话'}.md`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000); setDialog(null); setNotice('已导出文字记录（不包含图片文件）');
  }
  function openOptions(target: Conversation) { setDialog({ kind: 'options', session: target }); }
  const closeDialog = () => setDialog(null);

  let modal = null;
  if (dialog?.kind === 'settings') modal = <Modal title="设置" onClose={closeDialog}>
    <div className="settings-section"><h3>外观</h3><div className="theme-options">{([['light', '浅色', Sun], ['dark', '深色', Moon], ['system', '跟随系统', Monitor]] as const).map(([value, title, Icon]) =>
      <button key={value} className={state.preferences.theme === value ? 'selected' : ''} aria-pressed={state.preferences.theme === value} onClick={() => dispatch({ type: 'preferences', value: { theme: value as Theme } })}><Icon size={20} /><span>{title}</span>{state.preferences.theme === value && <Check size={14} className="option-check" />}</button>)}</div>
      <div className="setting-row"><span>文字大小</span><div className="segmented"><button aria-pressed={state.preferences.fontSize === 'standard'} onClick={() => dispatch({ type: 'preferences', value: { fontSize: 'standard' } })}>标准</button><button aria-pressed={state.preferences.fontSize === 'large'} onClick={() => dispatch({ type: 'preferences', value: { fontSize: 'large' } })}>较大</button></div></div>
      <label className="setting-row"><span>桌面 Enter 发送<small>Shift + Enter 换行</small></span><input className="switch" type="checkbox" checked={state.preferences.enterToSend} onChange={e => dispatch({ type: 'preferences', value: { enterToSend: e.target.checked } })} /></label>
    </div>
    <div className="settings-section"><h3>模型与数据</h3><button className="setting-row link-row" onClick={() => setDialog({ kind: 'model' })}><span>{runtime.model}<small>{runtime.mode === 'native' ? runtime.engine : runtime.mode === 'demo' ? '界面演示' : '模型未就绪'}</small></span><ChevronRight size={18} /></button>
      <button className="setting-row danger-text" onClick={() => setDialog({ kind: 'clear' })}><span>清除所有对话</span><Trash2 size={18} /></button></div>
    <div className="about-app"><Logo size={22} /><div><strong>LLaVA</strong><span data-testid="native-info">{appInfo ? `Tauri · ${appInfo.platform} · v${appInfo.version}` : '浏览器预览 · v0.6.0'}</span></div></div>
  </Modal>;
  if (dialog?.kind === 'model') modal = <Modal title="模型" onClose={closeDialog}>
    <div className="model-card"><div className="model-logo"><Logo size={26} /></div><div><h3>{runtime.model}</h3><p>图像理解 · 视觉问答</p></div><span className="demo-tag">{runtime.mode === 'native' ? '本机' : runtime.mode === 'demo' ? '演示' : '未就绪'}</span></div>
    {runtime.selection && <fieldset className="runtime-options" disabled={switchingModel || importing || nativeBusy || runtime.busy || cancelling || !!state.pending}>
      <label className="model-choice">模型<select aria-label="选择模型" value={runtime.selection.modelId} onChange={e => void changeRuntime(e.target.value, runtime.selection!.backend)}>
        {runtime.models?.map(model => <option key={model.id} value={model.id}>{model.name}{model.installed ? ' · 已导入' : ` · 文件 ${(model.bytes / 1e9).toFixed(2)} GB`}</option>)}
      </select></label>
      <span className="runtime-label">运行模式 · CPU</span>
      <div className="backend-options">{runtime.backends?.map(backend => <button key={backend.id} aria-pressed={runtime.selection!.backend === backend.id} onClick={() => void changeRuntime(runtime.selection!.modelId, backend.id)}>
        <strong>{backend.name}</strong><small>{backend.description}</small>
      </button>)}</div>
    </fieldset>}
    {runtime.canMonitor && <button className="setting-row link-row monitor-link" onClick={() => setDialog({ kind: 'monitor' })}><span>内存与推理过程</span><Activity size={18} /></button>}
    <p className="dialog-copy">{runtime.message}{runtime.mode === 'demo' ? ' 回复为固定示例。' : ''}</p>
    {importError && <p className="dialog-copy danger-text" role="alert">{importError}</p>}
    {importing ? <div className="model-import" role="status">
      <p>{importStopping ? '正在取消…' : importProgress === null ? '选择模型文件夹' : `正在导入并校验 · ${importProgress}%`}</p>
      {importProgress !== null && <progress aria-label="模型导入进度" max={100} value={importProgress} />}
      <button className="secondary-button full-width" disabled={importStopping} onClick={() => { setImportStopping(true); cancelModelImport().catch(() => { setImportStopping(false); setImportError('无法取消，请稍后重试。'); }); }}>取消导入</button>
    </div> : runtime.canImport && !runtime.available ?
      <button className="primary-button full-width" disabled={switchingModel || nativeBusy || runtime.busy || cancelling || !!state.pending} onClick={chooseModel}>导入模型</button> :
      <button className="primary-button full-width" onClick={closeDialog}>知道了</button>}
  </Modal>;
  if (dialog?.kind === 'monitor') modal = <Modal title="运行状态" className="monitor-modal" onClose={closeDialog}><RuntimeMonitor runtime={runtime} onStop={stopGeneration} stopping={cancelling || runtime.busy} /></Modal>;
  if (dialog?.kind === 'image') modal = <Modal title="图片预览" className="image-modal" onClose={closeDialog}><img src={dialog.image.url} alt={dialog.image.name} /><p className="image-description">{dialog.image.name} · {dialog.image.width} × {dialog.image.height}</p></Modal>;
  if (dialog?.kind === 'options') modal = <Modal title="对话选项" onClose={closeDialog} className="action-sheet"><p className="sheet-subtitle">{dialog.session.title}</p>
    <button className="sheet-action" onClick={() => { setRename(dialog.session.title); setDialog({ kind: 'rename', session: dialog.session }); }}><Pencil size={18} />重命名</button>
    <button className="sheet-action" onClick={() => exportChat(dialog.session)}><Download size={18} />导出文字记录</button>
    <button className="sheet-action danger-text" onClick={() => setDialog({ kind: 'delete', session: dialog.session })}><Trash2 size={18} />删除对话</button>
  </Modal>;
  if (dialog?.kind === 'rename') modal = <Modal title="重命名对话" onClose={closeDialog}><form onSubmit={e => { e.preventDefault(); if (rename.trim()) { dispatch({ type: 'rename', id: dialog.session.id, title: rename }); closeDialog(); } }}><label className="form-label">对话名称<input autoFocus value={rename} maxLength={80} onChange={e => setRename(e.target.value)} /></label><div className="dialog-actions"><button type="button" className="secondary-button" onClick={closeDialog}>取消</button><button className="primary-button" disabled={!rename.trim()}>保存名称</button></div></form></Modal>;
  if (dialog?.kind === 'delete') modal = <Modal title="删除这段对话？" onClose={closeDialog}><p className="dialog-copy">“{dialog.session.title}”的对话记录将被删除，无法撤销。{runtime.mode === 'native' && '独立保存的实验记录会保留。'}</p><div className="dialog-actions"><button className="secondary-button" onClick={closeDialog}>保留对话</button><button className="danger-button" onClick={() => { cancelImageRead(); if (state.pending?.sessionId === dialog.session.id) cancelNative(); dispatch({ type: 'delete', id: dialog.session.id, replacementId: uid(), now: Date.now() }); closeDialog(); }}>确认删除</button></div></Modal>;
  if (dialog?.kind === 'clear') modal = <Modal title="清除所有对话？" onClose={closeDialog}><p className="dialog-copy">所有对话记录将被删除，外观设置会保留。{runtime.mode === 'native' && '独立保存的实验记录会保留。'}</p><div className="dialog-actions"><button className="secondary-button" onClick={closeDialog}>取消</button><button className="danger-button" onClick={() => { cancelImageRead(); cancelNative(); setSaveDisabled(false); dispatch({ type: 'clear', replacementId: uid(), now: Date.now() }); closeDialog(); }}>确认清除</button></div></Modal>;

  const shell = <div className={`app-shell ${mobile ? 'is-mobile' : ''}`} data-font={state.preferences.fontSize}
    onDragOver={e => { if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setDragging(true); } }}
    onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragging(false); }}
    onDrop={e => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files.length === 1) void attach(e.dataTransfer.files[0]); else if (e.dataTransfer.files.length) setNotice('一次只能添加一张图片'); }}>
    <div className="app-content" inert={dialog ? true : undefined}>
      <Sidebar sessions={state.sessions} activeId={state.activeId} mobile={mobile} open={mobile ? drawer : !collapsed} onClose={() => mobile ? setDrawer(false) : setCollapsed(true)} onNew={newChat} onSelect={selectChat} onOptions={openOptions} onSettings={() => setDialog({ kind: 'settings' })} />
      <main className={`chat-main ${session?.messages.length ? '' : 'is-empty'}`} inert={mobile && drawer ? true : undefined}>
        <header className="chat-header"><div className="header-left">
          {(mobile || collapsed) && <IconButton label="打开侧栏" onClick={() => mobile ? setDrawer(true) : setCollapsed(false)}><Menu size={21} /></IconButton>}
          <button className="model-selector" onClick={() => setDialog({ kind: 'model' })}>{runtime.model.startsWith('Qwen') ? 'Qwen3.5' : 'LLaVA'}<ChevronDown size={16} /></button>
          <span className="demo-tag" title={runtime.message} data-testid="runtime-mode">{runtime.mode === 'native' ? '本机' : runtime.mode === 'demo' ? '演示' : runtime.mode === 'checking' ? '检查中' : '未就绪'}</span>
        </div><div className="header-right">{!mobile && <button className="phone-preview-button" aria-label="手机预览" onClick={() => { setPreview(true); setDrawer(false); }}><Smartphone size={17} /><span>手机预览</span></button>}
          {runtime.canMonitor && <IconButton label="运行状态" onClick={() => setDialog({ kind: 'monitor' })}><Activity size={19} /></IconButton>}
          <IconButton label="新建对话" onClick={newChat}><PenLine size={19} /></IconButton>
          {!!session?.messages.length && <IconButton label="当前对话选项" onClick={() => openOptions(session)}><MoreHorizontal size={19} /></IconButton>}
        </div></header>
        {storageError && <div className="storage-error" role="alert"><AlertCircle size={17} /><span>{storageError}</span><button onClick={() => setDialog({ kind: 'settings' })}>设置</button></div>}
        {!ready ? <div className="opening">正在打开…</div> : <ChatView sessionId={session?.id} messages={session?.messages} busy={!!state.pending || nativeBusy || cancelling || modelBlocked} nativeMode={runtime.mode !== 'demo'} onPrompt={choosePrompt} onExample={openExample} onImage={showImage} onRetry={retry} onFeedback={giveFeedback} onNotice={setNotice} />}
        <Composer session={session} busy={!!state.pending || nativeBusy} stopping={cancelling || runtime.busy} blocked={!ready || modelBlocked} reading={reading} mobile={mobile} enterToSend={state.preferences.enterToSend} inputRef={textarea} onDraft={text => dispatch({ type: 'draft', text })} onSend={send} onStop={stopGeneration} onPick={() => fileInput.current?.click()} onRemove={() => state.activeId && dispatch({ type: 'attach', sessionId: state.activeId, image: null })} onPaste={paste} />
      </main>
    </div>
    <input ref={fileInput} type="file" hidden accept="image/jpeg,image/png,image/webp" onChange={e => { const file = e.target.files?.[0]; if (file) void attach(file); e.target.value = ''; }} />
    {dragging && <div className="drop-overlay"><ImagePlus size={36} /><span>松开以添加图片</span></div>}
    <Presence>{modal ? <Fragment key={dialogSequence.current}>{modal}</Fragment> : null}</Presence>
    <Presence>{notice ? <div className="toast" role="status"><span>{notice}</span><IconButton label="关闭提示" onClick={() => setNotice('')}><X size={15} /></IconButton></div> : null}</Presence>
  </div>;
  return preview ? <PhonePreview width={deviceWidth} keyboard={keyboard} onWidth={setDeviceWidth} onKeyboard={() => setKeyboard(k => !k)} onExit={() => { setPreview(false); setDrawer(false); }} >{shell}</PhonePreview> : shell;
}
