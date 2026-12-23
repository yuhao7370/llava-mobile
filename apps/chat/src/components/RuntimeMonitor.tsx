import { memo, useEffect, useState } from 'react';
import { runtimeTelemetry, phaseLabel, type RuntimeStatus, type RuntimeTelemetry } from '../inference';

const MiB = 1024 * 1024;
function bytes(value?: number | null) {
  if (value == null || !Number.isFinite(value)) return '—';
  return value >= 1024 * MiB ? `${(value / (1024 * MiB)).toFixed(2)} GiB` : `${Math.round(value / MiB)} MiB`;
}
function componentName(name: string | null, layer?: number | null): string {
  if (layer != null) return `第 ${layer + 1} 层`;
  if (name?.startsWith('layer-')) return `第 ${Number(name.slice(6)) + 1} 层`;
  return ({ vision: '视觉模型', embedding: '词嵌入', output: '输出头', tied_weights: '共享词嵌入 / 输出头' } as Record<string, string>)[name ?? ''] ?? name ?? '';
}
const actions: Record<string, string> = { loading: '正在加载', loaded: '加载完成', restoring: '恢复缓存', computing: '正在计算', computed: '计算完成', retained: '保留权重', unloaded: '已释放' };
const statuses: Record<string, string> = { idle: '未开始', running: '运行中', complete: '已完成', error: '已中止', cancelled: '已停止' };
const modes: Record<string, string> = { compact: '省内存', hybrid: '平衡', resident: '标准' };

export const RuntimeMonitor = memo(function RuntimeMonitor({ runtime, onStop, stopping }: {
  runtime: RuntimeStatus; onStop: () => void; stopping: boolean;
}) {
  const [sample, setSample] = useState<RuntimeTelemetry | null>(null);
  const [error, setError] = useState('');
  const [series, setSeries] = useState<number[]>([]);
  useEffect(() => {
    let disposed = false, inFlight = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let lastRequest: string | null | undefined;
    const poll = async () => {
      if (disposed || document.hidden || inFlight) return;
      inFlight = true;
      try {
        const next = await runtimeTelemetry();
        if (disposed || document.hidden) return;
        const reset = lastRequest !== next.run.requestId; lastRequest = next.run.requestId;
        setSample(next); setError('');
        if (next.memory.processRssBytes != null) setSeries(prev => [...(reset ? [] : prev).slice(-59), next.memory.processRssBytes!]);
      } catch {
        if (!disposed) setError('暂时无法读取运行状态，正在重试。');
      } finally {
        inFlight = false;
        if (!disposed && !document.hidden) timer = setTimeout(poll, 500);
      }
    };
    const visibility = () => { clearTimeout(timer); if (!document.hidden) void poll(); };
    document.addEventListener('visibilitychange', visibility);
    void poll();
    return () => { disposed = true; clearTimeout(timer); document.removeEventListener('visibilitychange', visibility); };
  }, []);
  const run = sample?.run;
  const loaded = run?.layers.filter(layer => layer.loaded).length ?? 0;
  const completed = run?.layers.filter(layer => layer.executions > 0).length ?? 0;
  const upper = Math.max(256 * MiB, ...series) * 1.1;
  const points = series.map((n, i) => `${i * 360 / Math.max(1, series.length - 1)},${44 - n / upper * 40}`).join(' ');
  const active = run?.status === 'running';
  const stage = run?.phase === 'importing' ? '正在导入模型' : phaseLabel(run?.phase);
  return <div className="runtime-monitor" data-testid="runtime-monitor">
    <div className="monitor-heading"><span>{run?.model ? `${run.model.toLowerCase().includes('qwen') ? 'Qwen3.5 0.8B' : 'LLaVA 1.5 7B'} · ${modes[run.backend ?? ''] ?? ''}` : runtime.model}</span>
      <span className={active ? 'monitor-status active' : 'monitor-status'}>{run ? statuses[run.status] ?? run.status : '读取中'}</span></div>
    {run?.message && <p className="monitor-error" role="status">{run.message}</p>}
    {error && <p className="monitor-error" role="status">{error}</p>}
    <div className="memory-cards">
      <div><span>应用主进程</span><strong data-testid="memory-rss">{bytes(sample?.memory.processRssBytes)}</strong></div>
      <div><span>进程历史峰值</span><strong>{bytes(sample?.memory.processPeakRssBytes)}</strong></div>
      <div><span>系统可用</span><strong data-testid="memory-available">{bytes(sample?.memory.systemAvailableBytes)}</strong></div>
    </div>
    {series.length > 1 && <svg className="memory-trend" viewBox="0 0 360 48" preserveAspectRatio="none" role="img" aria-label="最近主进程内存采样趋势"><polyline points={points} fill="none" stroke="currentColor" strokeWidth="1.7" vectorEffect="non-scaling-stroke" /></svg>}
    <p className="monitor-note">RSS 包含共享页，不含独立 WebView 子进程。峰值为进程启动以来的记录。</p>
    {runtime.startMemoryMiB != null && <p className="monitor-budget">所选模式：启动需 {bytes(runtime.startMemoryMiB * MiB)} 可用，低于 {bytes((runtime.stopMemoryMiB ?? 512) * MiB)} 停止。</p>}
    <section className="execution-stage">
      <div className="execution-heading"><strong>{active ? stage : run?.requestId ? '最近一次运行' : '等待开始'}</strong><span>{run?.requestId ? `${(run.elapsedMs / 1000).toFixed(1)} s` : ''}</span></div>
      {active && <p data-testid="current-operation">{run?.component ? `${actions[run.action ?? ''] ?? ''} · ${componentName(run.component, run.currentLayer)}` : stage}</p>}
      {!!run?.total && run.current != null && <progress aria-label="当前层输入处理进度" value={run.current} max={run.total} />}
      {!!run?.inputTokens && <div className="token-progress"><span>输入 {run.inputTokens} token</span><span>已生成 {run.generatedTokens} / {run.maxNewTokens}</span></div>}
    </section>
    {!!run?.layers.length && <section className="layer-section">
      <div className="execution-heading"><strong>解码层</strong><span data-testid="loaded-layers">已加载 {loaded} / {run.layers.length} · 已执行 {completed}</span></div>
      <div className="layer-grid">{run.layers.map(layer => {
        const state = active && run.currentLayer === layer.index && ['loading', 'restoring', 'computing'].includes(layer.state) ? 'current' : layer.loaded ? 'loaded' : layer.executions ? 'visited' : 'waiting';
        const label = `第 ${layer.index + 1} 层 · ${actions[layer.state] ?? '未加载'} · 加载 ${layer.loads} 次 · 执行 ${layer.executions} 次`;
        return <span key={layer.index} data-testid={`layer-${layer.index}`} data-state={state} title={label} aria-label={label}>{String(layer.index + 1).padStart(2, '0')}</span>;
      })}</div>
      <div className="layer-legend"><span data-state="waiting">未加载</span><span data-state="visited">已执行</span><span data-state="loaded">已加载</span><span data-state="current">当前</span></div>
      <p className="monitor-note">已加载表示模块仍打开，实际内存以 RSS 为准。</p>
    </section>}
    {!!run?.loadedComponents.filter(name => !name.startsWith('layer-')).length && <p className="loaded-extras">其他已加载：{run.loadedComponents.filter(name => !name.startsWith('layer-')).map(name => componentName(name)).join('、')}</p>}
    {!!run?.entries.length && <details className="execution-log"><summary>过程记录 · 最近 {run.entries.length} 条</summary>
      <ol>{[...run.entries].reverse().map(entry => <li key={entry.sequence}><time>{(entry.elapsedMs / 1000).toFixed(2)}s</time><span>{actions[entry.action] ?? entry.action} · {componentName(entry.component, entry.layer)}</span></li>)}</ol>
    </details>}
    {active && run?.phase !== 'importing' && <button className="secondary-button full-width" disabled={stopping} onClick={onStop}>{stopping ? '正在停止…' : '停止生成'}</button>}
  </div>;
});
