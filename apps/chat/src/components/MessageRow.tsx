import { memo, useEffect, useRef, useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Check, Copy, RotateCcw, ThumbsUp, ThumbsDown } from 'lucide-react';
import type { ImageAttachment, Message } from '../chat';
import { IconButton, Logo } from './ui';
import { phaseLabel } from '../inference';

const markdownPlugins = [remarkGfm];
const markdownComponents: Components = {
  a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>,
  img: ({ alt }) => <span className="inline-image-label">[图片：{alt || '图片'}]</span>,
  table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>,
};
const MarkdownBody = memo(function MarkdownBody({ text }: { text: string }) {
  return <ReactMarkdown remarkPlugins={markdownPlugins} components={markdownComponents}>{text}</ReactMarkdown>;
});

type Props = { message: Message; last: boolean; busy: boolean; nativeMode: boolean;
  onImage: (image: ImageAttachment) => void; onRetry: () => void;
  onFeedback: (id: string, value: 'like' | 'dislike' | null) => void; onNotice: (text: string) => void };
export const MessageRow = memo(function MessageRow({ message: m, last, busy, nativeMode, onImage, onRetry, onFeedback, onNotice }: Props) {
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (copyTimer.current) clearTimeout(copyTimer.current); }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(m.text); setCopied(true);
      if (copyTimer.current) clearTimeout(copyTimer.current);
      copyTimer.current = setTimeout(() => setCopied(false), 1500);
    } catch { onNotice('复制失败，请选中文字后手动复制'); }
  }
  return <article className={`message message-${m.role}`} aria-label={m.role === 'user' ? '你的消息' : m.source === 'native' ? 'LLaVA 的回复' : 'LLaVA 的演示回复'}>
    {m.role === 'user' ? <div className="user-content">
      {m.image && <button className="message-image" onClick={() => onImage(m.image!)} aria-label={`查看图片：${m.image.name}`}><img src={m.image.url} alt={m.image.name} width={m.image.width} height={m.image.height} decoding="async" loading="lazy" /></button>}
      <div className="user-bubble">{m.text}</div>
    </div> : <div className="assistant-content">
      <div className="assistant-label"><Logo size={20} /><span>LLaVA</span>{nativeMode && m.source !== 'native' && <small>示例</small>}</div>
      {m.status === 'streaming' && m.source === 'native' && !m.text && <div className="inference-progress" role="status"><span>{phaseLabel(m.activity?.phase)}</span>{Number.isFinite(m.activity?.current) && Number.isFinite(m.activity?.total) && m.activity!.total! > 0 && <progress value={m.activity!.current} max={m.activity!.total} aria-label="模型处理进度" />}</div>}
      <div className={`markdown ${m.status === 'streaming' ? 'streaming' : ''}`}>
        {m.text ? <MarkdownBody text={m.text} /> : m.status === 'streaming' && m.source !== 'native' ? <div className="typing" role="status" aria-label="正在生成演示回复"><i /><i /><i /></div> : null}
      </div>
      {m.status === 'stopped' && <div className="stopped-label">已停止生成</div>}
      {m.status === 'error' && <div className="generation-error" role="alert">{m.error ?? '生成失败，请重试。'}</div>}
      {m.status !== 'streaming' && <div className="message-actions">
        <IconButton label={copied ? '已复制' : '复制回复'} motionKey={copied ? 'copied' : 'copy'} onClick={copy} disabled={!m.text}>{copied ? <Check size={16} /> : <Copy size={16} />}</IconButton>
        <IconButton label="有帮助" aria-pressed={m.feedback === 'like'} onClick={() => onFeedback(m.id, m.feedback === 'like' ? null : 'like')}><ThumbsUp size={16} /></IconButton>
        <IconButton label="需要改进" aria-pressed={m.feedback === 'dislike'} onClick={() => onFeedback(m.id, m.feedback === 'dislike' ? null : 'dislike')}><ThumbsDown size={16} /></IconButton>
        {last && <IconButton label={nativeMode ? '重新生成回复' : '重新生成演示回复'} disabled={busy} onClick={onRetry}><RotateCcw size={16} /></IconButton>}
      </div>}
    </div>}
  </article>;
});
