import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowUpRight, Image, ScanText, Sparkles } from 'lucide-react';
import type { ImageAttachment, Message } from '../chat';
import { IconButton, Logo } from './ui';
import { MessageRow } from './MessageRow';

const noMessages: Message[] = [];
type Props = { sessionId?: string; messages?: Message[]; busy: boolean; nativeMode: boolean;
  onPrompt: (prompt: string) => void; onExample: () => void; onImage: (image: ImageAttachment) => void; onRetry: () => void;
  onFeedback: (id: string, value: 'like' | 'dislike' | null) => void; onNotice: (text: string) => void };
export const ChatView = memo(function ChatView({ sessionId, messages = noMessages, busy, nativeMode, onPrompt, onExample, onImage, onRetry, onFeedback, onNotice }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const scrollFrame = useRef(0);
  const [away, setAway] = useState(false);
  const last = messages.at(-1);
  const followLatest = useCallback(() => {
    if (scrollFrame.current) return;
    scrollFrame.current = requestAnimationFrame(() => {
      scrollFrame.current = 0;
      if (stick.current && scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
    });
  }, []);
  useEffect(() => () => { cancelAnimationFrame(scrollFrame.current); scrollFrame.current = 0; }, []);
  useLayoutEffect(() => { stick.current = true; setAway(false); followLatest(); }, [sessionId, followLatest]);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const observer = new ResizeObserver(followLatest);
    observer.observe(el);
    if (el.firstElementChild) observer.observe(el.firstElementChild);
    return () => observer.disconnect();
  }, [sessionId, !!messages.length, followLatest]);
  useLayoutEffect(followLatest, [last?.text, messages.length, followLatest]);
  return <div className="chat-stage">
    <div className="messages-scroll" ref={scroller} onScroll={e => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90; setAway(!stick.current); }}>
      {!messages.length ? <div className="welcome">
        <div className="welcome-logo"><Logo size={44} /></div>
        <h1>有什么想问的？</h1>
        <div className="suggestions">
          <button onClick={() => onPrompt('请描述这张图片中的场景和主要内容。')}><Image size={18} />描述图片</button>
          <button onClick={() => onPrompt('请提取图片中的文字，并整理成清晰的段落。')}><ScanText size={18} />提取文字</button>
          <button onClick={() => onPrompt('这张图片里有哪些值得留意的细节？')}><Sparkles size={18} />发现细节</button>
        </div>
        <button className="example-link" aria-label="打开示例对话" onClick={onExample}>查看示例对话<ArrowUpRight size={16} /></button>
      </div> : <div className="message-list" key={sessionId}>
        {messages.map((message, index) => <MessageRow key={message.id} message={message} last={index === messages.length - 1} busy={index === messages.length - 1 && busy}
          nativeMode={nativeMode} onImage={onImage} onRetry={onRetry} onFeedback={onFeedback} onNotice={onNotice} />)}
      </div>}
    </div>
    {away && <IconButton className="jump-bottom" label="回到最新消息" onClick={() => { stick.current = true; setAway(false); scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' }); }}><ArrowDown size={18} /></IconButton>}
  </div>;
});
