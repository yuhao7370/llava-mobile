import { useLayoutEffect, type RefObject, type ClipboardEvent } from 'react';
import { ArrowUp, ImagePlus, Square, X, LoaderCircle } from 'lucide-react';
import type { Conversation } from '../chat';
import { IconButton } from './ui';

type Props = { session?: Conversation; busy: boolean; stopping: boolean; blocked: boolean; reading: boolean; mobile: boolean; enterToSend: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>; onDraft: (text: string) => void; onSend: () => void; onStop: () => void;
  onPick: () => void; onRemove: () => void; onPaste: (event: ClipboardEvent) => void };
export function Composer({ session, busy, stopping, blocked, reading, mobile, enterToSend, inputRef, onDraft, onSend, onStop, onPick, onRemove, onPaste }: Props) {
  useLayoutEffect(() => { const el = inputRef.current; if (el) { el.style.height = 'auto'; el.style.height = Math.min(el.scrollHeight, mobile ? 112 : 160) + 'px'; } }, [session?.draft, mobile, inputRef]);
  return <div className="composer-area">
    <form className="composer" onSubmit={e => { e.preventDefault(); onSend(); }}>
      {session?.attachment && <div className="attachment-preview"><img src={session.attachment.url} alt="待发送图片" /><span>{session.attachment.name}</span><IconButton label="移除图片" onClick={onRemove}><X size={15} /></IconButton></div>}
      <textarea ref={inputRef} value={session?.draft ?? ''} onChange={e => onDraft(e.target.value)} onPaste={onPaste}
        placeholder="发送消息，或添加一张图片…" aria-label="消息" rows={1} maxLength={8000}
        onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229 && !mobile && enterToSend) { e.preventDefault(); if (!busy && !reading && !stopping && !blocked) onSend(); } }} />
      <div className="composer-tools">
        <IconButton label="添加图片" disabled={reading} onClick={onPick}>{reading ? <LoaderCircle size={20} className="spin" /> : <ImagePlus size={20} />}</IconButton>
        {stopping ? <IconButton label="正在停止" motionKey="stopping" className="send-button" disabled><LoaderCircle size={19} className="spin" /></IconButton> : busy ? <IconButton label="停止生成" motionKey="stop" className="send-button stop-button" onClick={event => { event.preventDefault(); onStop(); }}><Square size={14} fill="currentColor" /></IconButton> :
          <IconButton type="submit" label="发送消息" motionKey="send" className="send-button" disabled={blocked || reading || (!session?.draft.trim() && !session?.attachment)}><ArrowUp size={20} strokeWidth={2.4} /></IconButton>}
      </div>
    </form>
  </div>;
}
