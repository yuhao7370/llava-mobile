import { MoreHorizontal, Plus, Search, Settings, PanelLeftClose, X } from 'lucide-react';
import { useDeferredValue, useMemo, useRef, useState } from 'react';
import type { Conversation } from '../chat';
import { IconButton, Logo } from './ui';

type Props = {
  sessions: Conversation[]; activeId: string | null; mobile: boolean; open: boolean;
  onClose: () => void; onNew: () => void; onSelect: (id: string) => void;
  onOptions: (session: Conversation) => void; onSettings: () => void;
};
export function Sidebar({ sessions, activeId, mobile, open, onClose, onNew, onSelect, onOptions, onSettings }: Props) {
  const [search, setSearch] = useState('');
  const query = useDeferredValue(search.trim().toLowerCase());
  const searchCache = useRef(new WeakMap<Conversation['messages'], string>());
  const visible = useMemo(() => sessions.filter(s => {
    if (!s.messages.length && !s.titlePinned) return false;
    if (!query || s.title.toLowerCase().includes(query)) return true;
    let content = searchCache.current.get(s.messages);
    if (content === undefined) { content = s.messages.map(m => m.text).join(' ').toLowerCase(); searchCache.current.set(s.messages, content); }
    return content.includes(query);
  }), [sessions, query]);
  return <>
    {mobile && <button className={`drawer-backdrop ${open ? 'drawer-backdrop-open' : ''}`} aria-label="关闭侧栏" aria-hidden={!open} tabIndex={open ? 0 : -1} onClick={onClose} />}
    <aside className={`sidebar ${open ? 'sidebar-open' : ''}`} aria-label="会话侧栏" aria-hidden={!open} inert={!open ? true : undefined}>
      <div className="sidebar-brand"><div className="brand-lockup"><Logo size={22} /><span>LLaVA</span></div>
        <IconButton label="收起侧栏" onClick={onClose}>{mobile ? <X size={20} /> : <PanelLeftClose size={19} />}</IconButton>
      </div>
      <button className="new-chat-button" onClick={onNew}><Plus size={19} /><span>新对话</span><kbd>Ctrl ⇧ O</kbd></button>
      <label className="search-box"><Search size={18} /><input id="conversation-search" placeholder="搜索对话" value={search} onChange={e => setSearch(e.target.value)} /><kbd>Ctrl K</kbd></label>
      <div className="history-label">{search ? '搜索结果' : '近期'}</div>
      <nav className="history" aria-label="对话历史">
        {visible.map(s => <div className={`history-row ${s.id === activeId ? 'active' : ''}`} key={s.id}>
          <button className="history-select" aria-label={s.title} aria-current={s.id === activeId ? 'page' : undefined} onClick={() => onSelect(s.id)}><span>{s.title}</span></button>
          <IconButton label={`更多操作：${s.title}`} className="session-more" onClick={() => onOptions(s)}><MoreHorizontal size={18} /></IconButton>
        </div>)}
        {!visible.length && <div className="history-empty">{search ? '没有找到相关对话' : '还没有对话'}</div>}
      </nav>
      <div className="sidebar-bottom">
        <button className="settings-button" aria-label="设置" onClick={onSettings}><Settings size={18} /><span>设置</span></button>
      </div>
    </aside>
  </>;
}
