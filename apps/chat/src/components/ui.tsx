import { useEffect, useLayoutEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { X } from 'lucide-react';

export function Logo({ size = 24 }: { size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <rect x="2.6" y="2.6" width="18.8" height="18.8" rx="6.2" stroke="currentColor" strokeWidth="2" />
    <circle cx="12" cy="12" r="3.9" fill="currentColor" />
  </svg>;
}
export function IconButton({ label, children, className = '', motionKey, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; motionKey?: string }) {
  return <button type="button" className={`icon-button ${className}`} aria-label={label} title={label} {...props}>{motionKey ? <span className="control-icon" key={motionKey}>{children}</span> : children}</button>;
}

/** Retain an inert visual snapshot for exit motion; logical close is immediate. */
export function Presence({ children }: { children: ReactNode }) {
  const open = children !== null && children !== false && children !== undefined;
  const [mounted, setMounted] = useState(open);
  const previous = useRef<ReactNode>(children);
  useLayoutEffect(() => { if (open) previous.current = children; }, [open, children]);
  useLayoutEffect(() => {
    if (open) { setMounted(true); return; }
    const clear = () => { previous.current = null; setMounted(false); };
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { clear(); return; }
    const timer = setTimeout(clear, 160);
    return () => clearTimeout(timer);
  }, [open]);
  if (!open && !mounted) return null;
  return <div className="overlay-presence" data-state={open ? 'open' : 'closing'} inert={!open ? true : undefined} aria-hidden={!open ? true : undefined}>{open ? children : previous.current}</div>;
}
export function Modal({ title, onClose, children, className = '' }: { title: string; onClose: () => void; children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const close = useRef(onClose); close.current = onClose;
  useEffect(() => {
    const container = ref.current!;
    const focusable = () => [...container.querySelectorAll<HTMLElement>('button:not([disabled]), input, select, textarea, a[href], [tabindex="0"]')];
    (container.querySelector<HTMLElement>('[autofocus]') ?? focusable()[0])?.focus();
    const handle = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close.current(); }
      if (event.key !== 'Tab') return;
      const items = focusable();
      if (event.shiftKey && document.activeElement === items[0]) { event.preventDefault(); items.at(-1)?.focus(); }
      if (!event.shiftKey && document.activeElement === items.at(-1)) { event.preventDefault(); items[0]?.focus(); }
    };
    container.addEventListener('keydown', handle);
    return () => { container.removeEventListener('keydown', handle); };
  }, [title]);
  return <div className="modal-layer" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div ref={ref} className={`modal ${className}`} role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal-heading"><h2>{title}</h2><IconButton label={`关闭${title}`} onClick={onClose}><X size={20} /></IconButton></div>
      {children}
    </div>
  </div>;
}
