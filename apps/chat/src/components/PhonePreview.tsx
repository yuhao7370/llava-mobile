import type { ReactNode } from 'react';
import { ArrowLeft, BatteryFull, Keyboard, Signal, Wifi } from 'lucide-react';

export function PhonePreview({ width, keyboard, onWidth, onKeyboard, onExit, children }: {
  width: number; keyboard: boolean; onWidth: (value: number) => void; onKeyboard: () => void; onExit: () => void; children: ReactNode;
}) {
  return <div className="preview-workbench">
    <div className="preview-toolbar"><button className="preview-back" onClick={onExit}><ArrowLeft size={18} /><span>返回桌面</span></button><div className="preview-title">手机布局预览</div>
      <div className="device-widths" aria-label="手机宽度">{[360, 393, 430].map(value => <button key={value} aria-pressed={width === value} onClick={() => onWidth(value)}>{value}</button>)}</div>
      <button className={`keyboard-toggle ${keyboard ? 'selected' : ''}`} aria-pressed={keyboard} aria-label="模拟键盘" onClick={onKeyboard}><Keyboard size={18} /><span>模拟键盘</span></button>
    </div>
    <div className="phone-stage"><div className="device-frame" style={{ width }} data-keyboard={keyboard ? 'open' : 'closed'}>
      <div className="phone-status" aria-hidden="true"><span>9:41</span><div><Signal size={13} fill="currentColor" /><Wifi size={14} /><BatteryFull size={20} /></div></div>
      {children}
      {keyboard && <div className="simulated-keyboard" aria-label="模拟软键盘占位">{['QWERTYUIOP', 'ASDFGHJKL', 'ZXCVBNM'].map(row => <div className="key-row" key={row} aria-hidden="true">{Array.from(row).map(key => <span key={key}>{key}</span>)}</div>)}<div className="key-row" aria-hidden="true"><span>123</span><span className="space-key">空格</span><span>↵</span></div></div>}
      <div className="gesture-bar" aria-hidden="true"><span /></div>
    </div><div className="preview-caption">{width} px</div></div>
  </div>;
}
