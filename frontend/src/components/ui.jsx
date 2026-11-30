import React from 'react';

export const LEVEL = {
  CRITICAL: { text: 'text-crit', bg: 'bg-crit/15', ring: 'ring-crit/40', dot: 'bg-crit', hex: '#ef4444' },
  HIGH: { text: 'text-high', bg: 'bg-high/15', ring: 'ring-high/40', dot: 'bg-high', hex: '#f97316' },
  MEDIUM: { text: 'text-med', bg: 'bg-med/15', ring: 'ring-med/40', dot: 'bg-med', hex: '#eab308' },
  LOW: { text: 'text-low', bg: 'bg-low/15', ring: 'ring-low/40', dot: 'bg-low', hex: '#22c55e' },
};

export function Card({ title, right, children, className = '', pad = true }) {
  return (
    <section className={`rounded-xl border border-ink-700/70 bg-ink-900/80 shadow-[0_1px_0_rgba(255,255,255,0.03)_inset] ${className}`}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-3 border-b border-ink-700/60 px-4 py-2.5">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-400">{title}</h3>
          <div className="flex items-center gap-2">{right}</div>
        </header>
      )}
      <div className={pad ? 'p-4' : ''}>{children}</div>
    </section>
  );
}

export function Stat({ label, value, sub, tone = 'text-slate-100', icon }) {
  return (
    <div className="rounded-xl border border-ink-700/70 bg-ink-900/80 px-4 py-3.5">
      <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.12em] text-slate-500">
        <span>{label}</span>{icon && <span className="text-slate-600">{icon}</span>}
      </div>
      <div className={`mt-1.5 font-mono text-3xl font-semibold tabular-nums ${tone}`}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

export function LevelBadge({ level, pulse }) {
  const l = LEVEL[level] || LEVEL.LOW;
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[11px] font-semibold ring-1 ${l.bg} ${l.text} ${l.ring}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${l.dot} ${pulse && level === 'CRITICAL' ? 'pulse-crit' : ''}`} />{level}
    </span>
  );
}

export function Button({ children, onClick, kind = 'default', disabled, className = '', title, type }) {
  const k = {
    default: 'bg-ink-800 hover:bg-ink-700 text-slate-200 ring-ink-600',
    primary: 'bg-cyan-500/90 hover:bg-cyan-400 text-ink-950 ring-cyan-300/40 font-semibold',
    danger: 'bg-crit/15 hover:bg-crit/25 text-red-300 ring-crit/40',
    ghost: 'bg-transparent hover:bg-ink-800 text-slate-300 ring-transparent',
  }[kind];
  return (
    <button type={type || 'button'} title={title} disabled={disabled} onClick={onClick}
      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm ring-1 transition disabled:opacity-40 disabled:cursor-not-allowed ${k} ${className}`}>
      {children}
    </button>
  );
}

export const Empty = ({ children }) => (
  <div className="flex h-full min-h-24 items-center justify-center rounded-lg border border-dashed border-ink-700 p-6 text-center text-sm text-slate-500">{children}</div>
);

export function Meter({ value, max = 100, color = '#22d3ee', label }) {
  const v = Math.max(0, Math.min(1, (value || 0) / max));
  return (
    <div>
      {label && <div className="mb-1 flex justify-between text-xs text-slate-400"><span>{label}</span><span className="font-mono">{Math.round(value || 0)}{max === 100 ? '' : ''}</span></div>}
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-ink-700">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${v * 100}%`, background: color }} />
      </div>
    </div>
  );
}

export function RiskGauge({ score = 0, level = 'LOW', size = 120 }) {
  const r = size / 2 - 10, c = Math.PI * r, v = Math.max(0, Math.min(100, score)) / 100;
  const col = (LEVEL[level] || LEVEL.LOW).hex;
  return (
    <svg width={size} height={size / 2 + 18} viewBox={`0 0 ${size} ${size / 2 + 18}`}>
      <path d={`M10 ${size / 2} A ${r} ${r} 0 0 1 ${size - 10} ${size / 2}`} fill="none" stroke="#243041" strokeWidth="9" strokeLinecap="round" />
      <path d={`M10 ${size / 2} A ${r} ${r} 0 0 1 ${size - 10} ${size / 2}`} fill="none" stroke={col} strokeWidth="9" strokeLinecap="round"
        strokeDasharray={`${c * v} ${c}`} style={{ transition: 'stroke-dasharray .6s' }} />
      <text x={size / 2} y={size / 2 - 2} textAnchor="middle" className="fill-slate-100 font-mono" fontSize={size / 4.2} fontWeight="600">{Math.round(score)}</text>
      <text x={size / 2} y={size / 2 + 15} textAnchor="middle" fill={col} fontSize="10" fontWeight="600" letterSpacing="1.5">{level}</text>
    </svg>
  );
}

export const Icon = {
  grid: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>,
  cam: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M3 7h11a2 2 0 0 1 2 2v1l5-3v10l-5-3v1a2 2 0 0 1-2 2H3z"/></svg>,
  upload: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>,
  crowd: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><circle cx="8" cy="8" r="3"/><circle cx="17" cy="9" r="2.5"/><path d="M2 20c0-3.3 2.7-6 6-6s6 2.7 6 6M14 20c0-2.5 1.3-5 4-5s4 2.5 4 5"/></svg>,
  bell: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M6 16V11a6 6 0 1 1 12 0v5l2 2H4zM10 20a2 2 0 0 0 4 0"/></svg>,
  chart: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M4 20V10m6 10V4m6 16v-7m6 7H2"/></svg>,
  timeline: <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M3 12h18M7 8v8M12 6v12M17 9v6"/></svg>,
};
