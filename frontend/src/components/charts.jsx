// Lightweight responsive SVG charts (line/area, bars, event timeline). No chart library required.
import React, { useMemo, useRef, useState, useEffect } from 'react';

function useWidth() {
  const ref = useRef(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(e => setW(Math.max(200, e[0].contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/** series: [{key, label, color, max?}] ; data: [{x, [key]: value}] */
export function LineChart({ data = [], series, height = 180, xFmt = v => v, yMax, bands = [], markers = [], onClickX, cursorX }) {
  const [ref, W] = useWidth();
  const [hover, setHover] = useState(null);
  const P = { l: 34, r: 10, t: 10, b: 22 };
  const w = W - P.l - P.r, h = height - P.t - P.b;
  const xs = data.map(d => d.x);
  const x0 = xs.length ? Math.min(...xs) : 0, x1 = xs.length ? Math.max(...xs) : 1;
  const ym = yMax ?? Math.max(1, ...data.flatMap(d => series.map(s => d[s.key] ?? 0)));
  const X = v => P.l + ((v - x0) / Math.max(x1 - x0, 1e-9)) * w;
  const Y = v => P.t + h - (v / ym) * h;
  const ticks = useMemo(() => Array.from({ length: 5 }, (_, i) => x0 + (i / 4) * (x1 - x0)), [x0, x1]);
  const near = hover != null && data.length ? data.reduce((a, b) => Math.abs(b.x - hover) < Math.abs(a.x - hover) ? b : a) : null;
  return (
    <div ref={ref} className="relative w-full select-none">
      <svg width={W} height={height}
        onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); setHover(x0 + ((e.clientX - r.left - P.l) / w) * (x1 - x0)); }}
        onMouseLeave={() => setHover(null)}
        onClick={() => onClickX && near && onClickX(near.x)} className={onClickX ? 'cursor-pointer' : ''}>
        {bands.map((b, i) => <rect key={i} x={X(b.x0)} width={Math.max(2, X(b.x1) - X(b.x0))} y={P.t} height={h} fill={b.color} opacity="0.16" />)}
        {[0, 0.25, 0.5, 0.75, 1].map(f => (
          <g key={f}><line x1={P.l} x2={W - P.r} y1={Y(f * ym)} y2={Y(f * ym)} stroke="#1f2a38" />
            <text x={P.l - 6} y={Y(f * ym) + 3} textAnchor="end" fontSize="9" fill="#64748b">{ym <= 1 ? f.toFixed(2) : Math.round(f * ym)}</text></g>
        ))}
        {ticks.map((t, i) => <text key={i} x={X(t)} y={height - 6} textAnchor="middle" fontSize="9" fill="#64748b">{xFmt(t)}</text>)}
        {series.map(s => {
          if (!data.length) return null;
          const pts = data.map(d => `${X(d.x)},${Y(Math.min(d[s.key] ?? 0, ym))}`).join(' ');
          return (
            <g key={s.key}>
              {s.fill && <polygon points={`${X(data[0].x)},${Y(0)} ${pts} ${X(data[data.length - 1].x)},${Y(0)}`} fill={s.color} opacity="0.12" />}
              <polyline points={pts} fill="none" stroke={s.color} strokeWidth={s.width || 1.8} strokeDasharray={s.dash} />
            </g>
          );
        })}
        {markers.map((m, i) => <line key={i} x1={P.l} x2={W - P.r} y1={Y(m.y)} y2={Y(m.y)} stroke={m.color} strokeDasharray="4 3" opacity="0.7" />)}
        {cursorX != null && cursorX >= x0 && cursorX <= x1 && <line x1={X(cursorX)} x2={X(cursorX)} y1={P.t} y2={P.t + h} stroke="#e2e8f0" strokeWidth="1" />}
        {near && <line x1={X(near.x)} x2={X(near.x)} y1={P.t} y2={P.t + h} stroke="#94a3b8" strokeDasharray="2 2" />}
      </svg>
      {near && (
        <div className="pointer-events-none absolute top-1 rounded-md border border-ink-600 bg-ink-850/95 px-2 py-1 text-[11px] shadow-lg"
          style={{ left: Math.min(W - 150, Math.max(0, X(near.x) + 8)) }}>
          <div className="font-mono text-slate-400">{xFmt(near.x)}</div>
          {series.map(s => <div key={s.key} style={{ color: s.color }}>{s.label}: {typeof near[s.key] === 'number' ? (near[s.key] <= 1 && ym <= 1 ? near[s.key].toFixed(2) : Math.round(near[s.key] * 10) / 10) : '-'}</div>)}
        </div>
      )}
      <div className="mt-1 flex flex-wrap gap-3 pl-8 text-[11px] text-slate-400">
        {series.map(s => <span key={s.key} className="inline-flex items-center gap-1.5"><span className="h-0.5 w-3 rounded" style={{ background: s.color }} />{s.label}</span>)}
      </div>
    </div>
  );
}

export function BarChart({ data = [], height = 150, color = '#22d3ee' }) {
  const [ref, W] = useWidth();
  const max = Math.max(1, ...data.map(d => d.value));
  const bw = (W - 20) / Math.max(1, data.length);
  return (
    <div ref={ref} className="w-full">
      <svg width={W} height={height}>
        {data.map((d, i) => {
          const h = ((height - 34) * d.value) / max;
          return (
            <g key={i}>
              <rect x={10 + i * bw + bw * 0.18} y={height - 20 - h} width={bw * 0.64} height={h} rx="3" fill={d.color || color} opacity="0.9" />
              <text x={10 + i * bw + bw / 2} y={height - 24 - h} textAnchor="middle" fontSize="10" fill="#cbd5e1" className="font-mono">{d.value}</text>
              <text x={10 + i * bw + bw / 2} y={height - 6} textAnchor="middle" fontSize="10" fill="#64748b">{d.label}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/** Horizontal event timeline; click an event to seek. */
export function EventTimeline({ duration, events = [], current = 0, onSeek, colors }) {
  const [ref, W] = useWidth();
  const X = t => 8 + (t / Math.max(duration, 1e-6)) * (W - 16);
  const ticks = Array.from({ length: 7 }, (_, i) => (i / 6) * duration);
  return (
    <div ref={ref} className="w-full">
      <svg width={W} height={54} className="cursor-pointer"
        onClick={e => { const r = e.currentTarget.getBoundingClientRect(); onSeek && onSeek(Math.max(0, ((e.clientX - r.left - 8) / (W - 16)) * duration)); }}>
        <rect x={8} y={14} width={W - 16} height={16} rx="4" fill="#131a24" stroke="#243041" />
        {events.map(e => (
          <rect key={e.id} x={X(e.start_s)} y={14} width={Math.max(3, X(e.end_s) - X(e.start_s))} height={16} rx="3"
            fill={colors[e.risk_level]} opacity="0.85" onClick={ev => { ev.stopPropagation(); onSeek && onSeek(e.start_s); }}>
            <title>{`${e.event} ${e.start}–${e.end} (${e.risk_level})`}</title>
          </rect>
        ))}
        <line x1={X(current)} x2={X(current)} y1={8} y2={36} stroke="#e2e8f0" strokeWidth="2" />
        {ticks.map((t, i) => <text key={i} x={X(t)} y={50} textAnchor="middle" fontSize="9" fill="#64748b" className="font-mono">
          {`${String(Math.floor(t / 60)).padStart(2, '0')}:${String(Math.floor(t % 60)).padStart(2, '0')}`}</text>)}
      </svg>
    </div>
  );
}
