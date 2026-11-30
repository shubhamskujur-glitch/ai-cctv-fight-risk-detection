import React, { useEffect, useState, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import { useSocket, useSocketState, usePoll } from './api.js';
import { Icon, LevelBadge } from './components/ui.jsx';
import Overview from './pages/Overview.jsx';
import Monitoring from './pages/Monitoring.jsx';
import Upload from './pages/Upload.jsx';
import CrowdRisk from './pages/CrowdRisk.jsx';
import Alerts from './pages/Alerts.jsx';
import Models from './pages/Models.jsx';

const PAGES = [
  { id: 'overview', label: 'Overview', icon: Icon.grid, el: Overview },
  { id: 'monitor', label: 'CCTV Monitoring', icon: Icon.cam, el: Monitoring },
  { id: 'upload', label: 'Footage Analysis', icon: Icon.upload, el: Upload },
  { id: 'crowd', label: 'Crowd Risk', icon: Icon.crowd, el: CrowdRisk },
  { id: 'alerts', label: 'Alerts', icon: Icon.bell, el: Alerts },
  { id: 'models', label: 'Model Performance', icon: Icon.chart, el: Models },
];

function beep(level) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const tones = level === 'CRITICAL' ? [880, 660, 880] : [740];
    tones.forEach((f, i) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = f; o.type = 'square'; g.gain.value = 0.05;
      o.connect(g); g.connect(ctx.destination);
      o.start(ctx.currentTime + i * 0.18); o.stop(ctx.currentTime + i * 0.18 + 0.14);
    });
  } catch {}
}

function App() {
  const initial = (location.hash || '#overview').slice(1).split('/')[0];
  const [page, setPage] = useState(PAGES.some(p => p.id === initial) ? initial : 'overview');
  const [toasts, setToasts] = useState([]);
  const [sound, setSound] = useState(() => localStorage.getItem('sound') !== 'off');
  const [unread, setUnread] = useState(0);
  const ws = useSocketState();
  const [health] = usePoll('/api/health', 10000);
  const soundRef = useRef(sound); soundRef.current = sound;

  useEffect(() => { const f = () => { const p = location.hash.slice(1).split('/')[0]; if (PAGES.some(x => x.id === p)) setPage(p); }; window.addEventListener('hashchange', f); return () => window.removeEventListener('hashchange', f); }, []);
  const go = p => { location.hash = p; setPage(p); if (p === 'alerts') setUnread(0); };

  useSocket(m => {
    if (m.type !== 'alert') return;
    const a = m.data;
    if (!['CRITICAL', 'HIGH', 'MEDIUM'].includes(a.level)) return;
    setUnread(u => u + 1);
    setToasts(t => [{ ...a, key: a.id }, ...t].slice(0, 4));
    if (soundRef.current && a.level !== 'MEDIUM') beep(a.level);
    setTimeout(() => setToasts(t => t.filter(x => x.key !== a.id)), 9000);
  });

  const Page = PAGES.find(p => p.id === page).el;
  return (
    <div className="flex h-full">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-ink-700/70 bg-ink-900 md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <div className="grid h-8 w-8 place-items-center rounded-lg bg-cyan-400/15 ring-1 ring-cyan-400/40">
            <div className="h-2.5 w-2.5 rounded-full bg-cyan-300 shadow-[0_0_12px_#22d3ee]" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-wide text-slate-100">SENTINEL</div>
            <div className="text-[10px] uppercase tracking-[0.18em] text-slate-500">Behaviour analytics</div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 px-3">
          {PAGES.map(p => (
            <button key={p.id} onClick={() => go(p.id)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${page === p.id ? 'bg-ink-800 text-slate-50 ring-1 ring-ink-600' : 'text-slate-400 hover:bg-ink-850 hover:text-slate-200'}`}>
              {p.icon}<span>{p.label}</span>
              {p.id === 'alerts' && unread > 0 && <span className="ml-auto rounded-full bg-crit px-1.5 text-[10px] font-bold text-white">{unread}</span>}
            </button>
          ))}
        </nav>
        <div className="space-y-2 border-t border-ink-700/60 px-5 py-4 text-[11px] text-slate-500">
          <div className="flex items-center justify-between"><span>Realtime link</span>
            <span className={`inline-flex items-center gap-1.5 ${ws === 'online' ? 'text-low' : 'text-high'}`}><span className={`h-1.5 w-1.5 rounded-full ${ws === 'online' ? 'bg-low' : 'bg-high'}`} />{ws}</span></div>
          <div className="flex items-center justify-between"><span>Inference</span>
            <span className="font-mono text-slate-400">{health?.device?.gpu ? 'GPU' : 'CPU'}</span></div>
          <div className="flex items-center justify-between"><span>Models</span>
            <span className={health?.models_loaded ? 'text-low' : 'text-med'}>{health?.models_loaded ? 'loaded' : (health?.models_error ? 'error' : 'loading…')}</span></div>
          <label className="flex cursor-pointer items-center justify-between"><span>Alert sound</span>
            <input type="checkbox" checked={sound} onChange={e => { setSound(e.target.checked); localStorage.setItem('sound', e.target.checked ? 'on' : 'off'); }} className="accent-cyan-400" /></label>
          <p className="pt-1 leading-snug text-slate-600">Advisory system. A human operator reviews every alert before any intervention.</p>
        </div>
      </aside>
      <main className="scan min-w-0 flex-1 overflow-y-auto">
        <div className="sticky top-0 z-10 flex items-center gap-2 overflow-x-auto border-b border-ink-700/60 bg-ink-950/90 px-4 py-2 backdrop-blur md:hidden">
          {PAGES.map(p => <button key={p.id} onClick={() => go(p.id)} className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs ${page === p.id ? 'bg-ink-800 text-white' : 'text-slate-400'}`}>{p.label}</button>)}
        </div>
        <div className="mx-auto max-w-[1500px] p-5 lg:p-7"><Page go={go} /></div>
      </main>
      <div className="fixed bottom-5 right-5 z-50 w-96 space-y-2">
        {toasts.map(t => (
          <div key={t.key} onClick={() => go('alerts')} className="cursor-pointer rounded-xl border border-ink-600 bg-ink-850/95 p-3.5 shadow-2xl backdrop-blur">
            <div className="flex items-center justify-between"><LevelBadge level={t.level} pulse /><span className="font-mono text-[11px] text-slate-500">{t.camera_id}</span></div>
            <div className="mt-1.5 text-sm font-medium text-slate-100">{t.event}</div>
            <div className="mt-0.5 text-xs text-slate-400">{(t.observed || []).slice(0, 3).join(' · ')}</div>
            <div className="mt-1 text-[11px] text-slate-500">Risk {Math.round(t.risk_score)}/100 — {t.recommended}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
