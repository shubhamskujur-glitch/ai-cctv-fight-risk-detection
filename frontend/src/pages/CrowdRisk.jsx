import React, { useEffect, useState } from 'react';
import { api, usePoll, useSocket, fmtTime, pct } from '../api.js';
import { Card, Empty, RiskGauge, Meter, LevelBadge } from '../components/ui.jsx';
import { LineChart } from '../components/charts.jsx';

const IND_LABEL = {
  rapid_approach: 'Rapid approach', repeated_contact: 'Repeated physical contact', intense_interaction: 'Intense close-range motion',
  escalating_motion: 'Escalating movement', sudden_aggressive: 'Sudden aggressive movement', chasing: 'Chasing / pursuit', fall_struggle: 'Fall / struggle',
};

export default function CrowdRisk() {
  const [cams] = usePoll('/api/cameras', 3000);
  const [sel, setSel] = useState(null);
  const [hist, setHist] = useState([]);
  const [live, setLive] = useState({});
  const live_cams = (cams || []).filter(c => c.state === 'live');
  useEffect(() => { if (!sel && live_cams.length) setSel(live_cams[0].camera_id); }, [cams]);
  useEffect(() => { if (!sel) return; const f = () => api(`/api/cameras/${sel}/history`).then(setHist).catch(() => {}); f(); const i = setInterval(f, 2000); return () => clearInterval(i); }, [sel]);
  useSocket(m => { if (m.type === 'camera_status') setLive(s => ({ ...s, [m.data.camera_id]: m.data })); });
  const c = sel ? { ...(live_cams.find(x => x.camera_id === sel) || {}), ...(live[sel] || {}) } : null;
  const data = hist.map(h => ({ x: h.time, risk: h.risk_score, persons: h.n_persons, anomaly: h.anomaly_pct * 100, motion: Math.min(100, h.motion * 100) }));
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Crowd risk analysis</h1>
        <p className="text-sm text-slate-500">Movement intensity, interaction patterns and escalation indicators per scene. <span className="text-slate-400">Crowd size is shown for context only and never raises the risk score by itself.</span></p>
      </div>
      {live_cams.length === 0 ? <Empty>No live camera. Start one in CCTV Monitoring to see crowd analytics.</Empty> : (
        <>
          <div className="flex flex-wrap gap-2">
            {live_cams.map(x => (
              <button key={x.camera_id} onClick={() => setSel(x.camera_id)} className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm ring-1 ${sel === x.camera_id ? 'bg-ink-800 ring-cyan-400/50' : 'bg-ink-900 ring-ink-700'}`}>
                <span className="font-mono">{x.camera_id}</span><LevelBadge level={(live[x.camera_id] || x).risk_level || 'LOW'} />
              </button>
            ))}
          </div>
          {c && (
            <div className="grid gap-5 xl:grid-cols-3">
              <Card title="Scene" className="xl:col-span-2">
                <img src={`/api/cameras/${c.camera_id}/stream.mjpg`} className="w-full rounded-lg bg-black" />
                <p className="mt-2 text-[11px] text-slate-500">Boxes turn orange/red only for individuals involved in the interaction that raised the score (temporary tracking IDs).</p>
              </Card>
              <div className="space-y-5">
                <Card title="Escalation risk">
                  <div className="flex justify-center"><RiskGauge score={c.risk_score || 0} level={c.risk_level || 'LOW'} size={170} /></div>
                  <div className="mt-2 grid grid-cols-3 gap-2 text-center text-[11px] text-slate-400">
                    <div className="rounded bg-ink-850 py-1.5"><div className="font-mono text-lg text-slate-100">{c.n_persons ?? 0}</div>people detected</div>
                    <div className="rounded bg-ink-850 py-1.5"><div className="font-mono text-lg text-slate-100">{(c.track_ids || []).length}</div>tracked (2 s)</div>
                    <div className="rounded bg-ink-850 py-1.5"><div className="font-mono text-lg text-slate-100">{pct(c.anomaly_pct)}</div>anomaly pct.</div>
                  </div>
                  {c.risk_level && c.risk_level !== 'LOW' && <div className="mt-3 rounded-lg border border-high/40 bg-high/10 p-2.5 text-xs text-orange-200">
                    <div className="font-semibold">Area requires security review</div>
                    <div>IDs involved: {(c.involved_ids || []).join(', ') || '—'}</div>
                    <div className="mt-1 text-orange-300/80">{c.recommended_action}</div>
                  </div>}
                </Card>
                <Card title="Behaviour indicators">
                  <div className="space-y-2.5">
                    {Object.entries(IND_LABEL).map(([k, l]) => <Meter key={k} label={l} value={((c.indicators || {})[k] || 0) * 100} color={((c.indicators || {})[k] || 0) >= 0.5 ? '#f97316' : '#22d3ee'} />)}
                    <Meter label="Crowd movement intensity" value={Math.min(100, (c.motion_intensity || 0) * 100)} color="#a78bfa" />
                    <Meter label="Fastest individual (body-heights/s ×10)" value={Math.min(100, (c.max_speed || 0) * 10)} color="#64748b" />
                  </div>
                </Card>
              </div>
              <Card title="Risk vs. crowd size (last 2 minutes)" className="xl:col-span-2">
                <LineChart data={data} height={210} xFmt={x => new Date(x * 1000).toLocaleTimeString()} yMax={100}
                  series={[{ key: 'risk', label: 'Escalation risk', color: '#f97316', fill: true }, { key: 'anomaly', label: 'Anomaly percentile', color: '#a78bfa', dash: '4 3' }, { key: 'motion', label: 'Movement intensity', color: '#22d3ee' }]} />
              </Card>
              <Card title="People detected over time">
                <LineChart data={data} height={210} xFmt={x => new Date(x * 1000).toLocaleTimeString()}
                  series={[{ key: 'persons', label: 'People in frame', color: '#94a3b8', fill: true }]} />
              </Card>
              <Card title="Individuals in scene (current)" className="xl:col-span-3">
                <div className="flex flex-wrap gap-2">
                  {Object.entries(c.states || {}).map(([id, s]) => (
                    <span key={id} className={`rounded-md px-2 py-1 font-mono text-xs ring-1 ${(c.involved_ids || []).includes(+id) && c.risk_level !== 'LOW' ? 'bg-high/15 text-orange-200 ring-high/40' : 'bg-ink-850 text-slate-300 ring-ink-700'}`}>ID {id} · {s}</span>
                  ))}
                  {Object.keys(c.states || {}).length === 0 && <span className="text-sm text-slate-500">No one tracked right now.</span>}
                </div>
              </Card>
            </div>
          )}
        </>
      )}
    </div>
  );
}
