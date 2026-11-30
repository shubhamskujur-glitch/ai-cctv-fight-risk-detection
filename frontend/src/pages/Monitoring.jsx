import React, { useState } from 'react';
import { usePoll, useSocket, post, api, pct } from '../api.js';
import { Card, LevelBadge, Button, Empty, RiskGauge, Meter } from '../components/ui.jsx';

function AddCamera({ jobs, onDone }) {
  const [f, setF] = useState({ name: '', location: '', source_type: 'file', source: '' });
  const [err, setErr] = useState(null);
  const set = (k, v) => setF(s => ({ ...s, [k]: v }));
  const submit = async e => {
    e.preventDefault(); setErr(null);
    try { await post('/api/cameras', { ...f, name: f.name || f.location || 'Camera' }); setF({ name: '', location: '', source_type: 'file', source: '' }); onDone(); }
    catch (x) { setErr(x.message); }
  };
  const inp = 'w-full rounded-lg border border-ink-600 bg-ink-850 px-3 py-1.5 text-sm text-slate-200 outline-none focus:border-cyan-400';
  return (
    <form onSubmit={submit} className="grid gap-3 md:grid-cols-5">
      <input className={inp} placeholder="Camera name" value={f.name} onChange={e => set('name', e.target.value)} />
      <input className={inp} placeholder="Location (e.g. Main Entrance)" value={f.location} onChange={e => set('location', e.target.value)} />
      <select className={inp} value={f.source_type} onChange={e => set('source_type', e.target.value)}>
        <option value="file">Video file (simulated live, looped)</option>
        <option value="rtsp">RTSP stream</option>
        <option value="http">HTTP/MJPEG stream</option>
        <option value="webcam">Local webcam</option>
      </select>
      {f.source_type === 'file' ? (
        <select className={inp} value={f.source} onChange={e => set('source', e.target.value)}>
          <option value="">Select an uploaded video…</option>
          {(jobs || []).map(j => <option key={j.id} value={j.path}>{j.filename}</option>)}
        </select>
      ) : (
        <input className={inp} placeholder={f.source_type === 'webcam' ? 'Device index, e.g. 0' : 'rtsp://user:pass@ip:554/stream'} value={f.source} onChange={e => set('source', e.target.value)} />
      )}
      <Button kind="primary" type="submit" disabled={!f.source}>Add & start camera</Button>
      {err && <div className="text-sm text-red-300 md:col-span-5">{err}</div>}
    </form>
  );
}

function CameraTile({ c, onChange, big, onFocus }) {
  const live = c.state === 'live';
  return (
    <div className={`overflow-hidden rounded-xl border ${c.risk_level === 'CRITICAL' ? 'border-crit' : c.risk_level === 'HIGH' ? 'border-high' : 'border-ink-700'} bg-ink-900`}>
      <div className="relative bg-black">
        {live ? <img src={`/api/cameras/${c.camera_id}/stream.mjpg`} className="aspect-video w-full object-contain" onClick={onFocus} />
          : <div className="grid aspect-video place-items-center text-sm text-slate-500">{c.state === 'error' ? `Error: ${c.error || ''}` : 'Camera stopped'}</div>}
        <div className="absolute left-2 top-2 flex items-center gap-1.5 rounded bg-black/60 px-2 py-0.5 font-mono text-[11px] text-slate-200">
          <span className={`h-1.5 w-1.5 rounded-full ${live ? 'bg-red-500 animate-pulse' : 'bg-slate-500'}`} />{live ? 'LIVE' : c.state?.toUpperCase()} · {c.camera_id}
        </div>
      </div>
      <div className="space-y-2 p-3">
        <div className="flex items-center justify-between">
          <div><div className="text-sm font-medium text-slate-100">{c.name}</div><div className="text-xs text-slate-500">{c.location || c.source_type}</div></div>
          <LevelBadge level={c.risk_level || 'LOW'} pulse />
        </div>
        {live && <div className="grid grid-cols-4 gap-2 text-center text-[11px]">
          <div className="rounded bg-ink-850 py-1"><div className="font-mono text-base text-slate-100">{c.n_persons ?? 0}</div>people</div>
          <div className="rounded bg-ink-850 py-1"><div className="font-mono text-base text-slate-100">{Math.round(c.risk_score || 0)}</div>risk</div>
          <div className="rounded bg-ink-850 py-1"><div className="font-mono text-base text-slate-100">{pct(c.fight_prob)}</div>fight p</div>
          <div className="rounded bg-ink-850 py-1"><div className="font-mono text-base text-slate-100">{pct(c.anomaly_pct)}</div>anomaly</div>
        </div>}
        {big && live && (c.observed_behaviour || []).length > 0 && <div className="text-xs text-high">{c.observed_behaviour.join(' · ')}</div>}
        <div className="flex gap-2">
          {live ? <Button onClick={() => post(`/api/cameras/${c.camera_id}/stop`).then(onChange)}>Stop</Button>
            : <Button onClick={() => post(`/api/cameras/${c.camera_id}/start`).then(onChange)}>Start</Button>}
          <Button kind="ghost" onClick={() => api(`/api/cameras/${c.camera_id}`, { method: 'DELETE' }).then(onChange)}>Remove</Button>
          {live && <Button kind="ghost" onClick={onFocus}>Focus</Button>}
        </div>
      </div>
    </div>
  );
}

export default function Monitoring() {
  const [cams, reload] = usePoll('/api/cameras', 3000);
  const [jobs] = usePoll('/api/jobs', 0);
  const [live, setLive] = useState({});
  const [focus, setFocus] = useState(null);
  useSocket(m => { if (m.type === 'camera_status') setLive(s => ({ ...s, [m.data.camera_id]: m.data })); });
  const list = (cams || []).map(c => ({ ...c, ...(live[c.camera_id] && c.state === 'live' ? live[c.camera_id] : {}) }));
  const f = list.find(c => c.camera_id === focus);
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">CCTV monitoring</h1>
        <p className="text-sm text-slate-500">Person detection, temporary tracking IDs and real-time behaviour scores for every feed. No faces are recognised and no identities are inferred.</p>
      </div>
      <Card title="Add camera"><AddCamera jobs={jobs} onDone={reload} /></Card>
      {f && f.state === 'live' && (
        <Card title={`Focused · ${f.camera_id}`} right={<Button kind="ghost" onClick={() => setFocus(null)}>Close</Button>}>
          <div className="grid gap-4 lg:grid-cols-3">
            <img src={`/api/cameras/${f.camera_id}/stream.mjpg`} className="w-full rounded-lg bg-black lg:col-span-2" />
            <div className="space-y-3">
              <div className="flex justify-center"><RiskGauge score={f.risk_score || 0} level={f.risk_level || 'LOW'} size={160} /></div>
              <Meter label="Fight probability" value={(f.fight_prob || 0) * 100} color="#ef4444" />
              <Meter label="Anomaly percentile" value={(f.anomaly_pct || 0) * 100} color="#a78bfa" />
              <div className="text-xs text-slate-400">Behaviour indicators</div>
              {Object.entries(f.indicators || {}).map(([k, v]) => <Meter key={k} label={k.replace(/_/g, ' ')} value={v * 100} color={v >= 0.5 ? '#f97316' : '#22d3ee'} />)}
              <div className="rounded-lg bg-ink-850 p-2 text-xs text-slate-300">{f.recommended_action}</div>
            </div>
          </div>
        </Card>
      )}
      {list.length === 0 ? <Empty>No cameras configured.</Empty> : (
        <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {list.map(c => <CameraTile key={c.camera_id} c={c} onChange={reload} onFocus={() => setFocus(c.camera_id)} />)}
        </div>
      )}
    </div>
  );
}
