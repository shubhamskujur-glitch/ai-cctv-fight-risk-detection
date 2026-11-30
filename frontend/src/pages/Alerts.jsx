import React, { useState } from 'react';
import { usePoll, useSocket, post, fmtTime, fmtTs, pct } from '../api.js';
import { Card, LevelBadge, Button, Empty, LEVEL } from '../components/ui.jsx';

export default function Alerts({ go }) {
  const [status, setStatus] = useState('open');
  const [level, setLevel] = useState('');
  const [alerts, reload] = usePoll(`/api/alerts?limit=300${level ? `&level=${level}` : ''}`, 5000, [level]);
  const [sel, setSel] = useState(null);
  const [test, setTest] = useState(null);
  const [health] = usePoll('/api/health', 0);
  useSocket(m => { if (m.type === 'alert' || m.type === 'alert_update') reload(); });
  const list = (alerts || []).filter(a => status === 'all' || (status === 'open' ? ['NEW', 'ACKNOWLEDGED'].includes(a.status) : a.status === status));
  const cur = list.find(a => a.id === sel) || null;
  const act = (id, action) => post(`/api/alerts/${id}/${action}`).then(reload);
  const counts = l => (alerts || []).filter(a => a.level === l && ['NEW', 'ACKNOWLEDGED'].includes(a.status)).length;
  const ch = health?.notification_channels || {};
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Alert management</h1>
          <p className="text-sm text-slate-500">Advisory alerts for operator review. Acknowledge, dismiss false alarms, or resolve after follow-up.</p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span>Channels: dashboard ✓ · e-mail {ch.email ? '✓' : '✗'} · Telegram {ch.telegram ? '✓' : '✗'}</span>
          <Button onClick={() => post('/api/notifications/test').then(setTest)}>Send test notification</Button>
        </div>
      </div>
      {test && <div className="rounded-lg bg-ink-850 p-2 font-mono text-xs text-slate-400">{JSON.stringify(test)}</div>}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(l => (
          <button key={l} onClick={() => setLevel(level === l ? '' : l)} className={`rounded-xl border p-3 text-left transition ${level === l ? 'border-cyan-400/60' : 'border-ink-700'} bg-ink-900`}>
            <LevelBadge level={l} /><div className={`mt-2 font-mono text-2xl ${LEVEL[l].text}`}>{counts(l)}</div><div className="text-[11px] text-slate-500">open {l.toLowerCase()} alerts</div>
          </button>
        ))}
      </div>
      <div className="flex gap-1 rounded-lg bg-ink-900 p-1 text-xs ring-1 ring-ink-700" style={{ width: 'fit-content' }}>
        {[['open', 'Open'], ['NEW', 'New'], ['ACKNOWLEDGED', 'Acknowledged'], ['RESOLVED', 'Resolved'], ['DISMISSED', 'Dismissed'], ['all', 'All']].map(([k, l]) =>
          <button key={k} onClick={() => setStatus(k)} className={`rounded-md px-3 py-1 ${status === k ? 'bg-ink-700 text-white' : 'text-slate-400'}`}>{l}</button>)}
      </div>
      <div className="grid gap-5 xl:grid-cols-5">
        <Card title={`Alerts (${list.length})`} className="xl:col-span-3" pad={false}>
          {list.length === 0 ? <div className="p-4"><Empty>No alerts in this view.</Empty></div> : (
            <div className="max-h-[640px] overflow-y-auto">
              {list.map(a => (
                <div key={a.id} onClick={() => setSel(a.id)} className={`cursor-pointer border-b border-ink-700/50 px-4 py-3 hover:bg-ink-850 ${sel === a.id ? 'bg-ink-850' : ''}`}>
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2"><LevelBadge level={a.level} pulse={a.status === 'NEW'} /><span className="text-sm font-medium text-slate-100">{a.event}</span></div>
                    <span className="font-mono text-[11px] text-slate-500">{fmtTime(a.created_at)}</span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-xs text-slate-400">
                    <span className="truncate">{a.camera_id}{a.location ? ` · ${a.location}` : ''}{a.video_time != null ? ` · video ${fmtTs(a.video_time)}` : ''}</span>
                    <span className={a.status === 'NEW' ? 'text-cyan-300' : 'text-slate-500'}>{a.status}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
        <Card title="Alert detail" className="xl:col-span-2">
          {!cur ? <Empty>Select an alert.</Empty> : (
            <div className="space-y-3 text-sm">
              <div className="rounded-lg border border-ink-700 bg-ink-850 p-3 font-mono text-xs leading-relaxed text-slate-300">
                <div className={`font-semibold ${LEVEL[cur.level].text}`}>{cur.level === 'CRITICAL' ? '🚨' : '⚠️'} {cur.level} PRIORITY ALERT</div>
                <div className="mt-2">Camera: {cur.camera_id}</div>
                {cur.location && <div>Location: {cur.location}</div>}
                <div>Time: {new Date(cur.created_at * 1000).toLocaleString()}{cur.video_time != null ? ` (video ${fmtTs(cur.video_time)})` : ''}</div>
                <div className="mt-2">Detection: <span className="text-slate-100">{cur.event}</span></div>
                {cur.observed.length > 0 && <div className="mt-2">Observed indicators:{cur.observed.map(o => <div key={o}>- {o}</div>)}</div>}
                <div className="mt-2">Risk Score: {Math.round(cur.risk_score)}/100 · confidence {pct(cur.confidence)}</div>
                {cur.tracking_ids.length > 0 && <div>Tracking IDs: {cur.tracking_ids.join(', ')}</div>}
                <div className="mt-2">Recommended Action:<div className="text-slate-100">{cur.recommended}</div></div>
              </div>
              {cur.clip && <video controls className="w-full rounded-lg bg-black" src={`/api/alerts/${cur.id}/clip`} />}
              {cur.job_id && <Button onClick={() => { location.hash = `upload/${cur.job_id}`; go('upload'); }}>Open recorded video at {fmtTs(cur.video_time)}</Button>}
              <div className="flex flex-wrap gap-2 pt-1">
                <Button kind="primary" disabled={cur.status !== 'NEW'} onClick={() => act(cur.id, 'acknowledge')}>Acknowledge</Button>
                <Button disabled={cur.status === 'RESOLVED'} onClick={() => act(cur.id, 'resolve')}>Resolve</Button>
                <Button kind="danger" disabled={['DISMISSED', 'RESOLVED'].includes(cur.status)} onClick={() => act(cur.id, 'dismiss')}>Dismiss (false alarm)</Button>
              </div>
              <p className="text-[11px] text-slate-500">Alerts describe observed movement patterns only, never intent. Verify footage before intervening.</p>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
