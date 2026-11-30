import React from 'react';
import { usePoll, useSocket, fmtTime } from '../api.js';
import { Card, Stat, LevelBadge, Empty, RiskGauge, LEVEL } from '../components/ui.jsx';
import { BarChart } from '../components/charts.jsx';

export default function Overview({ go }) {
  const [o, reload] = usePoll('/api/overview', 4000);
  useSocket(m => { if (m.type === 'alert' || m.type === 'alert_update' || m.type === 'job_done') reload(); });
  if (!o) return <div className="text-slate-500">Loading…</div>;
  const live = o.cameras.filter(c => c.state === 'live');
  return (
    <div className="space-y-5">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Operations overview</h1>
          <p className="text-sm text-slate-500">Live status across connected cameras and analysed footage.</p>
        </div>
        <div className="font-mono text-xs text-slate-500">{new Date().toLocaleString()}</div>
      </div>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Stat label="Connected cameras" value={o.cameras_total} sub={`${o.jobs.done} recorded videos analysed`} />
        <Stat label="Cameras active" value={o.cameras_active} tone="text-cyan-300" />
        <Stat label="People in view" value={o.people_detected} sub="tracked now (live feeds)" />
        <Stat label="Open anomalies" value={o.active_anomalies} tone={o.active_anomalies ? 'text-med' : 'text-slate-100'} />
        <Stat label="Fights detected" value={o.fights_detected} tone={o.fights_detected ? 'text-crit' : 'text-slate-100'} sub="all time" />
        <Stat label="High-risk open" value={o.high_risk_situations} tone={o.high_risk_situations ? 'text-high' : 'text-slate-100'} />
      </div>
      <div className="grid gap-5 xl:grid-cols-3">
        <Card title="Live cameras" className="xl:col-span-2" right={<button onClick={() => go('monitor')} className="text-xs text-cyan-300 hover:underline">Open monitoring →</button>}>
          {live.length === 0 ? <Empty>No live camera running. Add an RTSP/webcam source or simulate one from an uploaded video in <b>CCTV Monitoring</b>.</Empty> : (
            <div className="grid gap-3 sm:grid-cols-2">
              {live.slice(0, 4).map(c => (
                <div key={c.camera_id} className="overflow-hidden rounded-lg border border-ink-700 bg-black">
                  <img src={`/api/cameras/${c.camera_id}/stream.mjpg`} className="aspect-video w-full object-contain" />
                  <div className="flex items-center justify-between bg-ink-850 px-3 py-1.5 text-xs">
                    <span className="font-mono text-slate-300">{c.camera_id} · {c.location || c.name}</span>
                    <LevelBadge level={c.risk_level || 'LOW'} pulse />
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
        <Card title="Open alerts by priority">
          <BarChart data={['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(l => ({ label: l, value: o.alerts_by_level[l] || 0, color: LEVEL[l].hex }))} />
          <div className="mt-3 grid grid-cols-2 gap-3">
            {live.slice(0, 2).map(c => (
              <div key={c.camera_id} className="flex flex-col items-center rounded-lg bg-ink-850 py-2">
                <RiskGauge score={c.risk_score || 0} level={c.risk_level || 'LOW'} size={110} />
                <div className="font-mono text-[11px] text-slate-500">{c.camera_id} escalation risk</div>
              </div>
            ))}
          </div>
        </Card>
      </div>
      <Card title="Recent alerts" right={<button onClick={() => go('alerts')} className="text-xs text-cyan-300 hover:underline">All alerts →</button>} pad={false}>
        {o.recent_alerts.length === 0 ? <div className="p-4"><Empty>No alerts yet.</Empty></div> : (
          <table className="w-full text-sm [&_td]:px-2 [&_td]:py-1.5">
            <thead className="text-left text-[11px] uppercase tracking-wider text-slate-500 [&_th]:px-2 [&_th]:py-2">
              <tr><th className="px-4 py-2">Time</th><th>Camera</th><th>Detection</th><th>Indicators</th><th>Risk</th><th>Status</th></tr>
            </thead>
            <tbody>
              {o.recent_alerts.map(a => (
                <tr key={a.id} className="border-t border-ink-700/50 hover:bg-ink-850">
                  <td className="px-4 py-2 font-mono text-xs text-slate-400">{fmtTime(a.created_at)}</td>
                  <td className="font-mono text-xs">{a.camera_id}</td>
                  <td className="text-slate-200">{a.event}</td>
                  <td className="max-w-md truncate text-xs text-slate-400">{a.observed.join(' · ')}</td>
                  <td><LevelBadge level={a.level} /></td>
                  <td className="text-xs text-slate-400">{a.status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}
