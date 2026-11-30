import React, { useEffect, useRef, useState } from 'react';
import { api, post, usePoll, useSocket, fmtTs, pct } from '../api.js';
import { Card, LevelBadge, Button, Empty, LEVEL } from '../components/ui.jsx';
import { LineChart, EventTimeline } from '../components/charts.jsx';

const COLORS = { CRITICAL: LEVEL.CRITICAL.hex, HIGH: LEVEL.HIGH.hex, MEDIUM: LEVEL.MEDIUM.hex, LOW: LEVEL.LOW.hex };

const SENS = [
  { id: 'standard', label: 'Standard', hint: 'Catches the most; more false alarms in busy scenes' },
  { id: 'balanced', label: 'Balanced', hint: 'Fight must last ~2 s between people close together' },
  { id: 'strict', label: 'Strict', hint: 'Only strong, sustained fights; fewest clips' },
];

function SensitivityPicker({ value, onChange, disabled }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {SENS.map(o => (
        <button key={o.id} type="button" disabled={disabled} title={o.hint} onClick={e => { e.stopPropagation(); onChange(o.id); }}
          className={`rounded-lg px-3 py-1.5 text-left text-xs ring-1 transition disabled:opacity-50 ${value === o.id ? 'bg-cyan-400/15 text-cyan-100 ring-cyan-400/60' : 'bg-ink-850 text-slate-300 ring-ink-600 hover:bg-ink-800'}`}>
          <div className="font-semibold">{o.label}</div>
          <div className="max-w-[210px] text-[10px] leading-tight text-slate-400">{o.hint}</div>
        </button>
      ))}
    </div>
  );
}

function Dropzone({ onUploaded }) {
  const [drag, setDrag] = useState(false);
  const [sens, setSens] = useState(() => localStorage.getItem('sensitivity') || 'standard');
  const [prog, setProg] = useState(null);
  const [err, setErr] = useState(null);
  const input = useRef();
  const send = file => {
    setErr(null);
    const ext = file.name.split('.').pop().toLowerCase();
    if (!['mp4', 'avi', 'mov', 'mkv'].includes(ext)) { setErr('Supported formats: MP4, AVI, MOV, MKV'); return; }
    const fd = new FormData(); fd.append('file', file); fd.append('camera_id', 'UPLOAD'); fd.append('auto_analyze', 'true'); fd.append('sensitivity', sens);
    const x = new XMLHttpRequest();
    x.upload.onprogress = e => setProg(e.loaded / e.total);
    x.onload = () => { setProg(null); if (x.status === 200) onUploaded(JSON.parse(x.responseText).job_id); else { try { setErr(JSON.parse(x.responseText).detail); } catch { setErr('Upload failed'); } } };
    x.onerror = () => { setProg(null); setErr('Upload failed'); };
    x.open('POST', '/api/videos/upload'); x.send(fd);
  };
  return (
    <div onDragOver={e => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
      onDrop={e => { e.preventDefault(); setDrag(false); e.dataTransfer.files[0] && send(e.dataTransfer.files[0]); }}
      onClick={() => input.current.click()}
      className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition ${drag ? 'border-cyan-400 bg-cyan-400/5' : 'border-ink-600 hover:border-ink-500'}`}>
      <input ref={input} type="file" accept=".mp4,.avi,.mov,.mkv" className="hidden" onChange={e => e.target.files[0] && send(e.target.files[0])} />
      <div className="text-sm text-slate-200">Drop CCTV footage here or click to browse</div>
      <div className="mt-1 text-xs text-slate-500">MP4 · AVI · MOV · MKV — analysis starts automatically</div>
      {prog != null && <div className="mx-auto mt-4 h-1.5 w-72 overflow-hidden rounded bg-ink-700"><div className="h-full bg-cyan-400" style={{ width: `${prog * 100}%` }} /></div>}
      {err && <div className="mt-3 text-sm text-red-300">{err}</div>}
      <div className="mt-4 border-t border-ink-700 pt-3 text-left" onClick={e => e.stopPropagation()}>
        <div className="mb-1.5 text-[11px] uppercase tracking-wider text-slate-500">Detection sensitivity</div>
        <SensitivityPicker value={sens} onChange={v => { setSens(v); localStorage.setItem('sensitivity', v); }} />
      </div>
    </div>
  );
}


function ClipCard({ jobId, c, onShow }) {
  const [ann, setAnn] = useState(!!c.annotated_file);
  const file = ann && c.annotated_file ? c.annotated_file : c.file;
  const name = f => (f || '').split('/').pop();
  const col = COLORS[c.risk_level];
  return (
    <div className="overflow-hidden rounded-xl border bg-ink-850" style={{ borderColor: col + '88' }}>
      {file ? <video key={file} controls preload="metadata" className="aspect-video w-full bg-black"
        poster={c.thumbnail ? `/api/jobs/${jobId}/clips/${name(c.thumbnail)}` : undefined}
        src={`/api/jobs/${jobId}/clips/${name(file)}`} />
        : <div className="grid aspect-video place-items-center text-xs text-slate-500">Clip could not be cut</div>}
      <div className="space-y-2 p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="rounded-md px-1.5 py-0.5 font-mono text-[11px] font-bold" style={{ background: col + '26', color: col }}>#{c.id}</span>
            <span className="text-sm font-semibold text-slate-100">{c.label}</span>
          </div>
          <LevelBadge level={c.risk_level} />
        </div>
        <div className="rounded-lg bg-ink-900 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-500">Timestamp in original video</div>
          <div className="font-mono text-lg font-semibold text-cyan-300">{c.start} → {c.end}</div>
          <div className="font-mono text-[11px] text-slate-400">duration {c.duration} · confidence {pct(c.confidence)}</div>
        </div>
        {c.observed_behaviour?.length > 0 && <div className="line-clamp-2 text-[11px] text-slate-400">{c.observed_behaviour.slice(0, 3).join(' · ')}</div>}
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          {c.annotated_file && <div className="flex rounded-lg bg-ink-900 p-0.5 text-[11px]">
            {[[true, 'annotated'], [false, 'original']].map(([v, l]) => <button key={l} onClick={() => setAnn(v)}
              className={`rounded-md px-2 py-0.5 ${ann === v ? 'bg-ink-700 text-white' : 'text-slate-400'}`}>{l}</button>)}
          </div>}
          <a href={`/api/jobs/${jobId}/clips/${name(c.file)}?download=true`} className={c.file ? '' : 'pointer-events-none opacity-40'}><Button kind="primary" className="!px-2 !py-1 text-xs">⬇ Download clip</Button></a>
          {c.annotated_file && <a href={`/api/jobs/${jobId}/clips/${name(c.annotated_file)}?download=true`}><Button className="!px-2 !py-1 text-xs">⬇ Annotated</Button></a>}
          <Button kind="ghost" className="!px-2 !py-1 text-xs" onClick={() => onShow(c.start_s)}>Show in full video</Button>
        </div>
      </div>
    </div>
  );
}

function ClipsPanel({ jobId, rep, onShow, onReload, onJobChange }) {
  const [filter, setFilter] = useState('all');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const clips = rep.clips;
  const current = rep.summary.sensitivity || 'standard';
  const changeSens = v => {
    if (v === current) return;
    if (!confirm(`Re-decide fights and re-cut the clips with "${v}" sensitivity? The model is not re-run; this only takes as long as cutting the new clips.`)) return;
    setErr(null);
    post(`/api/jobs/${jobId}/sensitivity?preset=${v}`).then(onJobChange).catch(e => setErr(e.message));
  };
  const sensBar = (
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-lg bg-ink-850 p-3">
      <div>
        <div className="text-[11px] uppercase tracking-wider text-slate-500">Detection sensitivity for this video</div>
        <div className="text-xs text-slate-400">Too many clips in a busy scene? Choose a stricter setting.</div>
      </div>
      <SensitivityPicker value={current} onChange={changeSens} />
      {err && <div className="w-full text-sm text-red-300">{err}</div>}
    </div>
  );
  if (!clips) {
    return (
      <Card title="Detected clips">
        <div className="flex items-center justify-between gap-3">
          <span className="text-sm text-slate-400">This video was analysed before clip extraction existed.</span>
          <Button kind="primary" disabled={busy} onClick={() => { setBusy(true); setErr(null); post(`/api/jobs/${jobId}/clips`).then(onReload).catch(e => setErr(e.message)).finally(() => setBusy(false)); }}>
            {busy ? 'Cutting clips…' : 'Generate clips'}</Button>
        </div>
        {err && <div className="mt-2 text-sm text-red-300">{err}</div>}
      </Card>
    );
  }
  const fights = clips.filter(c => c.category === 'fight');
  const shown = filter === 'fight' ? fights : filter === 'anomaly' ? clips.filter(c => c.category !== 'fight') : clips;
  return (
    <Card title={`Detected clips (${clips.length})`} right={<>
      <div className="flex rounded-lg bg-ink-850 p-0.5 text-xs">
        {[['all', `All ${clips.length}`], ['fight', `Fights ${fights.length}`], ['anomaly', `Other ${clips.length - fights.length}`]].map(([k, l]) =>
          <button key={k} onClick={() => setFilter(k)} className={`rounded-md px-2.5 py-1 ${filter === k ? 'bg-ink-700 text-white' : 'text-slate-400'}`}>{l}</button>)}
      </div>
      {clips.length > 0 && <a href={`/api/jobs/${jobId}/clips.zip`}><Button className="!py-1 text-xs">⬇ All clips (ZIP)</Button></a>}
    </>}>
      {sensBar}
      {clips.length === 0 ? <Empty>No fights or anomalous activity found at this sensitivity, so there are no clips.</Empty>
        : shown.length === 0 ? <Empty>No clips in this category.</Empty> : (
          <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
            {shown.map(c => <ClipCard key={c.id} jobId={jobId} c={c} onShow={onShow} />)}
          </div>
        )}
      <p className="mt-3 text-[11px] text-slate-500">Each clip covers one incident with 2 s of context before and after; nearby detections are merged into one clip. Advisory output — review before acting.</p>
    </Card>
  );
}

function JobView({ jobId, onSimulate }) {
  const [job, reloadJob] = usePoll(`/api/jobs/${jobId}`, 0, [jobId]);
  const [rep, setRep] = useState(null);
  const [liveWin, setLiveWin] = useState([]);
  const [t, setT] = useState(0);
  const [view, setView] = useState('annotated');
  const vid = useRef();
  useEffect(() => { setRep(null); setLiveWin([]); }, [jobId]);
  useEffect(() => { if (job?.status === 'done') api(`/api/jobs/${jobId}/report`).then(setRep); }, [job?.status, jobId]);
  useSocket(m => {
    if (m.data?.job_id !== jobId) return;
    if (m.type === 'job_window') setLiveWin(w => [...w, m.data]);
    if (m.type === 'job_progress' || m.type === 'job_done' || m.type === 'job_failed') reloadJob();
  });
  useEffect(() => { if (job && ['queued', 'processing'].includes(job.status)) { const i = setInterval(reloadJob, 2000); return () => clearInterval(i); } }, [job?.status]);
  const seek = s => { setT(s); if (vid.current) { vid.current.currentTime = s; vid.current.play().catch(() => {}); vid.current.scrollIntoView({ behavior: 'smooth', block: 'center' }); } };
  const reloadReport = () => api(`/api/jobs/${jobId}/report`).then(setRep);
  if (!job) return null;
  const running = ['queued', 'processing'].includes(job.status);
  const tl = (rep?.timeline || liveWin).map(w => ({ x: (w.t_start + w.t_end) / 2, risk: w.risk_score, fight: w.fight_prob * 100, anomaly: w.anomaly_pct * 100, persons: w.n_persons }));
  const events = rep?.events || [];
  const dur = rep?.summary?.meta?.duration || (tl.length ? tl[tl.length - 1].x : 1);
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="font-mono text-xs text-slate-500">{job.id}</div>
          <h2 className="text-lg font-semibold text-slate-100">{job.filename}</h2>
        </div>
        <div className="flex flex-wrap gap-2">
          {job.status === 'done' && <>
            <a href={`/api/jobs/${jobId}/video/annotated?download=true`}><Button>⬇ Annotated video</Button></a>
            <a href={`/api/jobs/${jobId}/events.csv`}><Button>⬇ CSV report</Button></a>
            <a href={`/api/jobs/${jobId}/report.pdf`} target="_blank"><Button>⬇ PDF report</Button></a>
            <Button onClick={() => post(`/api/jobs/${jobId}/simulate_live`).then(onSimulate)}>▶ Simulate as live camera</Button>
          </>}
          {job.status === 'failed' && <Button onClick={() => post(`/api/jobs/${jobId}/analyze`).then(reloadJob)}>Retry analysis</Button>}
        </div>
      </div>
      {running && (
        <Card title={job.message && job.message.toLowerCase().includes('sensitiv') || job.message?.startsWith('Cutting') ? 'Updating clips' : 'Analysis in progress'}>
          <div className="mb-2 flex justify-between text-sm"><span className="text-slate-300">{job.message}</span><span className="font-mono text-cyan-300">{pct(job.progress)}</span></div>
          <div className="h-2 overflow-hidden rounded bg-ink-700"><div className="h-full bg-cyan-400 transition-all" style={{ width: `${(job.progress || 0) * 100}%` }} /></div>
          {tl.length > 1 && <div className="mt-4"><LineChart data={tl} height={150} yMax={100} xFmt={fmtTs} series={[{ key: 'risk', label: 'Escalation risk', color: '#f97316', fill: true }, { key: 'fight', label: 'Fight probability %', color: '#ef4444' }]} /></div>}
        </Card>
      )}
      {job.status === 'failed' && <Card title="Error"><div className="text-sm text-red-300">{job.error}</div></Card>}
      {rep && (
        <>
          <ClipsPanel jobId={jobId} rep={rep} onShow={seek} onReload={reloadReport} onJobChange={reloadJob} />
          <div className="grid gap-5 xl:grid-cols-5">
            <Card title="Playback" className="xl:col-span-3" right={
              <div className="flex rounded-lg bg-ink-850 p-0.5 text-xs">
                {['annotated', 'original'].map(v => <button key={v} onClick={() => { const ct = vid.current?.currentTime || 0; setView(v); setTimeout(() => { if (vid.current) vid.current.currentTime = ct; }, 150); }}
                  className={`rounded-md px-2.5 py-1 ${view === v ? 'bg-ink-700 text-white' : 'text-slate-400'}`}>{v}</button>)}
              </div>}>
              <video key={view} ref={vid} controls className="aspect-video w-full rounded-lg bg-black" src={`/api/jobs/${jobId}/video/${view}`}
                onTimeUpdate={e => setT(e.currentTarget.currentTime)} />
              <div className="mt-3"><EventTimeline duration={dur} events={events} current={t} onSeek={seek} colors={COLORS} /></div>
            </Card>
            <Card title="Summary" className="xl:col-span-2">
              <div className="grid grid-cols-2 gap-3 text-sm">
                {[['Duration', fmtTs(rep.summary.meta.duration)], ['Resolution', `${rep.summary.meta.width}×${rep.summary.meta.height}`],
                  ['Max people in frame', rep.summary.max_persons], ['Tracks created', rep.summary.unique_tracks],
                  ['Peak fight probability', pct(rep.summary.max_fight_prob)], ['Peak escalation risk', `${Math.round(rep.summary.max_risk_score)}/100`],
                  ['Events / clips', `${events.length} / ${rep.clips ? rep.clips.length : '–'}`], ['Processing time', `${rep.summary.processing_time_s}s`]].map(([k, v]) =>
                  <div key={k} className="rounded-lg bg-ink-850 px-3 py-2"><div className="text-[11px] text-slate-500">{k}</div><div className="font-mono text-slate-100">{v}</div></div>)}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">{Object.entries(rep.summary.events_by_level).filter(([, n]) => n).map(([l, n]) => <span key={l} className="flex items-center gap-1"><LevelBadge level={l} /><span className="font-mono text-xs">×{n}</span></span>)}</div>
              <p className="mt-3 text-[11px] leading-snug text-slate-500">{rep.summary.disclaimer}</p>
            </Card>
          </div>
          <Card title="Behaviour scores over time (click to seek)">
            <LineChart data={tl} height={200} yMax={100} xFmt={fmtTs} cursorX={t} onClickX={seek}
              bands={events.map(e => ({ x0: e.start_s, x1: e.end_s, color: COLORS[e.risk_level] }))}
              series={[{ key: 'risk', label: 'Escalation risk (0–100)', color: '#f97316', fill: true },
                { key: 'fight', label: 'Fight probability (%)', color: '#ef4444' },
                { key: 'anomaly', label: 'Anomaly percentile (%)', color: '#a78bfa', dash: '4 3' }]} />
          </Card>
          <Card title={`Detected events (${events.length})`} pad={false}>
            {events.length === 0 ? <div className="p-4"><Empty>No anomalous events detected in this footage.</Empty></div> : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm [&_td]:px-2 [&_td]:py-1.5">
                  <thead className="text-left text-[11px] uppercase tracking-wider text-slate-500 [&_th]:px-2 [&_th]:py-2">
                    <tr><th className="px-4 py-2">Preview</th><th>Event</th><th>Start</th><th>End</th><th>Duration</th><th>Confidence</th><th>Risk</th><th>Track IDs</th><th>Clip</th><th>Observed</th></tr>
                  </thead>
                  <tbody>
                    {events.map(e => (
                      <tr key={e.id} onClick={() => seek(e.start_s)} className={`cursor-pointer border-t border-ink-700/50 hover:bg-ink-850 ${t >= e.start_s && t <= e.end_s ? 'bg-ink-850' : ''}`}>
                        <td className="px-4 py-2">{e.thumbnail ? <img src={`/api/jobs/${jobId}/thumb/${e.thumbnail}`} className="h-12 w-20 rounded object-cover" />
                          : (() => { const c = (rep.clips || []).find(x => x.id === e.clip_id); return c && c.thumbnail ? <img src={`/api/jobs/${jobId}/clips/${c.thumbnail.split('/').pop()}`} className="h-12 w-20 rounded object-cover" /> : '—'; })()}</td>
                        <td className="font-medium text-slate-100">{e.event}</td>
                        <td className="font-mono text-xs text-cyan-300">{e.start}</td>
                        <td className="font-mono text-xs">{e.end}</td>
                        <td className="font-mono text-xs">{e.duration_s}s</td>
                        <td className="font-mono text-xs">{pct(e.confidence)}</td>
                        <td><LevelBadge level={e.risk_level} /></td>
                        <td className="font-mono text-xs text-slate-400">{e.tracking_ids.slice(0, 6).join(', ') || '—'}</td>
                        <td className="whitespace-nowrap text-xs" onClick={ev => ev.stopPropagation()}>{(() => {
                          const c = (rep.clips || []).find(x => x.id === e.clip_id);
                          if (!c || !c.file) return <span className="text-slate-500">—</span>;
                          return <a href={`/api/jobs/${jobId}/clips/${c.file.split('/').pop()}?download=true`} title={`Clip #${c.id}: ${c.start} → ${c.end}`}
                            className="inline-flex items-center gap-1 rounded-md bg-cyan-400/15 px-2 py-1 font-mono text-cyan-200 ring-1 ring-cyan-400/40 hover:bg-cyan-400/25">⬇ #{c.id}</a>;
                        })()}</td>
                        <td className="max-w-xs text-xs text-slate-400">{e.observed_behaviour.slice(0, 3).join(' · ')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </>
      )}
    </div>
  );
}

export default function Upload({ go }) {
  const [jobs, reload] = usePoll('/api/jobs', 4000);
  const [sel, setSel] = useState(() => location.hash.split('/')[1] || null);
  useEffect(() => { if (!sel && jobs && jobs.length) setSel(jobs[0].id); }, [jobs]);
  const pick = id => { setSel(id); location.hash = `upload/${id}`; };
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Recorded footage analysis</h1>
        <p className="text-sm text-slate-500">Upload CCTV recordings to detect fights, escalating interactions and anomalous movement with exact timestamps.</p>
      </div>
      <div className="grid gap-5 xl:grid-cols-4">
        <div className="space-y-4">
          <Dropzone onUploaded={id => { reload(); pick(id); }} />
          <Card title="Analysed videos" pad={false}>
            <div className="max-h-[560px] overflow-y-auto">
              {(jobs || []).length === 0 && <div className="p-4"><Empty>No uploads yet.</Empty></div>}
              {(jobs || []).map(j => (
                <button key={j.id} onClick={() => pick(j.id)} className={`block w-full border-b border-ink-700/50 px-4 py-2.5 text-left hover:bg-ink-850 ${sel === j.id ? 'bg-ink-850' : ''}`}>
                  <div className="truncate text-sm text-slate-200">{j.filename}</div>
                  <div className="mt-0.5 flex items-center justify-between text-[11px]">
                    <span className="font-mono text-slate-500">{new Date(j.created_at * 1000).toLocaleString()}</span>
                    <span className={j.status === 'done' ? 'text-low' : j.status === 'failed' ? 'text-crit' : 'text-med'}>{j.status}{j.status === 'processing' ? ` ${pct(j.progress)}` : ''}</span>
                  </div>
                  {j.summary && <div className="mt-1 flex gap-1">{Object.entries(j.summary.events_by_level).filter(([, n]) => n).map(([l, n]) => <span key={l} className="rounded px-1 text-[10px] font-semibold" style={{ background: COLORS[l] + '33', color: COLORS[l] }}>{l[0]}{n}</span>)}</div>}
                </button>
              ))}
            </div>
          </Card>
        </div>
        <div className="xl:col-span-3">{sel ? <JobView jobId={sel} onSimulate={() => go('monitor')} /> : <Empty>Upload a video to begin.</Empty>}</div>
      </div>
    </div>
  );
}
