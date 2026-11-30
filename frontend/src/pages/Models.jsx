import React from 'react';
import { usePoll, pct } from '../api.js';
import { Card, Empty } from '../components/ui.jsx';

const f3 = v => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(3));

export default function Models() {
  const [m] = usePoll('/api/training/metrics', 0);
  const [h] = usePoll('/api/health', 0);
  if (!m) return <div className="text-slate-500">Loading…</div>;
  const fight = m.fight, an = m.anomaly, risk = m.risk;
  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Model performance</h1>
        <p className="text-sm text-slate-500">All figures are measured on held-out test data that was never used for training or model selection (see docs/ for the protocol).</p>
      </div>
      {fight ? (
        <Card title={`Fight detection — selected: ${fight.selected}`}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-[11px] uppercase tracking-wider text-slate-500"><tr>
                <th className="py-1.5">Model</th><th>Val score</th><th>ROC-AUC</th><th>PR-AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>FPR</th><th>FNR</th></tr></thead>
              <tbody>
                {fight.comparison.map(r => (
                  <tr key={r.model} className={`border-t border-ink-700/50 ${r.model === fight.selected ? 'text-cyan-200' : 'text-slate-300'}`}>
                    <td className="py-1.5 font-medium">{r.model}{r.model === fight.selected ? ' ★' : ''}</td>
                    <td className="font-mono">{f3(r.val_score)}</td><td className="font-mono">{f3(r.test_clip.roc_auc)}</td><td className="font-mono">{f3(r.test_clip.pr_auc)}</td>
                    <td className="font-mono">{f3(r.test_clip.accuracy)}</td><td className="font-mono">{f3(r.test_clip.precision)}</td><td className="font-mono">{f3(r.test_clip.recall)}</td>
                    <td className="font-mono">{f3(r.test_clip.f1)}</td><td className="font-mono">{f3(r.test_clip.fpr)}</td><td className="font-mono">{f3(r.test_clip.fnr)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-slate-500">Clip-level test metrics at the F1-optimal validation threshold ({f3(fight.threshold)}). High-recall threshold: {f3(fight.threshold_high_recall)}. Test clips: {fight.data.clips[2]}.</p>
          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            <img className="rounded-lg bg-white" src="/api/training/plot/fight/roc_pr_test.png" />
            <div className="grid grid-cols-2 gap-3">
              <img className="rounded-lg bg-white" src="/api/training/plot/fight/confusion_matrix_test.png" />
              <img className="rounded-lg bg-white" src="/api/training/plot/fight/confusion_matrix_test_high_recall.png" />
            </div>
            <img className="rounded-lg bg-white lg:col-span-2" src="/api/training/plot/fight/gru_training_curves.png" />
          </div>
          {fight.grouped_cv_trainval && Object.keys(fight.grouped_cv_trainval).length > 0 && (
            <div className="mt-4 text-xs text-slate-400">5-fold grouped CV (train+val) clip ROC-AUC: {Object.entries(fight.grouped_cv_trainval).map(([k, v]) => `${k} ${v.clip_roc_auc_mean.toFixed(3)}±${v.clip_roc_auc_std.toFixed(3)}`).join(' · ')}</div>
          )}
        </Card>
      ) : <Empty>Fight model metrics not found.</Empty>}
      {an && (
        <Card title={`Anomaly detection — deployed generic model: ${an.selected_generic}`}>
          <div className="grid gap-4 lg:grid-cols-2">
            <div>
              <div className="mb-1 text-xs uppercase tracking-wider text-slate-500">UCSD Ped2 (scene-specific benchmark, frame-level)</div>
              <table className="w-full text-sm"><tbody>
                {Object.entries(an.A_ucsd_scene_specific).map(([k, v]) => <tr key={k} className="border-t border-ink-700/50"><td className="py-1">{k}</td><td className="font-mono">ROC-AUC {f3(v.roc_auc)}</td><td className="font-mono">PR-AUC {f3(v.pr_auc)}</td></tr>)}
              </tbody></table>
              <div className="mb-1 mt-4 text-xs uppercase tracking-wider text-slate-500">Generic model (deployed)</div>
              <table className="w-full text-sm"><tbody>
                {Object.entries(an.B_generic).map(([k, v]) => <tr key={k} className="border-t border-ink-700/50"><td className="py-1">{k}</td>
                  <td className="font-mono text-xs">fight-vs-normal AUC {f3(v.fight_vs_normal_test_clips.roc_auc)}</td>
                  <td className="font-mono text-xs">Ped2 cross-scene {f3(v.ucsd_ped2_cross_scene_frames.roc_auc)}</td>
                  <td className="font-mono text-xs">FAR@p99 {pct(v['false_alarm_rate_normal_test_windows@p99'])}</td></tr>)}
              </tbody></table>
            </div>
            <img className="rounded-lg bg-white" src="/api/training/plot/anomaly/ucsd_ped2_roc_pr.png" />
          </div>
        </Card>
      )}
      {risk && (
        <Card title="Escalation risk score (calibrated indicator fusion)">
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="space-y-2 text-sm text-slate-300">
              <p className="text-xs text-slate-400">Not a validated probability of a future fight: no reachable dataset contains annotated pre-fight periods. Thresholds come from normal footage; cut-offs tuned on validation.</p>
              {[['Non-fight test windows', risk.test_normal_windows], ['Hard negatives (hugs, high-fives…)', risk['test_airtlab_hard_negatives(hug/highfive/...)']], ['Fight test windows', risk.test_fight_windows], ['Dense crowds, held-out (UCSD test)', risk['ucsd_test_crowd_windows(no fights)']]].map(([k, d]) => (
                <div key={k}><div className="text-xs text-slate-500">{k}</div>
                  <div className="flex h-4 overflow-hidden rounded">{['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'].map(l => <div key={l} title={`${l} ${pct(d[l])}`} style={{ width: `${d[l] * 100}%`, background: { LOW: '#22c55e', MEDIUM: '#eab308', HIGH: '#f97316', CRITICAL: '#ef4444' }[l] }} />)}</div>
                  <div className="font-mono text-[11px] text-slate-500">{['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'].map(l => `${l} ${pct(d[l])}`).join(' · ')}</div></div>
              ))}
            </div>
            <img className="rounded-lg bg-white" src="/api/training/plot/risk/risk_score_distribution.png" />
          </div>
        </Card>
      )}
      {h && <Card title="Runtime"><pre className="overflow-x-auto text-xs text-slate-400">{JSON.stringify({ device: h.device, models: h.models }, null, 2)}</pre></Card>}
    </div>
  );
}
