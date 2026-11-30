"""Consolidated evaluation.

    python training/evaluate_models.py                 # all parts
    python training/evaluate_models.py --skip-robustness

Parts
-----
1. System-level test on long videos built ONLY from held-out test clips (samples/*.mp4, ground truth from
   samples/sources.json): event-level fight hit rate, false CRITICAL alarms on non-fight segments, timestamp error.
2. Robustness: fight detector on perturbed held-out test clips (low resolution, low light, camera shake,
   partial occlusion) vs. clean.
3. Writes outputs/training_results/EVALUATION_REPORT.md that gathers every metric file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from common import RESULTS, ROOT, binary_metrics, dump, load_manifest
from backend import config
from backend.features.extractor import FeatureExtractor, iter_video_frames, video_meta
from backend.features.window import make_windows
from backend.prediction.fight import FightModel

OUT = RESULTS


# ------------------------------------------------------------------ 1. system test
def system_test():
    from backend.video_processing.analyzer import analyze_video
    src = json.loads((ROOT / "samples" / "sources.json").read_text())
    out = {}
    for video, segs in src.items():  # ground-truth segments (no raw dataset needed)
        if not video.endswith(".mp4") or not (ROOT / "samples" / video).exists():
            continue
        rep = analyze_video(ROOT / "samples" / video, f"eval_{Path(video).stem}", "EVAL")
        ev = rep["events"]
        # back-to-back fight clips form ONE continuous fight in the assembled video
        fights = []
        for s_ in segs:
            if s_["label"] == "fight" and fights and abs(fights[-1]["end"] - s_["start"]) < 0.05:
                fights[-1] = dict(fights[-1], end=s_["end"])
            elif s_["label"] == "fight":
                fights.append(dict(s_))
        res = {"ground_truth": segs, "events": [{k: e[k] for k in ("event", "start_s", "end_s", "risk_level", "confidence")}
                                                 for e in ev]}
        hits, start_err, warned, flag_lat = [], [], [], []
        for s in fights:
            flagged = [e for e in ev if e["start_s"] < s["end"] and e["end_s"] > s["start"]]  # any level >= MEDIUM
            if flagged:
                flag_lat.append(max(0.0, min(e["start_s"] for e in flagged) - s["start"]))
            ov = [e for e in ev if e["start_s"] < s["end"] and e["end_s"] > s["start"]]
            crit = [e for e in ov if e["risk_level"] == "CRITICAL"]
            elevated = [e for e in ov if e["risk_level"] in ("HIGH", "CRITICAL")]
            hits.append(bool(crit))
            warned.append(bool(elevated))
            if crit:
                start_err.append(abs(min(e["start_s"] for e in crit) - s["start"]))
        nf = [s for s in segs if s["label"] == "non_fight"]
        false_crit = sum(1 for e in ev if e["risk_level"] == "CRITICAL" and not any(
            e["start_s"] < s["end"] and e["end_s"] > s["start"] for s in fights))
        false_high = sum(1 for e in ev if e["risk_level"] == "HIGH" and not any(
            e["start_s"] < s["end"] + 2 and e["end_s"] > s["start"] - 2 for s in fights))
        res["summary"] = {
            "fight_segments": len(fights), "fight_segments_detected_CRITICAL": int(sum(hits)),
            "fight_segments_with_HIGH_or_CRITICAL": int(sum(warned)),
            "non_fight_segments": len(nf), "false_CRITICAL_events": false_crit, "false_HIGH_events_away_from_fights": false_high,
            "mean_abs_start_error_s(CRITICAL)": float(np.mean(start_err)) if start_err else None,
            "fights_with_any_event(>=MEDIUM)": len(flag_lat),
            "mean_latency_first_event_s": float(np.mean(flag_lat)) if flag_lat else None,
            "processing_time_s": rep["summary"]["processing_time_s"], "video_duration_s": rep["summary"]["meta"]["duration"],
        }
        out[video] = res
        print(video, json.dumps(res["summary"]))
    dump(out, OUT / "system_test.json")
    return out


# ------------------------------------------------------------------ 2. robustness
def perturb(kind, frame, rng_state):
    h, w = frame.shape[:2]
    if kind == "low_resolution":
        small = cv2.resize(frame, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "low_light":
        f = (frame.astype(np.float32) * 0.35)
        f += np.random.default_rng(rng_state["i"]).normal(0, 6, f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)
    if kind == "camera_shake":
        rng = np.random.default_rng(rng_state["i"])
        dx, dy = rng.normal(0, 0.02 * w), rng.normal(0, 0.02 * h)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if kind == "occlusion":
        f = frame.copy()
        x0, y0 = int(w * 0.35), int(h * 0.25)
        f[y0:y0 + int(h * 0.35), x0:x0 + int(w * 0.18)] = 40  # pillar-like occluder
        return f
    return frame


def robustness():
    fm = FightModel(config.FIGHT_MODEL)
    fe = FeatureExtractor()
    rows = [r for r in load_manifest("fight_detection") if r["split"] == "test" and
            (r["dataset"] == "scfd" or "cam1" in r["clip_id"])]
    out = {}
    for kind in ("clean", "low_resolution", "low_light", "camera_shake", "occlusion"):
        y, p = [], []
        t0 = time.time()
        for r in rows:
            fe.reset()
            H, G, F = [], [], []
            st = {"i": 0}
            for t, frame, _ in iter_video_frames(str(ROOT / r["path"])):
                st["i"] += 1
                fr = fe.step(perturb(kind, frame, st), t)
                H.append(fr.hand); G.append(fr.emb_global); F.append(fr.emb_focus)
            H, G, F = np.array(H), np.array(G), np.array(F)
            ps = [fm.predict_proba(H[s:e], G[s:e], F[s:e]) for s, e in make_windows(len(H), config.WINDOW_FRAMES,
                                                                                    config.WINDOW_STRIDE, 8)]
            if ps:
                y.append(1 if r["label"] == "fight" else 0); p.append(float(np.mean(ps)))
        m = binary_metrics(y, p, fm.threshold)
        out[kind] = {k: m.get(k) for k in ("n", "roc_auc", "pr_auc", "accuracy", "recall", "fpr")}
        print(kind, json.dumps(out[kind]), f"{time.time() - t0:.0f}s", flush=True)
    dump(out, OUT / "robustness.json")
    return out


# ------------------------------------------------------------------ 3. report
def f3(x):
    return "—" if x is None else f"{x:.3f}"


def report():
    L = ["# Evaluation report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} — every number below was computed on "
         "held-out data (group-level splits; test data never used for training, tuning or threshold selection).", ""]
    ds = json.loads((ROOT / "datasets" / "processed" / "dataset_report.json").read_text())
    L += ["## Data", "", "```", json.dumps(ds["fight_detection"]["by_dataset_split_label"], indent=1), "```", ""]
    fp = OUT / "fight" / "metrics.json"
    if fp.exists():
        m = json.loads(fp.read_text())
        L += ["## Fight detection (clip level, test split)", "", (OUT / "fight" / "model_comparison.md").read_text(), "",
              f"Selected **{m['selected']}**; F1-optimal threshold {m['threshold']:.3f}, high-recall threshold "
              f"{m['threshold_high_recall']:.3f}.", ""]
        sel = [c for c in m["comparison"] if c["model"] == m["selected"]][0]
        hr = sel["test_clip_high_recall"]
        L += [f"High-recall operating point on test: recall {f3(hr['recall'])}, precision {f3(hr['precision'])}, "
              f"FPR {f3(hr['fpr'])}.", "", "Per dataset (selected model, test):", ""]
        for d, v in m["per_dataset_test"].items():
            L.append(f"- {d}: n={v['n']}, ROC-AUC {f3(v.get('roc_auc'))}, accuracy {f3(v['accuracy'])}, recall "
                     f"{f3(v['recall'])}, FPR {f3(v['fpr'])}, confusion {v['confusion_matrix']}")
        if m.get("grouped_cv_trainval"):
            L += ["", "Grouped 5-fold CV on train+val (clip ROC-AUC): " + ", ".join(
                f"{k} {v['clip_roc_auc_mean']:.3f}±{v['clip_roc_auc_std']:.3f}" for k, v in m["grouped_cv_trainval"].items())]
        L += ["", "![](fight/roc_pr_test.png)", "![](fight/confusion_matrix_test.png)", "![](fight/gru_training_curves.png)", ""]
    ap = OUT / "anomaly" / "metrics.json"
    if ap.exists():
        m = json.loads(ap.read_text())
        L += ["## Anomaly detection", "", "UCSD Ped2, scene-specific models (frame-level, official test set):", "",
              "| Model | ROC-AUC | PR-AUC |", "|---|---|---|"]
        L += [f"| {k} | {f3(v['roc_auc'])} | {f3(v['pr_auc'])} |" for k, v in m["A_ucsd_scene_specific"].items()]
        L += ["", f"Generic deployable model (selected on validation: **{m['selected_generic']}**):", "",
              "| Model | fight-vs-normal test clips ROC-AUC | Ped2 cross-scene ROC-AUC | false alarms @p99 (normal test windows) |",
              "|---|---|---|---|"]
        L += [f"| {k} | {f3(v['fight_vs_normal_test_clips']['roc_auc'])} | {f3(v['ucsd_ped2_cross_scene_frames']['roc_auc'])} | "
              f"{v['false_alarm_rate_normal_test_windows@p99']:.3f} |" for k, v in m["B_generic"].items()]
        L += ["", "![](anomaly/ucsd_ped2_roc_pr.png)", ""]
    rp = OUT / "risk" / "metrics.json"
    if rp.exists():
        m = json.loads(rp.read_text())
        L += ["## Escalation risk score", "", "Calibrated indicator fusion — **not a validated probability of a future "
              "fight** (no pre-fight annotations available). Share of test windows per level:", "",
              "| Population | LOW | MEDIUM | HIGH | CRITICAL |", "|---|---|---|---|---|"]
        for k in ("test_normal_windows", "test_airtlab_hard_negatives(hug/highfive/...)", "test_fight_windows", "ucsd_test_crowd_windows(no fights)"):
            d = m[k]
            L.append(f"| {k} | " + " | ".join(f"{d[x]:.2f}" for x in ("LOW", "MEDIUM", "HIGH", "CRITICAL")) + " |")
        L += ["", f"Risk-score ROC-AUC fight vs normal windows: {f3(m.get('risk_score_auc_fight_vs_normal_windows'))}", "",
              "![](risk/risk_score_distribution.png)", ""]
    sp = OUT / "risk" / "smoke_test_ucsd_pre_event.json"
    if sp.exists():
        m = json.loads(sp.read_text())
        L += ["### Pre-event pipeline smoke test (UCSD Ped2 anomaly onsets — NOT fights)", "", "```", json.dumps(
            {k: m[k] for k in ("mode", "train_windows", "test_windows", "test_positive_windows", "events_in_test",
                               "events_warned_before_onset", "lead_time_s")}, indent=1), json.dumps(m["metrics"]), "```", ""]
    st = OUT / "system_test.json"
    if st.exists():
        m = json.loads(st.read_text())
        L += ["## System test on long videos assembled from held-out test clips", ""]
        for v, r in m.items():
            L += [f"**{v}**: " + ", ".join(f"{k}={val if not isinstance(val, float) else round(val, 2)}" for k, val in r["summary"].items()), ""]
    rb = OUT / "robustness.json"
    if rb.exists():
        m = json.loads(rb.read_text())
        L += ["## Robustness (fight detector, perturbed test clips: SCFD + AIRTLab cam1)", "",
              "| Condition | n | ROC-AUC | accuracy | recall | FPR |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {f3(v['roc_auc'])} | {f3(v['accuracy'])} | {f3(v['recall'])} | {f3(v['fpr'])} |" for k, v in m.items()]
    (OUT / "EVALUATION_REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "EVALUATION_REPORT.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-system", action="store_true")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.report_only:
        if not a.skip_system:
            system_test()
        if not a.skip_robustness:
            robustness()
    report()


if __name__ == "__main__":
    main()
