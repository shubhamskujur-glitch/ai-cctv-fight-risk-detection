# Evaluation report

Generated 2026-11-26 23:26 — every number below was computed on held-out data (group-level splits; test data never used for training, tuning or threshold selection).

## Data

```
{
 "airtlab/test/fight": 32,
 "airtlab/test/non_fight": 14,
 "airtlab/train/fight": 164,
 "airtlab/train/non_fight": 78,
 "airtlab/val/fight": 34,
 "airtlab/val/non_fight": 28,
 "scfd/test/fight": 20,
 "scfd/test/non_fight": 29,
 "scfd/train/fight": 106,
 "scfd/train/non_fight": 110,
 "scfd/val/fight": 24,
 "scfd/val/non_fight": 11
}
```

## Fight detection (clip level, test split)

| Model | Val score | Test ROC-AUC | Test PR-AUC | Acc | Precision | Recall | F1 | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|
| lr_hand | 0.841 | 0.845 | 0.799 | 0.757 | 0.732 | 0.788 | 0.759 | 0.273 | 0.212 |
| hgb_hand | 0.869 | 0.847 | 0.835 | 0.766 | 0.721 | 0.846 | 0.779 | 0.309 | 0.154 |
| lr_cnn | 0.889 | 0.894 | 0.850 | 0.776 | 0.706 | 0.923 | 0.800 | 0.364 | 0.077 |
| mlp_fusion **(selected)** | 0.930 | 0.905 | 0.862 | 0.832 | 0.905 | 0.731 | 0.809 | 0.073 | 0.269 |
| gru_seq | 0.920 | 0.893 | 0.902 | 0.748 | 0.667 | 0.962 | 0.787 | 0.455 | 0.038 |
| ensemble | 0.930 | 0.909 | 0.867 | 0.804 | 0.792 | 0.808 | 0.800 | 0.200 | 0.192 |


Selected **mlp_fusion**; F1-optimal threshold 0.612, high-recall threshold 0.499.

High-recall operating point on test: recall 0.769, precision 0.889, FPR 0.091.

Per dataset (selected model, test):

- airtlab: n=46, ROC-AUC 0.964, accuracy 0.891, recall 0.875, FPR 0.071, confusion [[13, 1], [4, 28]]
- scfd: n=49, ROC-AUC 0.779, accuracy 0.735, recall 0.500, FPR 0.103, confusion [[26, 3], [10, 10]]
- ucsd_ped2: n=12, ROC-AUC —, accuracy 1.000, recall 0.000, FPR 0.000, confusion [[12, 0], [0, 0]]

Grouped 5-fold CV on train+val (clip ROC-AUC): lr_hand 0.821±0.046, hgb_hand 0.843±0.020, lr_cnn 0.870±0.005, mlp_fusion 0.861±0.028

![](fight/roc_pr_test.png)
![](fight/confusion_matrix_test.png)
![](fight/gru_training_curves.png)

## Anomaly detection

UCSD Ped2, scene-specific models (frame-level, official test set):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| mahalanobis | 0.784 | 0.938 |
| knn | 0.718 | 0.914 |
| pca | 0.725 | 0.917 |
| mahalanobis+grid | 0.824 | 0.952 |
| knn+grid | 0.812 | 0.949 |
| pca+grid | 0.816 | 0.950 |

Generic deployable model (selected on validation: **knn**):

| Model | fight-vs-normal test clips ROC-AUC | Ped2 cross-scene ROC-AUC | false alarms @p99 (normal test windows) |
|---|---|---|---|
| mahalanobis | 0.682 | 0.576 | 0.034 |
| knn | 0.671 | 0.546 | 0.041 |
| pca | 0.621 | 0.543 | 0.014 |

![](anomaly/ucsd_ped2_roc_pr.png)

## Escalation risk score

Calibrated indicator fusion — **not a validated probability of a future fight** (no pre-fight annotations available). Share of test windows per level:

| Population | LOW | MEDIUM | HIGH | CRITICAL |
|---|---|---|---|---|
| test_normal_windows | 0.88 | 0.06 | 0.01 | 0.05 |
| test_airtlab_hard_negatives(hug/highfive/...) | 0.93 | 0.03 | 0.00 | 0.03 |
| test_fight_windows | 0.12 | 0.03 | 0.00 | 0.85 |
| ucsd_test_crowd_windows(no fights) | 0.95 | 0.05 | 0.00 | 0.00 |

Risk-score ROC-AUC fight vs normal windows: 0.948

![](risk/risk_score_distribution.png)

### Pre-event pipeline smoke test (UCSD Ped2 anomaly onsets — NOT fights)

```
{
 "mode": "SMOKE TEST on UCSD Ped2 anomaly onsets (pipeline verification only \u2013 not fights)",
 "train_windows": 362,
 "test_windows": 143,
 "test_positive_windows": 2,
 "events_in_test": 1,
 "events_warned_before_onset": 0,
 "lead_time_s": {
  "mean": null,
  "max": null
 }
}
{"n": 143, "positives": 2, "threshold": 0.5, "accuracy": 0.7482517482517482, "precision": 0.0, "recall": 0.0, "f1": 0.0, "fpr": 0.24113475177304963, "fnr": 1.0, "confusion_matrix": [[107, 34], [2, 0]], "roc_auc": 0.3404255319148936, "pr_auc": 0.015522691352449762}
```

## System test on long videos assembled from held-out test clips

**demo_room_interactions_then_fight.mp4**: fight_segments=1, fight_segments_detected_CRITICAL=1, fight_segments_with_HIGH_or_CRITICAL=1, non_fight_segments=4, false_CRITICAL_events=1, false_HIGH_events_away_from_fights=0, mean_abs_start_error_s(CRITICAL)=6.12, fights_with_any_event(>=MEDIUM)=1, mean_latency_first_event_s=0.0, processing_time_s=22.2, video_duration_s=32.52

**demo_cctv_mixed_clips.mp4**: fight_segments=2, fight_segments_detected_CRITICAL=1, fight_segments_with_HIGH_or_CRITICAL=1, non_fight_segments=6, false_CRITICAL_events=0, false_HIGH_events_away_from_fights=0, mean_abs_start_error_s(CRITICAL)=0.49, fights_with_any_event(>=MEDIUM)=2, mean_latency_first_event_s=0.6, processing_time_s=9.7, video_duration_s=19.04

**demo_crowd_walkway_ucsd_test004.mp4**: fight_segments=0, fight_segments_detected_CRITICAL=0, fight_segments_with_HIGH_or_CRITICAL=0, non_fight_segments=1, false_CRITICAL_events=0, false_HIGH_events_away_from_fights=0, mean_abs_start_error_s(CRITICAL)=None, fights_with_any_event(>=MEDIUM)=0, mean_latency_first_event_s=None, processing_time_s=8.7, video_duration_s=18.0

## Robustness (fight detector, perturbed test clips: SCFD + AIRTLab cam1)

| Condition | n | ROC-AUC | accuracy | recall | FPR |
|---|---|---|---|---|---|
| clean | 72 | 0.856 | 0.806 | 0.694 | 0.083 |
| low_resolution | 72 | 0.880 | 0.806 | 0.722 | 0.111 |
| low_light | 72 | 0.857 | 0.708 | 0.861 | 0.444 |
| camera_shake | 72 | 0.799 | 0.597 | 1.000 | 0.806 |
| occlusion | 72 | 0.788 | 0.750 | 0.639 | 0.139 |
