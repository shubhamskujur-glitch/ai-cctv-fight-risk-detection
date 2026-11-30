# Technical documentation — AI architecture

## 1. Design goals and constraints

* **Assist, don't decide.** Every output is advisory. The system describes *observable movement patterns*
  (approach speed, contact, motion intensity, pursuit, falls). It never infers intent and never uses identity,
  faces, appearance, clothing, age, gender, ethnicity or crowd density as evidence of violence.
* **Same features in training and deployment.** `backend/features/extractor.py` is the only feature code. The
  dataset pipeline and the live/offline analyzers both call it, so training and serving cannot drift apart.
* **Runs anywhere.** The trained models are exported to plain NumPy `.npz` files. Neural backbones are ONNX and run
  through onnxruntime: CUDA or DirectML if present, otherwise CPU. The deployed app needs neither PyTorch nor
  scikit-learn.
* **Build environment.** The models were trained in a cloud sandbox with 2 CPU cores, 8 GB RAM, no GPU, no PyPI/PyTorch,
  and network access only to GitHub. That ruled out end-to-end video-network training (3D-CNN or video transformers on
  Kinetics). It also ruled out the gated datasets: RWF-2000, RLVS, UCF-Crime, XD-Violence, ShanghaiTech, Avenue and
  UCF101. The architecture uses pretrained ONNX perception models plus temporal models trained on CPU. Every reported
  number was measured on held-out data.

## 2. Pipeline

```
CCTV camera / uploaded video
  │  resample to 8 fps (frame-accurate timestamps kept)
  ▼
Person detection — NanoDet-Plus 416 (COCO, ONNX)  ·  optional YOLOX-S / YOLOv8 via HAD_DETECTOR
  ▼
ByteTrack (Kalman + two-stage IoU association) → temporary track IDs, velocity, acceleration, heading
  ▼
Per-frame features
  • dense optical flow (Farnebäck, camera-motion compensated): magnitude, moving fraction, direction entropy
  • kinematics normalised by body height (scale/resolution invariant): speed, acceleration, aspect-ratio change
  • interaction: pairwise normalised distance, box overlap (contact proxy), closing speed, motion inside the
    interaction region and its direction disorder
  • MobileNetV2 (ImageNet, ONNX) embeddings of the whole frame and of the interaction "focus" region
  ▼
2-second sliding windows (16 frames, hop 0.5 s)
  ├─► Fight detector (Module C)      → calibrated fight probability, "FIGHT" after 2 consecutive positive windows
  ├─► Anomaly model                  → percentile vs. normal footage
  └─► Escalation-risk engine (Mod. D) → 0–100 score, LOW/MEDIUM/HIGH/CRITICAL, observed indicators
  ▼
Event builder (incidents, pre-fight escalation segment, timestamps) → alerts, annotated video, CSV/PDF reports
  ▼
FastAPI (REST + WebSocket + MJPEG) → React dashboard → operator
```

## 3. Module A: detection and tracking

| Component | Choice | Why |
|---|---|---|
| Detector | NanoDet-Plus-m 416 (OpenCV Zoo, Apache-2.0) | ~17 ms/frame on 2 CPU cores; YOLOX-S is cleaner but 8× slower (both bundled) |
| Tracker | ByteTrack re-implemented in NumPy/SciPy | Low-score detections recover occluded people in crowds; no re-ID network → no appearance identity |
| Motion | Farnebäck optical flow at 192 px width | Captures limb motion the boxes miss; the median flow is subtracted to cancel camera pan/shake |

Unit tests cover ID persistence for crossing boxes and recovery after a 3-frame occlusion (`tests/test_core.py`).

## 4. Module B: activity states

No labelled walking/running/falling dataset was reachable, so per-person states are **rule-based kinematics** rather
than a learned classifier:

| State | Rule |
|---|---|
| standing | speed < 0.3 body-heights/s |
| walking | speed 0.3–1.6 body-heights/s |
| running | speed > 1.6 body-heights/s |
| fallen / low posture | box width/height > 1.15 |
| chasing | two running tracks with heading cosine > 0.7, within 4 body heights, for ≥ 1 s |
| pushing / contact | handled by the contact and acceleration indicators of Module D |

The **learned temporal activity models** are the fight classifiers in Module C. They compare frame-feature CNN +
temporal pooling, CNN + GRU, and a fusion MLP.

## 5. Module C: fight detection

Six candidates are trained on the same group-level train split, selected on validation, and reported once on test:

| id | architecture |
|---|---|
| `lr_hand` | 80 motion/interaction window statistics → logistic regression |
| `hgb_hand` | same features → histogram gradient boosting |
| `lr_cnn` | MobileNetV2 frame embeddings, temporal pooling (mean/std/mean-abs-delta) → PCA-96 → logistic regression ("CNN + pooling") |
| `mlp_fusion` | hand + CNN(frame) + CNN(interaction region) → MLP |
| `gru_seq` | per-frame [hand ‖ PCA(CNN frame) ‖ PCA(CNN region)] sequence → GRU-32, masked mean-pool. Trained with hand-written BPTT + Adam, feature-noise and frame-dropout augmentation, early stopping (gradient-checked in `tests/test_gru_gradcheck.py`) |
| `ensemble` | mean logit of the two best on validation |

Training details:

* Class imbalance: balanced class weights, minority oversampling for the MLP, positive-class weight for the GRU.
* Hyperparameters are grid-searched on validation.
* Each video gets one augmented copy (horizontal flip, gamma/contrast jitter, blur), for the train split only.
* Platt calibration on validation windows.
* Two operating thresholds, both chosen on validation: F1-optimal (default) and high-recall (recall ≥ 0.9 on val).
* Every exported model is reloaded and checked to reproduce the evaluation numbers. The NumPy MLP and tree exports are
  parity-checked against scikit-learn.

**Density invariance (found and fixed during testing).** The first trained model fired CRITICAL on 97 % of windows
of dense but calm pedestrian crowds (UCSD). The cause was the fusion MLP extrapolating on raw crowd-count features: the
training clips held 2–4 people, while UCSD holds 8+. Three fixes were applied (see
`outputs/training_results/fight_ablations.md`):

1. Count features are capped inside the window aggregation (people → 0/1/2/3+, close pairs → any).
2. All standardised classifier inputs are clipped to ±6σ.
3. UCSD Ped2 normal crowds are added as non-fight data, keeping their official split.

After the fixes, held-out crowd windows give 0 % CRITICAL.

**Robust streaming.** A colour-histogram scene-cut detector (for camera switches and PTZ jumps) resets tracking and
optical flow and restarts the temporal window. Windows are only scored once they hold the full 2 s, the same as in
training.

**Leakage control.** Splits are made per source group, never per clip:

* SCFD clips cut from the same YouTube video share a group, taken from `videos.txt`.
* AIRTLab cam1/cam2 recordings of the same staged action share a group.

`prepare_dataset.py` asserts that no group appears in more than one split.

## 6. Anomaly detection

The anomaly model is trained only on normal footage. Its raw novelty score is converted to an empirical percentile
against held-out normal windows, so 0.99 means "more unusual than 99 % of normal validation windows".

* **Scene-specific benchmark** on UCSD Ped2 (official protocol): Mahalanobis with Ledoit-Wolf covariance, k-NN and PCA
  reconstruction, with and without a coarse 3×4 spatial flow grid.
* **Generic deployable model**: fitted on pooled normal windows (UCSD train plus non-fight train clips) and selected on
  validation. Cross-scene novelty detection is inherently weak; see the evaluation report. Its weight in the risk score
  is therefore modest. It also cannot raise risk unless it exceeds the 90th percentile, and it contributes at most
  ~30 points.

## 7. Module D: escalation risk

The risk score is a transparent, auditable noisy-OR of the following evidence:

* Behavioural indicators, each in [0, 1]:
  * rapid approach
  * repeated physical contact
  * intense close-range motion
  * escalating motion (positive slope)
  * sudden aggressive movement (acceleration or posture change)
  * chasing
  * fall/struggle
* Fight probability.
* Anomaly percentile.

The score is smoothed with an EMA.

* **Thresholds** come from percentiles (95th–99th) of the same quantities on *normal training windows*. An indicator
  therefore only fires when behaviour is rarer than almost all normal interactions in the training data.
* **Weights and level cut-offs** are tuned on validation so that at most ~5 % of normal validation windows reach HIGH.
* **Density invariance**: the person count is used only to require ≥ 2 people for interaction indicators. A unit test
  asserts that 2 vs. 40 calm people give identical risk.
* **CRITICAL** is reserved for a detected fight, meaning fight probability above threshold in two consecutive windows.

**Honest limitation.** None of the reachable datasets has annotated pre-fight periods, so this is a behavioural
escalation score and **not** a validated probability that a fight will happen.

`training/train_risk_model.py --annotations events.csv` trains and evaluates a genuine pre-event model from temporally
annotated videos such as NTU CCTV-Fights or UCF-Crime temporal annotations:

* Positives are windows ending 1–10 s *before* onset; controls are windows ≥ 20 s away from any event.
* Splits are made by video.
* It reports lead time.

The code path was verified on UCSD anomaly onsets (`--smoke-test-ucsd`); that is a pipeline test, not a fight result.

## 8. Event building and timestamps

Flagged windows are grouped into incidents (gap ≤ 1.5 s; single-window flicker is ignored).

* **Incident containing a fight:** it yields a CRITICAL `Fight detected` event. If elevated-risk windows came ≥ 1 s
  before the fight, the incident also yields a separate escalation event covering that lead-up.
* **Other incidents:** they are typed by severity and dominant cue: possible escalation, suspicious interaction,
  anomalous movement, chasing, or fall/struggle.

Event start and end are taken from the window centres widened by half a hop. The timestamp error is measured in
`outputs/training_results/system_test.json`.

## 9. Serving

| Part | Details |
|---|---|
| Backend | FastAPI app (`backend/main.py`) running on uvicorn |
| Database | SQLite through the standard library (`backend/database/db.py`); a PostgreSQL swap point is documented in that module |
| Live cameras | One thread per source (RTSP, HTTP, webcam, or a looped file for simulation) runs the same `StreamAnalyzer` |
| Live outputs | MJPEG preview, WebSocket status, and an alert clip of the last 8 s |
| Uploads | Processed one at a time in a worker thread, with progress over WebSocket |
| Annotated video | Transcoded to H.264 with the bundled ffmpeg (imageio-ffmpeg) so it plays in browsers |
| Alerts | SQLite records with a de-duplication cooldown, WebSocket push, optional SMTP e-mail and Telegram (credentials only from `.env`). Operators can acknowledge, dismiss or resolve them |
| Frontend | React 19 + Tailwind v4, bundled with esbuild into `frontend/dist` (pre-built, served by FastAPI) |

Recharts could not be installed in the offline build environment, so the charts are small dependency-free SVG
components (`frontend/src/components/charts.jsx`).
