# Sentinel: AI CCTV anomalous-behaviour detection and fight-risk estimation

An end-to-end prototype that watches CCTV footage (live streams or uploaded recordings) and does the following:

* **Detects people and tracks them** with temporary IDs. There is no face recognition and no identity inference.
* **Detects physical fights**, using a trained temporal classifier that outputs a calibrated probability.
* **Estimates escalation risk** on a 0–100 scale (LOW / MEDIUM / HIGH / CRITICAL). The score is built from observable
  interaction cues: approach speed, contact, motion intensity, chasing, falls and unusual movement.
* **Flags anomalous movement** against a model of normal footage.
* **Times every event** and shows it on a clickable timeline, writes an annotated video and CSV/PDF reports, and raises
  real-time alerts (dashboard + sound, WebSocket, optional e-mail and Telegram).

> Alerts are **advisory**. A human operator must review the footage and authorise any intervention. The risk score
> describes *movement patterns*, never intentions. Crowd density, appearance, clothing, age, gender or ethnicity
> are never used as evidence (density invariance is enforced in the features and unit-tested).

![Footage analysis](docs/screenshots/footage_analysis.png)

## Quick start (Windows 10/11)

You need Python 3.10–3.13 on PATH. Git is needed only if you want to re-download the datasets.

```bat
install_windows.bat         :: creates .venv, installs requirements, runs a self-check
start_windows.bat           :: starts the server and opens http://127.0.0.1:8000
start_windows.bat --demo    :: same, plus three simulated CCTV cameras from samples\
```

**One-click launcher.** Double-click `Open_Dashboard.bat` (or `Open Sentinel Dashboard.bat` in `D:\MinorProject`).
It sets up the environment on first use, starts the server in a minimised window if it is not already running, and
opens http://127.0.0.1:8000. `Stop_Dashboard.bat` stops the server. Run `Create_Desktop_Shortcut.bat` once to put
"Sentinel Dashboard" and "Stop Sentinel" shortcuts, with the app icon, on your Desktop.

Or manually:

```bat
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python run.py --check
python run.py            :: dashboard: http://127.0.0.1:8000   API docs: http://127.0.0.1:8000/docs
```

**GPU (NVIDIA):** run `pip uninstall onnxruntime && pip install onnxruntime-gpu`. The models then run on CUDA
automatically and fall back to CPU if CUDA is unavailable. `python run.py --check` prints the provider in use.

**Hardware load:** on 2 CPU cores, one camera at 8 analysed frames per second needs about 55 ms per frame, i.e. it runs
in real time. Recorded video is processed at about 1× real time on CPU.

## Using the dashboard

| Page | What it does |
|---|---|
| **Overview** | Connected/active cameras, people in view, open anomalies, fights detected, high-risk situations, recent alerts |
| **CCTV Monitoring** | Add RTSP/HTTP/webcam sources, or loop an uploaded video as a simulated live camera. Shows live boxes, track IDs, per-person state (standing/walking/running/low posture) and the risk badge. "Focus" shows the indicator breakdown |
| **Footage Analysis** | Upload MP4/AVI/MOV/MKV files. Analysis starts automatically with live progress. View the original and annotated video side by side, an event timeline you can click to jump, a risk/fight/anomaly chart, and an events table with thumbnails. Download the annotated video, CSV and PDF reports |
| **Crowd Risk** | Per-scene escalation gauge, behaviour-indicator meters, movement intensity, risk-vs-crowd-size history, and the IDs involved in a flagged interaction |
| **Alerts** | Critical/high/medium/low queues with camera, time, observed indicators, recommended action and an 8-s video clip (live) or a jump-to-timestamp link (uploads). Acknowledge, dismiss or resolve each alert. Send a test notification |
| **Model Performance** | Held-out test metrics, ROC/PR curves, confusion matrices, training curves |

**Incident clips.** After an uploaded video is analysed, every incident is also cut out as its own video.
Detections less than 5 s apart are merged into one clip, so a fight from 05:00 to 07:00 comes back as one
04:58–07:02 clip with 2 s of context on each side. Each clip comes in two versions, the original footage and an
annotated copy with boxes and IDs. On the Footage Analysis page, the **Detected clips** panel lets you play each
clip, filter fights vs other anomalies, download clips one by one or **all as a ZIP**, and jump to the clip's moment
in the full video. Upload alerts play their clip too. Clips are stored in
`outputs/annotated_videos/<job>/clips/`. For videos analysed before this feature, press **Generate clips**.
Padding, merge gap and minimum level are set in `.env` (`HAD_CLIP_*`).

E-mail and Telegram alerts are enabled by copying `.env.example` to `.env` and filling in SMTP or bot credentials.
Nothing is hard-coded. Both channels are tested against local mock servers in `tests/test_notifications.py`.

## Results (held-out test data only)

All splits are made at the source-video level: SCFD clips from the same YouTube video, and AIRTLab cam1/cam2 views of
the same action, are never separated. Model selection and thresholds use validation only. The full report is in
`outputs/training_results/EVALUATION_REPORT.md`.

**Fight detection.** Results are clip-level on 107 test clips (52 fights). The selected fusion MLP uses motion
features plus MobileNetV2 frame and interaction-region features:

| Model | Test ROC-AUC | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| Motion/interaction features → logistic regression | 0.845 | 0.757 | 0.732 | 0.788 | 0.759 | 0.273 |
| Motion/interaction features → gradient boosting | 0.847 | 0.766 | 0.721 | 0.846 | 0.779 | 0.309 |
| MobileNetV2 + temporal pooling → logistic regression | 0.894 | 0.776 | 0.706 | 0.923 | 0.800 | 0.364 |
| **Fusion MLP (selected on validation)** | **0.905** | **0.832** | **0.905** | 0.731 | **0.809** | **0.073** |
| MobileNetV2 + GRU sequence model | 0.893 | 0.748 | 0.667 | 0.962 | 0.787 | 0.455 |
| Ensemble of top 2 | 0.909 | 0.804 | 0.792 | 0.808 | 0.800 | 0.200 |

* **Per dataset (selected model):**
  * AIRTLab (staged, includes hug/high-five hard negatives): ROC-AUC 0.964, accuracy 0.891.
  * SCFD (real, low-resolution CCTV): ROC-AUC 0.779, recall 0.50. This is the weak spot.
  * UCSD dense pedestrian crowds: 0 of 12 videos falsely flagged.
* **High-recall operating point** (threshold chosen on validation): recall 0.769, precision 0.889, FPR 0.091.
* **Grouped 5-fold CV** on train+val (clip ROC-AUC): MobileNetV2+pooling 0.870 ± 0.005, fusion MLP 0.861 ± 0.028.
* **Anomaly detection, UCSD Ped2 benchmark** (frame-level, official test set): scene-specific model ROC-AUC up to
  0.824. The generic cross-scene model is weak (≈ 0.55–0.68 AUC), which is expected, so its weight in the risk score is
  small.
* **Escalation-risk score:**
  * Fight vs. normal windows: ROC-AUC 0.948.
  * Normal test windows reaching CRITICAL: 4.8 %.
  * Hard negatives (hugs, high-fives) reaching CRITICAL: 3.4 %.
  * Held-out dense crowds: 0 % CRITICAL.
  * Fight windows reaching CRITICAL: 85 %.
* **Escalation-risk caveat:** the score is *not* a validated probability of a future fight, because no reachable
  dataset contains annotated pre-fight periods. See the limitations below.

* **System test** on long videos assembled only from held-out test clips:
  * Every one of the 3 real fights received an event of level MEDIUM or higher, with a mean latency of 0.6 s or less.
  * 2 of the 3 escalated to CRITICAL. The one that stayed lower started with a single punch.
  * There was 1 false CRITICAL, on a greeting.
  * The dense-crowd walkway video produced 0 events.
  * Processing ran at about 1× real time on CPU.
* **Robustness** of the fight detector on 72 perturbed test clips (ROC-AUC, clean 0.856):

  | Condition | ROC-AUC | False-positive rate at the default threshold |
  |---|---|---|
  | Low resolution | 0.880 | — |
  | Low light | 0.857 | 0.44 |
  | Camera shake | 0.799 | 0.81 |
  | Occlusion | 0.788 | — |

  Ranking quality holds up, but low light and camera shake **shift the probabilities**. Calibrate the threshold on each
  site and stabilise shaky cameras.

## Reproducing the training

```bat
python run.py --train
```

This runs the following steps in order:

1. `download_datasets.py` clones SCFD, AIRTLab and UCSD Ped2 from GitHub and prints instructions for the gated datasets.
2. `prepare_dataset.py` validates every video, maps labels, makes leak-free group splits, and writes manifests and the
   dataset card.
3. `extract_features.py --augment` runs detection, tracking, optical flow and CNN embeddings. It is resumable.
4. `train_fight_model.py` compares six models, tunes hyperparameters, calibrates, picks thresholds, runs CV and exports
   the model.
5. `train_anomaly_model.py` trains the anomaly models.
6. `train_risk_model.py` calibrates risk thresholds and weights from normal data and validation.
7. `evaluate_models.py` runs the system test and robustness test and writes the report.

Training is CPU-only and takes about 45 minutes on 2 cores, most of it in feature extraction. Interrupted extraction
resumes automatically, and `train_fight_model.py --resume` resumes GRU training from its checkpoint. The per-frame
feature cache is shipped in `datasets/processed/features`, so steps 4–7 can be re-run without downloading the videos.

When temporally annotated fight data is available (NTU CCTV-Fights, UCF-Crime temporal annotations), train a genuine
pre-fight model:

```bat
python training\train_risk_model.py --annotations events.csv --horizon 10
:: events.csv columns: video_path,event_start_s,event_end_s
```

## Project layout

```
backend/            FastAPI app, detection (ONNX), ByteTrack, features, models (NumPy inference), risk engine,
                    video analyzer, live cameras, alerts, SQLite
frontend/           React + Tailwind dashboard (src/) and pre-built bundle (dist/)
training/           dataset download/prep, feature extraction, training, evaluation
models/             person detector + MobileNetV2 (ONNX), trained fight/anomaly models (.npz), risk config
datasets/           manifests, dataset card, processed feature cache (raw videos are downloaded by script)
outputs/            training_results/ (metrics, plots, logs, reports), annotated videos, event reports
samples/            demo videos assembled ONLY from held-out test clips (+ sources.json ground truth)
tests/              unit tests (tracking, events, risk invariants, GRU gradient check, notifications)
docs/               ARCHITECTURE.md, screenshots/
```

## Limitations (read before deploying)

1. **Small, specific training data.** The models were trained on 650 short clips plus 28 UCSD clips. The RWF-2000, RLVS,
   UCF-Crime, XD-Violence, ShanghaiTech, Avenue, UCF101 and Kinetics datasets were not reachable from the build
   environment; they are gated or on blocked hosts. `datasets/DATASET_CARD.md` has instructions for each. Expect lower
   accuracy on new camera angles, and fine-tune on site footage before relying on the system. On real low-resolution
   CCTV (SCFD), recall at the default threshold is only 0.50.
2. **No pre-fight ground truth.** Module D is a calibrated behavioural escalation score, not a validated predictor. The
   `--annotations` pipeline exists for when such data is available. In the shipped data, the geometric indicators
   (approach speed, box contact) carried little evidence; hugs create contact too. The score is therefore dominated by
   the learned fight-pattern probability, and the indicators mainly serve as explanations.
3. **Activity states are rule-based.** Walking, running, low posture and chasing are kinematic thresholds, not a learned
   classifier, because no labelled activity data was reachable. Pose-based recognition is a natural upgrade.
4. **CPU-trained models.** End-to-end video networks (3D-CNN, video transformers) could not be trained without a GPU or
   PyTorch. On a GPU machine, fine-tuning such a model on RWF-2000 is the most valuable next step. The feature and
   evaluation pipeline is ready for it.
5. **Anomaly detection is scene-dependent.** The generic model generalises poorly across scenes. Per-camera
   calibration on normal footage is the recommended deployment practice; the scene-specific UCSD results show the gain
   (0.82 vs 0.55 AUC).
6. **Lighting and camera motion.** Darkness and camera shake raise fight probabilities; on perturbed test clips the FPR
   rose to 0.44 and 0.81 respectively. Re-select the threshold on footage from the actual site, and use stabilised or
   fixed mounts.
7. **Detector choice.** The models were trained with NanoDet features. YOLOX or YOLOv8 (`HAD_DETECTOR`) give cleaner
   boxes but shift the feature distribution slightly. Re-run the training pipeline after switching.
8. **Legal and privacy.** CCTV analytics is regulated in many jurisdictions (for example GDPR and the DPDP Act).
   Configure retention of `outputs/`, restrict network access to the dashboard (it has no authentication by default),
   and keep a human in the loop.

## Datasets and licences

The datasets are SCFD (MIT; Aktı et al., IPTA 2019), AIRTLab (research and education; Bianculli et al., Data in Brief
2020) and UCSD Ped2 (research use; Mahadevan et al., CVPR 2010). Cite them if you publish results.

The bundled ONNX models are NanoDet-Plus, YOLOX-S and MobileNetV2 from OpenCV Zoo (Apache-2.0).
