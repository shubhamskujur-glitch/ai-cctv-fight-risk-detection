# Dataset card

## Used for training/evaluation (downloaded automatically from GitHub)

### Surveillance Camera Fight Dataset (Aktı et al., IPTA 2019) (`scfd`)
- Task: fight_detection
- Source: https://github.com/seymanurakti/fight-detection-surv-dataset.git
- Licence / terms: MIT (repository licence); clips originate from YouTube – research/educational use
- Label mapping: {'fight': 'fight', 'noFight': 'non_fight'}
- Notes: 300 x 2 s clips (150 fight / 150 non-fight) from real CCTV footage. videos.txt maps clips to source YouTube videos; we split by source video to prevent leakage.

### AIRTLab Dataset for Automatic Violence Detection in Videos (Bianculli et al., Data in Brief 2020) (`airtlab`)
- Task: fight_detection
- Source: https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos.git
- Licence / terms: Free for research and educational purposes (cite the paper)
- Label mapping: {'violent': 'fight', 'non-violent': 'non_fight'}
- Notes: 350 clips, 1920x1080, two camera views of the same staged actions. Non-violent clips are deliberate hard negatives (hugs, high-fives, clapping). Same action in cam1/cam2 is kept in the same split.

### UCSD Anomaly Detection Dataset – Ped2 (Mahadevan et al., CVPR 2010) (`ucsd_ped2`)
- Task: crowd_anomaly
- Source: https://github.com/junaidwahid/UCSD-Anomaly-dataset.git (official: http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm)
- Licence / terms: Research use (see official page). Mirror of the official v1p2 archive.
- Label mapping: {'Train': 'normal', 'Test': 'frame-level labels'}
- Notes: 16 normal training clips, 12 test clips with frame-level ground truth (bikes, skaters, carts).

## Unified fight-detection set

- Clips: 650 ({'fight': 380, 'non_fight': 270}) in 249 source groups; no corrupted files removed: True
- Group-level stratified split 70/15/15 (seed 13). Counts per dataset/split/label:

| dataset/split/label | clips |
|---|---|
| airtlab/test/fight | 32 |
| airtlab/test/non_fight | 14 |
| airtlab/train/fight | 164 |
| airtlab/train/non_fight | 78 |
| airtlab/val/fight | 34 |
| airtlab/val/non_fight | 28 |
| scfd/test/fight | 20 |
| scfd/test/non_fight | 29 |
| scfd/train/fight | 106 |
| scfd/train/non_fight | 110 |
| scfd/val/fight | 24 |
| scfd/val/non_fight | 11 |

## Crowd anomaly (UCSD Ped2)

- 28 clips: {'train': 13, 'val': 3, 'test': 12} (val = 3 held-out *normal training* videos).
- Test: 2010 frames, 1648 anomalous (frame-level labels from UCSDped2.m).

## Limitations

- Small by modern standards (650 short clips). AIRTLab is staged in one room by a few actors (risk of scene/actor bias); SCFD is real CCTV but low-resolution, 2-second, often with overlays.
- Clip-level labels only: a 'fight' clip may contain calm frames. No frame-level fight boundaries and **no pre-fight annotations**.
- UCSD anomalies are non-pedestrian objects (bikes, carts) — a proxy for 'unusual movement', not violence.
- No running/chasing/falling labels were available (activity states are rule-based).

## Considered but not downloadable here (gated or unreachable host) — see `python training/download_datasets.py --list`

- **RWF-2000** — https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection — Research only; requires signing an agreement sent to the authors. Fill the agreement linked in the official README and e-mail it to the authors. Unzip into datasets/raw/rwf2000/{train,val}/{Fight,NonFight}. Then run prepare_dataset.py --include rwf2000.
- **Hockey Fight Dataset (Nievas et al., 2011)** — https://academictorrents.com/details/38d9ed996a5a75a039b84cf8a137be794e7cee89 — Research use. Download HockeyFights.zip (171 MB) via the Academic Torrents page. Extract to datasets/raw/hockey/ (files fi*.avi = fight, no*.avi = non-fight).
- **Real Life Violence Situations (Soliman et al., 2019)** — https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset — Kaggle – requires a Kaggle account. kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset ; extract to datasets/raw/rlvs/{Violence,NonViolence}.
- **UCF-Crime (Sultani et al., CVPR 2018)** — https://www.crcv.ucf.edu/projects/real-world/ — Research use. ~100 GB. Download from the official page. Temporal annotations of the test set can be used with train_risk_model.py --annotations to build pre-event windows.
- **XD-Violence (Wu et al., ECCV 2020)** — https://roc-ng.github.io/XD-Violence/ — Research use. 217 h of video; download from the official page.
- **NTU CCTV-Fights (Perez et al., ICASSP 2019)** — https://rose1.ntu.edu.sg/dataset/cctvFights/ — Research use; request form. Best candidate for genuine pre-fight risk training: 1,000 untrimmed videos with frame-level fight start/end. Convert annotations to the CSV format documented in train_risk_model.py.
- **ShanghaiTech Campus** — https://svip-lab.github.io/dataset/campus_dataset.html — Research use. Download from the official page (OneDrive/Baidu).
- **CUHK Avenue** — http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html — Research use. Download Avenue_Dataset.zip from the official page.
- **UCF101** — https://www.crcv.ucf.edu/data/UCF101.php — Research use. 6.5 GB RAR. Not used for the shipped models (CPU-only build environment).
- **Kinetics-400/700** — https://github.com/cvdfoundation/kinetics-dataset — CC BY 4.0 annotations; YouTube videos. Hundreds of GB; YouTube-sourced. Not used for the shipped models.
