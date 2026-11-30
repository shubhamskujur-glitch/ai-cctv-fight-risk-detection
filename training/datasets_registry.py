"""Registry of datasets considered for this project (sources, licences, access, use)."""

DATASETS = {
    # ------------------------------------------------------------------ auto-downloadable (git)
    "scfd": {
        "name": "Surveillance Camera Fight Dataset (Aktı et al., IPTA 2019)",
        "task": "fight_detection",
        "access": "auto",
        "git": "https://github.com/seymanurakti/fight-detection-surv-dataset.git",
        "sparse": None,
        "license": "MIT (repository licence); clips originate from YouTube – research/educational use",
        "classes": {"fight": "fight", "noFight": "non_fight"},
        "notes": "300 x 2 s clips (150 fight / 150 non-fight) from real CCTV footage. videos.txt maps clips "
                 "to source YouTube videos; we split by source video to prevent leakage.",
    },
    "airtlab": {
        "name": "AIRTLab Dataset for Automatic Violence Detection in Videos (Bianculli et al., Data in Brief 2020)",
        "task": "fight_detection",
        "access": "auto",
        "git": "https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos.git",
        "sparse": None,
        "license": "Free for research and educational purposes (cite the paper)",
        "classes": {"violent": "fight", "non-violent": "non_fight"},
        "notes": "350 clips, 1920x1080, two camera views of the same staged actions. Non-violent clips are "
                 "deliberate hard negatives (hugs, high-fives, clapping). Same action in cam1/cam2 is kept in the "
                 "same split.",
    },
    "ucsd_ped2": {
        "name": "UCSD Anomaly Detection Dataset – Ped2 (Mahadevan et al., CVPR 2010)",
        "task": "crowd_anomaly",
        "access": "auto",
        "git": "https://github.com/junaidwahid/UCSD-Anomaly-dataset.git",
        "sparse": ["UCSD_Anomaly_Dataset.v1p2/UCSDped2"],
        "official": "http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm",
        "license": "Research use (see official page). Mirror of the official v1p2 archive.",
        "classes": {"Train": "normal", "Test": "frame-level labels"},
        "notes": "16 normal training clips, 12 test clips with frame-level ground truth (bikes, skaters, carts).",
    },
    # ------------------------------------------------------------------ gated / manual
    "rwf2000": {
        "name": "RWF-2000", "task": "fight_detection", "access": "manual",
        "official": "https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection",
        "license": "Research only; requires signing an agreement sent to the authors",
        "instructions": "Fill the agreement linked in the official README and e-mail it to the authors. Unzip into "
                        "datasets/raw/rwf2000/{train,val}/{Fight,NonFight}. Then run prepare_dataset.py --include rwf2000.",
    },
    "hockey": {
        "name": "Hockey Fight Dataset (Nievas et al., 2011)", "task": "fight_detection", "access": "manual",
        "official": "https://academictorrents.com/details/38d9ed996a5a75a039b84cf8a137be794e7cee89",
        "license": "Research use",
        "instructions": "Download HockeyFights.zip (171 MB) via the Academic Torrents page. Extract to "
                        "datasets/raw/hockey/ (files fi*.avi = fight, no*.avi = non-fight).",
    },
    "rlvs": {
        "name": "Real Life Violence Situations (Soliman et al., 2019)", "task": "fight_detection", "access": "manual",
        "official": "https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset",
        "license": "Kaggle – requires a Kaggle account",
        "instructions": "kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset ; extract to "
                        "datasets/raw/rlvs/{Violence,NonViolence}.",
    },
    "ucf_crime": {
        "name": "UCF-Crime (Sultani et al., CVPR 2018)", "task": "violence/anomaly + temporal annotations",
        "access": "manual", "official": "https://www.crcv.ucf.edu/projects/real-world/",
        "license": "Research use", "instructions": "~100 GB. Download from the official page. Temporal annotations "
        "of the test set can be used with train_risk_model.py --annotations to build pre-event windows.",
    },
    "xd_violence": {
        "name": "XD-Violence (Wu et al., ECCV 2020)", "task": "violence", "access": "manual",
        "official": "https://roc-ng.github.io/XD-Violence/", "license": "Research use",
        "instructions": "217 h of video; download from the official page.",
    },
    "ntu_cctv_fights": {
        "name": "NTU CCTV-Fights (Perez et al., ICASSP 2019)", "task": "fight detection with start/end times",
        "access": "manual", "official": "https://rose1.ntu.edu.sg/dataset/cctvFights/",
        "license": "Research use; request form",
        "instructions": "Best candidate for genuine pre-fight risk training: 1,000 untrimmed videos with frame-level "
                        "fight start/end. Convert annotations to the CSV format documented in train_risk_model.py.",
    },
    "shanghaitech": {
        "name": "ShanghaiTech Campus", "task": "crowd_anomaly", "access": "manual",
        "official": "https://svip-lab.github.io/dataset/campus_dataset.html", "license": "Research use",
        "instructions": "Download from the official page (OneDrive/Baidu).",
    },
    "avenue": {
        "name": "CUHK Avenue", "task": "crowd_anomaly", "access": "manual",
        "official": "http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html",
        "license": "Research use", "instructions": "Download Avenue_Dataset.zip from the official page.",
    },
    "ucf101": {
        "name": "UCF101", "task": "activity_recognition", "access": "manual",
        "official": "https://www.crcv.ucf.edu/data/UCF101.php", "license": "Research use",
        "instructions": "6.5 GB RAR. Not used for the shipped models (CPU-only build environment).",
    },
    "kinetics": {
        "name": "Kinetics-400/700", "task": "activity_recognition", "access": "manual",
        "official": "https://github.com/cvdfoundation/kinetics-dataset", "license": "CC BY 4.0 annotations; YouTube videos",
        "instructions": "Hundreds of GB; YouTube-sourced. Not used for the shipped models.",
    },
}
