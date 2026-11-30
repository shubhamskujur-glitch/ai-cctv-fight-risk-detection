"""Incident-clip planning: events -> clips (pure logic) and an end-to-end cut on a small synthetic video."""
import cv2
import numpy as np

from backend.video_processing.clips import cut_clip, plan_clips


def ev(i, s, e, etype="Fight detected", lvl="CRITICAL", conf=0.9):
    return {"id": i, "event": etype, "risk_level": lvl, "start_s": s, "end_s": e, "confidence": conf,
            "max_fight_prob": conf, "max_risk_score": 90, "peak_time_s": (s + e) / 2, "tracking_ids": [i],
            "observed_behaviour": ["Repeated physical contact"]}


def test_fight_from_5_to_7_minutes_becomes_one_clip():
    # a 10-minute video; the detector reports the 05:00-07:00 fight in three pieces with short gaps
    events = [ev(1, 300.4, 352.0), ev(2, 354.5, 401.0), ev(3, 403.0, 419.6)]
    clips = plan_clips(events, duration=600, pad=2, merge_gap=5)
    assert len(clips) == 1
    c = clips[0]
    assert c["label"] == "Fight" and c["category"] == "fight" and c["risk_level"] == "CRITICAL"
    assert c["start"] == "00:04:58" and c["end"] == "00:07:01"
    assert c["event_ids"] == [1, 2, 3]


def test_separate_incidents_stay_separate_and_low_events_are_skipped():
    events = [ev(1, 10, 20), ev(2, 100, 110, "Possible escalation", "HIGH", 0.8),
              ev(3, 200, 205, "Anomalous movement", "LOW", 0.99)]
    clips = plan_clips(events, duration=300, pad=2, merge_gap=5, min_level="MEDIUM")
    assert [c["label"] for c in clips] == ["Fight", "Possible escalation"]
    assert clips[1]["category"] == "anomaly"


def test_escalation_followed_by_fight_is_one_fight_clip():
    events = [ev(1, 50, 58, "Possible escalation", "HIGH", 0.8), ev(2, 58.5, 80)]
    clips = plan_clips(events, duration=120, pad=2, merge_gap=5)
    assert len(clips) == 1 and clips[0]["label"] == "Fight" and clips[0]["start_s"] == 48


def test_clip_bounds_are_clamped_and_short_incidents_get_context():
    clips = plan_clips([ev(1, 0.5, 1.0)], duration=30, pad=0.5, merge_gap=5, min_len=4)
    assert clips[0]["start_s"] == 0.0 and clips[0]["duration_s"] >= 3.5
    clips = plan_clips([ev(1, 28, 29.9)], duration=30, pad=2, merge_gap=5)
    assert clips[0]["end_s"] == 30


def test_cut_clip_produces_a_playable_file_of_the_right_length(tmp_path):
    src = tmp_path / "src.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(100):  # 10 s
        vw.write(np.full((120, 160, 3), i * 2, np.uint8))
    vw.release()
    out = cut_clip(src, tmp_path / "clip.mp4", 3.0, 6.0)
    assert out is not None and out.exists()
    cap = cv2.VideoCapture(str(out))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    assert abs(n / fps - 3.0) < 0.35
