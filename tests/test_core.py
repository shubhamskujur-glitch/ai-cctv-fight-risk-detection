"""Unit tests for tracking, windowing, event building, risk engine invariants and model files."""
import numpy as np
import pytest

from backend import config
from backend.features.extractor import HAND_NAMES, N_HAND, TrackInfo
from backend.features.window import aggregate_emb, aggregate_hand, make_windows
from backend.prediction.engine import WindowResult
from backend.prediction.risk import IX, RiskEngine, RiskState
from backend.tracking.bytetrack import ByteTracker, iou_matrix
from backend.video_processing.analyzer import build_events, fmt_ts


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], float)
    m = iou_matrix(a, b)
    assert m[0, 0] == pytest.approx(1.0) and m[0, 1] == pytest.approx(25 / 175) and m[0, 2] == 0


def test_bytetrack_keeps_ids_for_moving_boxes():
    tr = ByteTracker()
    ids = []
    for t in range(20):
        dets = np.array([[10 + 3 * t, 50, 60 + 3 * t, 200, 0.9], [300 - 3 * t, 40, 350 - 3 * t, 190, 0.85]], np.float32)
        out = tr.update(dets)
        ids.append(sorted(o.id for o in out))
    assert ids[-1] == ids[5] and len(ids[-1]) == 2


def test_bytetrack_recovers_after_short_occlusion():
    tr = ByteTracker()
    for t in range(10):
        tr.update(np.array([[10 + 2 * t, 50, 60 + 2 * t, 200, 0.9]], np.float32))
    first = tr.update(np.array([[30, 50, 80, 200, 0.9]], np.float32))[0].id
    for _ in range(3):
        tr.update(np.zeros((0, 5), np.float32))  # occluded
    back = tr.update(np.array([[38, 50, 88, 200, 0.9]], np.float32))
    assert back and back[0].id == first


def test_windows_cover_clip():
    w = make_windows(40, 16, 4)
    assert w[0] == (0, 16) and w[-1][1] == 40
    assert make_windows(3, 16, 4) == []
    assert make_windows(10, 16, 4) == [(0, 10)]


def test_aggregations_shapes():
    seq = np.random.rand(16, N_HAND).astype(np.float32)
    assert aggregate_hand(seq).shape == (4 * N_HAND,)
    assert aggregate_emb(np.random.rand(16, 1000)).shape == (3000,)


def _calm_seq(n_persons=12, T=16):
    h = np.zeros((T, N_HAND), np.float32)
    h[:, IX["n_persons"]] = n_persons
    h[:, IX["min_pair_dist"]] = 2.5
    h[:, IX["speed_mean"]] = 0.5
    return h


def test_crowd_density_alone_does_not_raise_risk():
    eng = RiskEngine(config.RISK_CONFIG)
    low = eng.fuse(eng.indicators(_calm_seq(2)), 0.02, 0.5)
    dense = eng.fuse(eng.indicators(_calm_seq(40)), 0.02, 0.5)
    assert dense == pytest.approx(low)
    assert eng.level(dense, False) == "LOW"


def test_risk_increases_with_contact_and_approach():
    eng = RiskEngine(config.RISK_CONFIG)
    h = _calm_seq(3)
    h[:, IX["min_pair_dist"]] = np.linspace(2.0, 0.3, 16)
    h[:, IX["max_pair_iou"]] = np.r_[np.zeros(6), np.full(10, 0.4)]
    h[:, IX["closing_speed_max"]] = 3.0
    h[:, IX["interact_flow"]] = np.linspace(0.2, 2.0, 16)
    h[:, IX["flow_in_persons_max"]] = np.linspace(0.1, 2.0, 16)
    calm = eng.fuse(eng.indicators(_calm_seq(3)), 0.05, 0.5)
    tense = eng.fuse(eng.indicators(h), 0.05, 0.5)
    assert tense > calm + 20


def test_chasing_indicator():
    seq = []
    for t in range(16):
        a = TrackInfo(1, [100 + 20 * t, 100, 150 + 20 * t, 250], 0.9, 2.5, 0.0, 0.0, 0.33, "running")
        b = TrackInfo(2, [20 + 20 * t, 100, 70 + 20 * t, 250], 0.9, 2.6, 0.0, 0.05, 0.33, "running")
        seq.append([a, b])
    assert RiskEngine._chasing(seq, 1.6) == 1.0
    seq_opp = [[TrackInfo(1, [0, 0, 50, 150], 1, 2.5, 0, 0.0, .3), TrackInfo(2, [60, 0, 110, 150], 1, 2.5, 0, 3.1, .3)]] * 16
    assert RiskEngine._chasing(seq_opp, 1.6) == 0.0


def _win(t, fight=False, level="LOW", score=10.0, fp=0.05):
    risk = {"risk_score": score, "risk_level": level, "indicators": {}, "observed_behaviour": [], "recommended_action": "x"}
    return WindowResult(t, t + 1.875, fp, fight, 0.5, risk, 2, [1, 2], [1, 2], 1.0, 0.1)


def test_event_builder_separates_escalation_from_fight():
    ws = [_win(i * 0.5) for i in range(10)]
    ws += [_win(5 + i * 0.5, level="HIGH", score=80) for i in range(6)]        # 3 s of escalation
    ws += [_win(8 + i * 0.5, fight=True, level="CRITICAL", score=95, fp=0.9) for i in range(8)]
    ws += [_win(12 + i * 0.5) for i in range(6)]
    ev = build_events(ws)
    assert [e["event"] for e in ev] == ["Possible escalation", "Fight detected"]
    assert ev[0]["end_s"] <= ev[1]["start_s"] + 0.5
    assert 8.0 <= ev[1]["start_s"] <= 9.5 and ev[1]["risk_level"] == "CRITICAL"


def test_event_builder_ignores_single_window_flicker():
    ws = [_win(i * 0.5) for i in range(10)]
    ws[4] = _win(2.0, level="MEDIUM", score=50)
    assert build_events(ws) == []


def test_fmt_ts():
    assert fmt_ts(154.2) == "00:02:34" and fmt_ts(3725) == "01:02:05"


@pytest.mark.skipif(not config.FIGHT_MODEL.exists(), reason="model not trained")
def test_model_files_load_and_predict():
    from backend.prediction.anomaly import AnomalyModel
    from backend.prediction.fight import FightModel
    fm = FightModel(config.FIGHT_MODEL)
    p = fm.predict_proba(np.zeros((16, N_HAND)), np.zeros((16, 1000)), np.zeros((16, 1000)))
    assert 0.0 <= p <= 1.0
    am = AnomalyModel(config.ANOMALY_MODEL)
    pct, raw = am.score(np.zeros((16, N_HAND)))
    assert 0.0 <= pct <= 1.0
    assert fm.meta["analysis_fps"] == config.ANALYSIS_FPS and fm.meta["window_frames"] == config.WINDOW_FRAMES
    assert fm.meta["hand_features"][:N_HAND] == [f"{n}__mean" for n in HAND_NAMES]


def test_event_builder_splits_separate_fights_and_bridging_windows():
    ws = [_win(0.0, fight=True, level="CRITICAL", score=90, fp=0.9), _win(0.5, fight=True, level="CRITICAL", score=90, fp=0.9)]
    ws += [_win(1.0 + i * 0.5, level="MEDIUM", score=45) for i in range(8)]          # 1.0 .. 4.5 medium bridge
    ws += [_win(5.0 + i * 0.5, fight=True, level="CRITICAL", score=95, fp=0.95) for i in range(6)]
    ev = build_events(ws)
    fights = [e for e in ev if e["event"] == "Fight detected"]
    assert len(fights) == 2
    assert fights[1]["start_s"] >= 5.0
    assert fights[0]["end_s"] <= 4.0


def test_scene_cut_detector():
    from backend.features.extractor import FeatureExtractor
    fe = FeatureExtractor.__new__(FeatureExtractor)
    fe.prev_hist = None
    a = np.full((120, 160, 3), (30, 120, 30), np.uint8)
    b = np.full((120, 160, 3), (200, 40, 220), np.uint8)
    assert fe._scene_cut(a) is False and fe._scene_cut(a.copy()) is False and fe._scene_cut(b) is True
