from backend.prediction.engine import WindowResult
from backend.video_processing.sensitivity import apply


def w(t, fp, pair=True, score=50):
    risk = {"risk_score": score, "risk_level": "CRITICAL" if fp > 0.6 else "MEDIUM", "indicators": {},
            "observed_behaviour": ["Fight-like motion pattern (classifier)"], "recommended_action": ""}
    return WindowResult(t, t + 1.875, fp, fp > 0.6, 0.5, risk, 3, [1, 2, 3], [1, 2] if pair else [], 1.0, 0.1)


LEVELS = {"medium": 38.0, "high": 72.0}


def test_standard_keeps_the_validated_decisions():
    ws = [w(i * 0.5, 0.7) for i in range(4)]
    assert apply(ws, "standard", 0.61, LEVELS) is ws


def test_strict_needs_high_probability_sustained_and_two_people():
    short = [w(i * 0.5, 0.97) for i in range(3)] + [w(1.5 + i * 0.5, 0.2) for i in range(3)]
    assert not any(x.fight_detected for x in apply(short, "strict", 0.61, LEVELS))      # too short
    long = [w(i * 0.5, 0.97) for i in range(8)]
    assert all(x.fight_detected for x in apply(long, "strict", 0.61, LEVELS))           # whole run counts
    nopair = [w(i * 0.5, 0.97, pair=False) for i in range(8)]
    assert not any(x.fight_detected for x in apply(nopair, "strict", 0.61, LEVELS))     # nobody close together
    medium = [w(i * 0.5, 0.9) for i in range(8)]
    assert not any(x.fight_detected for x in apply(medium, "strict", 0.61, LEVELS))     # below 0.95


def test_rejected_fight_falls_back_to_risk_level_with_shifted_cutoffs():
    ws = apply([w(i * 0.5, 0.9, score=95) for i in range(2)], "strict", 0.61, LEVELS)
    assert [x.risk["risk_level"] for x in ws] == ["HIGH", "HIGH"]   # 95 >= 72 + 20, but not a confirmed fight
    ws = apply([w(i * 0.5, 0.9, score=85) for i in range(2)], "strict", 0.61, LEVELS)
    assert ws[0].risk["risk_level"] == "MEDIUM"
    ws = apply([w(i * 0.5, 0.9, score=50) for i in range(2)], "strict", 0.61, LEVELS)
    assert ws[0].risk["risk_level"] == "LOW"                        # 50 < 38 + 20
