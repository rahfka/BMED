"""Tests du résumé compact envoyé à brainbot (affichage des métriques)."""

from metrics import compact_summary


def _tennis_record(outcome: str, shadow_p1: float | None = None) -> dict:
    record = {
        "sport": "tennis",
        "is_evaluated": True,
        "outcome": outcome,
        "result": {"winner": "home" if outcome == "hit" else "away"},
        "probs": {"p1": 0.5, "p2": 0.5},
        "pick": "p1",
    }
    if shadow_p1 is not None:
        record["shadow"] = {"available": True, "prob_p1": shadow_p1, "pick": "p1"}
    return record


def test_resume_vide():
    s = compact_summary([])
    assert s["settled"] == 0
    assert s["hit_rate"] is None
    assert s["shadow"] is None


def test_resume_avec_shadow():
    # Shadow confiant et juste des deux côtés : 0,8 sur le vainqueur à chaque fois.
    records = [_tennis_record("hit", 0.8), _tennis_record("miss", 0.2)]
    s = compact_summary(records)
    assert s["settled"] == 2
    assert s["hits"] == 1
    assert s["hit_rate"] == 0.5
    assert s["shadow"]["n"] == 2
    assert s["shadow"]["target"] == 200
    # Shadow confiant (0.8) : meilleur que v1 (0.5) sur ce sous-ensemble.
    assert s["shadow"]["brier_improvement_vs_v1"] > 0
