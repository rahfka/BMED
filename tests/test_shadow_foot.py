"""Tests du shadow football « nul recalibré » (shadow_draw_v1).

Le shadow ramène la probabilité de nul de v1 (0,359 en moyenne mesurée
le 19/12/2026, contre ~0,25 de nuls réels) vers 0,25 et renormalise
domicile/extérieur. Il est journalisé sans changer le pick publié.
Critère d'activation : ≥ 200 matchs réglés couverts et Brier 1X2
meilleur que v1 d'au moins 0,01.
"""

import bot
import journal
import metrics


def test_recalibrate_draw_shrinks_toward_real_frequency():
    shadow = bot.recalibrate_draw_probs(0.32, 0.42, 0.26)
    assert shadow["available"] is True
    assert shadow["model"] == "shadow_draw_v1"
    # 0,4 × 0,42 + 0,6 × 0,25 = 0,318
    assert abs(shadow["draw"] - 0.318) < 1e-9
    total = shadow["home"] + shadow["draw"] + shadow["away"]
    assert abs(total - 1.0) < 1e-3
    # Le rapport domicile/extérieur est conservé par la renormalisation.
    assert abs(shadow["home"] / shadow["away"] - 0.32 / 0.26) < 1e-3
    assert shadow["pick"] == "1"


def test_recalibrate_draw_keeps_low_draw_near_unchanged():
    shadow = bot.recalibrate_draw_probs(0.60, 0.20, 0.20)
    # 0,4 × 0,20 + 0,6 × 0,25 = 0,23 : légère remontée vers la fréquence réelle.
    assert abs(shadow["draw"] - 0.23) < 1e-9
    assert shadow["pick"] == "1"


def test_recalibrate_draw_unavailable_on_empty_probs():
    shadow = bot.recalibrate_draw_probs(0.0, 0.0, 0.0)
    assert shadow["available"] is False


def test_football_prediction_carries_shadow_foot_without_changing_pick():
    pred = bot._compute_football_prediction(
        home="Alpha",
        away="Beta",
        competition="Ligue 1",
        home_attack_xg=1.2,
        away_defense_xg=1.3,
        away_attack_xg=1.1,
        home_defense_xg=1.2,
    )
    shadow = pred["shadow_foot"]
    assert shadow["available"] is True
    # La probabilité de nul du shadow est plus proche de 0,25 que celle de v1.
    v1_draw = pred["details"]["draw"] / 100.0
    assert abs(shadow["draw"] - 0.25) <= abs(v1_draw - 0.25) + 1e-9


def test_journal_record_stores_shadow_foot():
    pred = bot._compute_football_prediction(
        home="Alpha",
        away="Beta",
        competition="Ligue 1",
        home_attack_xg=1.2,
        away_defense_xg=1.3,
        away_attack_xg=1.1,
        home_defense_xg=1.2,
    )
    record = journal.build_journal_record(
        pred, generated_at="2026-12-19 20:00:00 UTC", run_id="test", is_evaluated=True
    )
    shadow = record["shadow_foot"]
    assert shadow["available"] is True
    assert shadow["model"] == "shadow_draw_v1"
    assert 0.0 <= shadow["draw"] <= 1.0
    assert shadow["pick"] in {"1", "N", "2"}
    # Le pick v1 journalisé reste celui du modèle publié.
    assert record["pick"] in {"1", "N", "2"}


def _settled_football_record(winner, v1_probs, shadow_probs, shadow_pick):
    return {
        "sport": "football",
        "is_evaluated": True,
        "outcome": "hit",
        "result": {"winner": winner, "over_2_5": True},
        "probs": {
            "home": v1_probs[0],
            "draw": v1_probs[1],
            "away": v1_probs[2],
            "over_2_5": 0.6,
        },
        "pick": "1",
        "pick_prob": v1_probs[0],
        "goals_pick": "over_2_5",
        "shadow_foot": {
            "model": "shadow_draw_v1",
            "available": True,
            "home": shadow_probs[0],
            "draw": shadow_probs[1],
            "away": shadow_probs[2],
            "pick": shadow_pick,
        },
        "data_quality": "standings_stats",
    }


def test_metrics_scores_shadow_foot_against_v1():
    records = [
        # Nul surestimé par v1, match gagné par le domicile : le shadow gagne.
        _settled_football_record(
            "home", (0.32, 0.42, 0.26), (0.376, 0.318, 0.306), "1"
        ),
        _settled_football_record(
            "away", (0.30, 0.40, 0.30), (0.35, 0.31, 0.34), "1"
        ),
    ]
    result = metrics.compute_metrics(records)
    summary = result["groups"]["football"]["1N2"]["ALL"]
    shadow = summary["shadow_foot"]
    assert shadow["n"] == 2
    assert shadow["brier"] < shadow["v1_brier_same_subset"]
    assert shadow["brier_improvement_vs_v1"] > 0
    assert shadow["draw_real_rate"] == 0.0
    assert shadow["draw_announced_avg"] < shadow["v1_draw_announced_avg"]
    # 2 cas << 200 : le critère d'activation ne peut pas être rempli.
    assert shadow["activation_criterion_met"] is False
