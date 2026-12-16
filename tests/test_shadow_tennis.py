"""Tests du shadow tennis v2 (classements réels, mesure parallèle)."""

import journal
import metrics
import tennis_rankings
from bot import _compute_tennis_prediction, _rank_to_elo

PLAYERS_CSV = """player_id,name_first,name_last,hand,dob,ioc,height,wikidata_id
104745,Novak,Djokovic,R,19870522,SRB,188,Q5812
104918,Rafael,Nadal,L,19860603,ESP,185,Q10132
200001,Élise,Mertens,R,19951117,BEL,179,
"""

RANKINGS_CSV = """ranking_date,ranking,player_id,ranking_points
20261214,2,104745,8000
20261214,50,104918,1000
20261207,1,104745,9000
"""


def _rankings():
    return tennis_rankings.parse_rankings_csv(
        RANKINGS_CSV, tennis_rankings.parse_players_csv(PLAYERS_CSV)
    )


def test_parse_classements_derniere_date():
    rankings = _rankings()
    assert rankings["novak djokovic"] == 2
    assert rankings["rafael nadal"] == 50


def test_appariement_accents_et_inverse():
    rankings = _rankings()
    assert tennis_rankings.find_rank("Élise Mertens", rankings) is None  # pas classée ici
    assert tennis_rankings.find_rank("Djokovic Novak", rankings) == 2
    assert tennis_rankings.find_rank("NOVAK DJOKOVIC", rankings) == 2
    assert tennis_rankings.find_rank("Inconnu", rankings) is None


def test_shadow_probabilites():
    shadow = tennis_rankings.compute_shadow(
        "Novak Djokovic", "Rafael Nadal", _rank_to_elo, rankings=_rankings()
    )
    assert shadow["available"] is True
    assert shadow["rank_p1"] == 2
    assert shadow["prob_p1"] > 60.0
    assert shadow["pick"] == "p1"


def test_shadow_indisponible_sans_classement():
    shadow = tennis_rankings.compute_shadow(
        "Novak Djokovic", "Joueur Inconnu", _rank_to_elo, rankings=_rankings()
    )
    assert shadow["available"] is False
    assert shadow["prob_p1"] is None


def test_prediction_v1_inchangee_avec_shadow(monkeypatch):
    monkeypatch.setattr(
        tennis_rankings, "_RANKINGS_CACHE", _rankings()
    )
    pred = _compute_tennis_prediction(
        "Novak Djokovic",
        "Rafael Nadal",
        tournament="Test",
        kickoff_utc="2026-12-20T10:00:00Z",
    )
    # v1 sans Elo réel : toujours le pile ou face, pick joueur 1.
    assert pred["details"]["prob_p1"] == 50.0
    assert pred["prediction"] == "Victoire Novak Djokovic"
    # Shadow : probabilité informative, séparée.
    assert pred["shadow"]["available"] is True
    assert pred["shadow"]["prob_p1"] > 60.0


def _settled_tennis_record(shadow_prob_p1, p1_won):
    return {
        "sport": "tennis",
        "data_quality": "estimated_no_rank",
        "is_evaluated": True,
        "settled_at": "2026-12-17T00:00:00Z",
        "result": {"winner": "home" if p1_won else "away", "sets_played": 2},
        "outcome": "hit" if p1_won else "miss",
        "probs": {"p1": 0.5, "p2": 0.5},
        "pick": "p1",
        "inputs": {"elo_p1": 1520, "elo_p2": 1520},
        "shadow": {
            "available": True,
            "prob_p1": shadow_prob_p1,
            "prob_p2": 1.0 - shadow_prob_p1,
            "pick": "p1" if shadow_prob_p1 >= 0.5 else "p2",
        },
    }


def test_metriques_shadow_bat_la_piece():
    records = [
        _settled_tennis_record(0.8, True),
        _settled_tennis_record(0.8, True),
        _settled_tennis_record(0.2, False),
        _settled_tennis_record(0.2, False),
    ]
    result = metrics.compute_metrics(records)
    summary = result["groups"]["tennis"]["tennis_winner"]["ALL"]
    assert summary["brier"] == 0.25  # v1 = pièce équilibrée
    shadow = summary["shadow"]
    assert shadow["n"] == 4
    assert shadow["brier"] < 0.25
    assert shadow["brier_improvement_vs_v1"] > 0.01
    assert shadow["hit_rate"] == 1.0


def test_journal_champs_shadow():
    pred = {
        "sport": "tennis",
        "player1": "Novak Djokovic",
        "player2": "Rafael Nadal",
        "prediction": "Victoire Novak Djokovic",
        "kickoff_utc": "2026-12-20T10:00:00Z",
        "data_quality": "estimated_no_rank",
        "details": {"elo_p1": 1520, "elo_p2": 1520, "prob_p1": 50.0, "prob_p2": 50.0},
        "shadow": {
            "model": "shadow_rank_v2",
            "available": True,
            "rank_p1": 2,
            "rank_p2": 50,
            "elo_p1": 1800,
            "elo_p2": 1550,
            "prob_p1": 76.0,
            "prob_p2": 24.0,
            "pick": "p1",
        },
    }
    record = journal.build_journal_record(pred, generated_at="2026-12-19T08:00:00Z", run_id="test", is_evaluated=True)
    assert record["shadow"]["available"] is True
    assert record["shadow"]["prob_p1"] == 0.76
    assert record["shadow"]["rank_p2"] == 50
    # La v1 reste la pièce équilibrée.
    assert record["probs"]["p1"] == 0.5
