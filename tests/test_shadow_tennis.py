"""Tests du shadow tennis v2 (classements officiels, mesure parallèle)."""

import journal
import metrics
import tennis_rankings
from bot import (
    _attach_livetennisapi_ids,
    _compute_tennis_prediction,
    _livetennisapi_id_map_from_payloads,
    _rank_to_elo,
)

WTA_ROWS = [
    {"player": {"fullName": "Elena Rybakina"}, "ranking": 1},
    {"player": {"fullName": "Shuai Zhang"}, "ranking": 95},
    {"player": {"fullName": "Sara Sorribes Tormo"}, "ranking": 184},
    {"player": {"fullName": "Joueuse Sans Rang"}, "ranking": 0},
    {"player": {}, "ranking": 12},
    "ligne invalide",
]

ATP_TEXT = """Rankings Date:
Rank # Player
Dec 14, 2026 Grand Slam
1 Zverev, Alexander (GER) 10350 6100 0 0202460 1790
2 Sinner, Jannik (ITA) 7950 2850 0 0165000 100
5 Medvedev, Daniil 4220 510 0 0251660 2050
16 Davidovich Fokina, Alejandro (ESP) 2510 300 0 021000 500
417  Moriya, Hiroki (JPN) 119 0 0 0280 119
824 Dev, S D Prajwal (IND) 40 0 0 020 40
1000 Points
"""


def _rankings():
    rankings = tennis_rankings.parse_atp_rankings_text(ATP_TEXT)
    rankings.update(tennis_rankings.parse_wta_rankings(WTA_ROWS))
    return rankings


def test_parse_wta_api():
    rankings = tennis_rankings.parse_wta_rankings(WTA_ROWS)
    assert rankings["elena rybakina"] == 1
    assert rankings["shuai zhang"] == 95
    assert rankings["sara sorribes tormo"] == 184
    assert "joueuse sans rang" not in rankings


def test_parse_atp_pdf_texte():
    rankings = tennis_rankings.parse_atp_rankings_text(ATP_TEXT)
    assert rankings["alexander zverev"] == 1
    assert rankings["daniil medvedev"] == 5  # ligne sans nationalité
    assert rankings["alejandro davidovich fokina"] == 16  # nom composé
    assert rankings["hiroki moriya"] == 417
    assert len(rankings) == 6  # l'en-tête « 1000 Points » n'est pas un joueur


def test_appariement_accents_et_inverse():
    rankings = _rankings()
    assert tennis_rankings.find_rank("Zverev Alexander", rankings) == 1
    assert tennis_rankings.find_rank("ALEXANDER ZVEREV", rankings) == 1
    # ESPN écrit « Zhang Shuai », l'API WTA « Shuai Zhang ».
    assert tennis_rankings.find_rank("Zhang Shuai", rankings) == 95
    assert tennis_rankings.find_rank("Inconnu", rankings) is None


def test_appariement_initiale():
    rankings = _rankings()
    # live-tennis-api donne souvent « H. Moriya ».
    assert tennis_rankings.find_rank("H. Moriya", rankings) == 417
    # « S Dev » désigne S D Prajwal Dev, pas un homonyme.
    assert tennis_rankings.find_rank("S Dev", rankings) == 824
    # Initiale qui ne désigne personne : rien d'inventé.
    assert tennis_rankings.find_rank("X. Moriya", rankings) is None


def test_shadow_probabilites():
    shadow = tennis_rankings.compute_shadow(
        "Alexander Zverev", "Hiroki Moriya", _rank_to_elo, rankings=_rankings()
    )
    assert shadow["available"] is True
    assert shadow["rank_p1"] == 1
    assert shadow["prob_p1"] > 60.0
    assert shadow["pick"] == "p1"


def test_shadow_indisponible_sans_classement():
    shadow = tennis_rankings.compute_shadow(
        "Alexander Zverev", "Joueur Inconnu", _rank_to_elo, rankings=_rankings()
    )
    assert shadow["available"] is False
    assert shadow["prob_p1"] is None


def test_prediction_v1_inchangee_avec_shadow(monkeypatch):
    monkeypatch.setattr(
        tennis_rankings, "_RANKINGS_CACHE", _rankings()
    )
    pred = _compute_tennis_prediction(
        "Alexander Zverev",
        "Hiroki Moriya",
        tournament="Test",
        kickoff_utc="2026-12-20T10:00:00Z",
    )
    # v1 sans Elo réel : toujours le pile ou face, pick joueur 1.
    assert pred["details"]["prob_p1"] == 50.0
    assert pred["prediction"] == "Victoire Alexander Zverev"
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
        "player1": "Alexander Zverev",
        "player2": "Hiroki Moriya",
        "prediction": "Victoire Alexander Zverev",
        "kickoff_utc": "2026-12-20T10:00:00Z",
        "data_quality": "estimated_no_rank",
        "details": {"elo_p1": 1520, "elo_p2": 1520, "prob_p1": 50.0, "prob_p2": 50.0},
        "shadow": {
            "model": "shadow_rank_v2",
            "available": True,
            "rank_p1": 1,
            "rank_p2": 417,
            "elo_p1": 1900,
            "elo_p2": 1500,
            "prob_p1": 76.0,
            "prob_p2": 24.0,
            "pick": "p1",
        },
    }
    record = journal.build_journal_record(pred, generated_at="2026-12-19T08:00:00Z", run_id="test", is_evaluated=True)
    assert record["shadow"]["available"] is True
    assert record["shadow"]["prob_p1"] == 0.76
    assert record["shadow"]["rank_p2"] == 417
    # La v1 reste la pièce équilibrée.
    assert record["probs"]["p1"] == 0.5


def _lt_payload(match_id, p1, p2):
    return {"data": [{
        "id": match_id,
        "status": "upcoming",
        "players": {"p1": {"name": p1}, "p2": {"name": p2}},
    }]}


def test_livetennisapi_id_map_surnoms():
    id_map = _livetennisapi_id_map_from_payloads([
        _lt_payload(101, "Daniel Vega / Kai Wehnelt", "Gabriel Debru / Kaito Miyoshi"),
        _lt_payload(102, "Jannik Sinner", "Carlos Alcaraz"),
    ])
    preds = [
        {"sport": "tennis", "player1": "D. Vega / K. Wehnelt", "player2": "G. Debru / K. Miyoshi"},
        {"sport": "tennis", "player1": "C. Alcaraz", "player2": "J. Sinner"},
        {"sport": "football", "home": "Bayern", "away": "Bremen"},
    ]
    attached = _attach_livetennisapi_ids(preds, id_map)
    assert attached == 2
    assert preds[0]["livetennisapi_id"] == 101
    assert preds[1]["livetennisapi_id"] == 102
    assert "livetennisapi_id" not in preds[2]


def test_livetennisapi_id_map_ambigu_retire():
    id_map = _livetennisapi_id_map_from_payloads([
        _lt_payload(201, "A. Martin", "B. Lopez"),
        _lt_payload(202, "C. Martin", "D. Lopez"),
    ])
    preds = [{"sport": "tennis", "player1": "A. Martin", "player2": "B. Lopez"}]
    assert _attach_livetennisapi_ids(preds, id_map) == 0
    assert "livetennisapi_id" not in preds[0]
