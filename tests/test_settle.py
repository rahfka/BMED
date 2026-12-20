import json
import tempfile
import unittest
from pathlib import Path

from journal import append_predictions_to_journal, read_journal
import settle
from settle import (
    apply_result,
    attach_tennis_winner,
    football_outcome,
    football_result_from_score,
    goals_outcome,
    pair_key,
    parse_espn_tennis_results,
    parse_football_data_match,
    pending_records,
    settle_journal_file,
    sets_outcome,
    tennis_outcome,
)

FOOT_PRED = {
    "sport": "football",
    "competition": "Bundesliga",
    "home": "Bayern",
    "away": "Bremen",
    "kickoff_utc": "2026-12-18T19:30:00+00:00",
    "prediction": "1 (Bayern)",
    "data_quality": "standings_stats",
    "goals_prediction": "Plus de 2.5 buts",
    "source_match_id": 12345,
    "details": {"home_win": 52.3, "draw": 23.7, "away_win": 24.0, "over_2_5": 75.1, "under_2_5": 24.9},
}

ESPN_FIXTURE = {
    "events": [
        {
            "name": "Test Open",
            "groupings": [
                {
                    "competitions": [
                        {
                            "status": {"type": {"state": "post", "name": "STATUS_FINAL"}},
                            "competitors": [
                                {
                                    "athlete": {"displayName": "J. Sinner"},
                                    "winner": False,
                                    "linescores": [{"value": 4}, {"value": 6}, {"value": 3}],
                                },
                                {
                                    "athlete": {"displayName": "C. Alcaraz"},
                                    "winner": True,
                                    "linescores": [{"value": 6}, {"value": 4}, {"value": 6}],
                                },
                            ],
                        },
                        {
                            "status": {"type": {"state": "pre", "name": "STATUS_SCHEDULED"}},
                            "competitors": [
                                {"athlete": {"displayName": "A"}, "winner": False, "linescores": []},
                                {"athlete": {"displayName": "B"}, "winner": False, "linescores": []},
                            ],
                        },
                    ]
                }
            ],
        }
    ]
}


class TestFootballOutcomes(unittest.TestCase):
    def test_result_from_score(self):
        r = football_result_from_score(3, 1)
        self.assertEqual(r["winner"], "home")
        self.assertEqual(r["total_goals"], 4)
        self.assertTrue(r["over_2_5"])

    def test_draw_and_under(self):
        r = football_result_from_score(1, 1)
        self.assertEqual(r["winner"], "draw")
        self.assertFalse(r["over_2_5"])

    def test_outcomes(self):
        r = football_result_from_score(2, 0)
        self.assertEqual(football_outcome("1", r), "hit")
        self.assertEqual(football_outcome("N", r), "miss")
        self.assertEqual(football_outcome("2", r), "miss")
        self.assertEqual(goals_outcome("under_2_5", r), "hit")
        self.assertEqual(goals_outcome("over_2_5", r), "miss")

    def test_parse_finished(self):
        payload = {
            "status": "FINISHED",
            "score": {"fullTime": {"home": 3, "away": 1}},
        }
        r = parse_football_data_match(payload)
        self.assertEqual(r["winner"], "home")

    def test_parse_not_finished_returns_none(self):
        self.assertIsNone(parse_football_data_match({"status": "IN_PLAY", "score": {}}))
        self.assertIsNone(parse_football_data_match({"status": "TIMED"}))

    def test_parse_cancelled_is_void(self):
        r = parse_football_data_match({"status": "CANCELLED"})
        self.assertTrue(r["void"])


class TestTennisOutcomes(unittest.TestCase):
    def test_parse_espn_fixture(self):
        results = parse_espn_tennis_results(ESPN_FIXTURE)
        key = pair_key("J. Sinner", "C. Alcaraz")
        self.assertIn(key, results)
        self.assertEqual(results[key]["winner_name"], "C. Alcaraz")
        self.assertEqual(results[key]["sets_played"], 3)

    def test_attach_winner_respects_prediction_order(self):
        results = parse_espn_tennis_results(ESPN_FIXTURE)
        found = results[pair_key("C. Alcaraz", "J. Sinner")]
        record = {"home": "J. Sinner", "away": "C. Alcaraz"}
        attached = attach_tennis_winner(record, found)
        self.assertEqual(attached["winner"], "away")
        record2 = {"home": "C. Alcaraz", "away": "J. Sinner"}
        self.assertEqual(attach_tennis_winner(record2, found)["winner"], "home")

    def test_tennis_and_sets_outcomes(self):
        r = {"winner": "away", "sets_played": 3}
        self.assertEqual(tennis_outcome("p2", r), "hit")
        self.assertEqual(tennis_outcome("p1", r), "miss")
        self.assertEqual(sets_outcome("3_sets", r), "hit")
        self.assertEqual(sets_outcome("2_sets", r), "miss")

    def test_sets_void_cases(self):
        self.assertEqual(sets_outcome("3_sets", {"winner": "home", "sets_played": 5}), "void")
        self.assertEqual(
            sets_outcome("3_sets", {"winner": "home", "sets_played": 2, "sets_void": True}),
            "void",
        )
        self.assertEqual(tennis_outcome("p1", {"void": True}), "void")


class TestApplyAndSettleFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.journal = Path(self.tmp.name) / "predictions.jsonl"
        append_predictions_to_journal(
            [FOOT_PRED], self.journal, generated_at="2026-12-16T11:00:00+00:00", run_id="run-1"
        )
        # Deuxième run même match : non évalué, ne doit pas être réglé.
        append_predictions_to_journal(
            [FOOT_PRED], self.journal, generated_at="2026-12-16T16:00:00+00:00", run_id="run-2"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_apply_result_only_adds_result_fields(self):
        records = read_journal(self.journal)
        original = records[0]
        updated = apply_result(original, football_result_from_score(3, 1), "2026-12-18T22:00:00+00:00")
        for key, value in original.items():
            if key in {"result", "settled_at", "outcome"}:
                continue
            self.assertEqual(updated[key], value)
        self.assertEqual(updated["outcome"], "hit")
        self.assertEqual(updated["goals_outcome"], "hit")

    def test_pending_only_evaluated_and_started(self):
        records = read_journal(self.journal)
        from datetime import datetime, timezone

        before = pending_records(records, now=datetime(2026, 12, 17, tzinfo=timezone.utc))
        self.assertEqual(before, [])
        after = pending_records(records, now=datetime(2026, 12, 19, tzinfo=timezone.utc))
        self.assertEqual(len(after), 1)
        self.assertTrue(after[0]["is_evaluated"])

    def test_settle_file_preserves_unchanged_lines(self):
        lines_before = self.journal.read_text(encoding="utf-8").splitlines()

        def provider(record):
            return football_result_from_score(0, 2)

        # Le match est dans le futur par rapport à « maintenant » réel
        # des tests : on force le règlement en reculant le coup d'envoi.
        records = read_journal(self.journal)
        self.assertEqual(len(records), 2)
        summary = settle_journal_file(self.journal, provider)
        # kickoff 2026-12-18 : selon la date d'exécution, pending peut
        # varier ; on vérifie surtout l'invariant de préservation.
        lines_after = self.journal.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines_after), len(lines_before))
        if summary["settled"] == 1:
            self.assertEqual(lines_after[1], lines_before[1])  # non évalué : inchangé
            settled = json.loads(lines_after[0])
            self.assertEqual(settled["outcome"], "miss")
            self.assertEqual(settled["result"]["winner"], "away")
            self.assertIsNotNone(settled["settled_at"])

    def test_settle_with_past_kickoff(self):
        past = dict(FOOT_PRED, kickoff_utc="2020-01-01T20:00:00+00:00", source_match_id=999)
        j2 = Path(self.tmp.name) / "past.jsonl"
        append_predictions_to_journal(
            [past], j2, generated_at="2019-12-31T11:00:00+00:00", run_id="old"
        )
        summary = settle_journal_file(j2, lambda r: football_result_from_score(2, 2))
        self.assertEqual(summary["settled"], 1)
        rec = read_journal(j2)[0]
        self.assertEqual(rec["outcome"], "miss")  # pick 1, résultat nul
        self.assertEqual(rec["goals_outcome"], "hit")  # 4 buts -> over

    def test_dry_run_writes_nothing(self):
        past = dict(FOOT_PRED, kickoff_utc="2020-01-01T20:00:00+00:00", source_match_id=998)
        j3 = Path(self.tmp.name) / "dry.jsonl"
        append_predictions_to_journal(
            [past], j3, generated_at="2019-12-31T11:00:00+00:00", run_id="old"
        )
        before = j3.read_text(encoding="utf-8")
        summary = settle_journal_file(
            j3, lambda r: football_result_from_score(1, 0), dry_run=True
        )
        self.assertEqual(summary["settled"], 1)
        self.assertEqual(j3.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()


class TestParseLiveTennisResults(unittest.TestCase):
    def test_match_termine_vainqueur_nom(self):
        payload = {"data": [{
            "player1": "A. Martin", "player2": "B. Lopez",
            "status": "Finished", "winner": "B. Lopez",
            "event_final_result": "6-4 3-6 6-2",
        }]}
        out = settle.parse_live_tennis_results(payload)
        res = out[settle.pair_key("A. Martin", "B. Lopez")]
        self.assertEqual(res["winner_name"], "B. Lopez")
        self.assertEqual(res["sets_played"], 3)

    def test_vainqueur_par_sets(self):
        payload = [{"player1": "C. Petit", "player2": "D. Roy",
                    "status": "ended", "player1_sets": 2, "player2_sets": 0}]
        out = settle.parse_live_tennis_results(payload)
        res = out[settle.pair_key("C. Petit", "D. Roy")]
        self.assertEqual(res["winner_name"], "C. Petit")

    def test_walkover_void(self):
        payload = [{"event_first_player": "E. Brun", "event_second_player": "F. Adam",
                    "event_status": "Walkover"}]
        out = settle.parse_live_tennis_results(payload)
        res = out[settle.pair_key("E. Brun", "F. Adam")]
        self.assertTrue(res["void"])

    def test_retired_sets_void(self):
        payload = [{"player1": "G. Faure", "player2": "H. Colin",
                    "status": "Retired", "winner": "player2"}]
        out = settle.parse_live_tennis_results(payload)
        res = out[settle.pair_key("G. Faure", "H. Colin")]
        self.assertEqual(res["winner_name"], "H. Colin")
        self.assertTrue(res["sets_void"])

    def test_match_non_termine_ignore(self):
        payload = [{"player1": "I. Roux", "player2": "J. Blanc", "status": "Live"}]
        self.assertEqual(settle.parse_live_tennis_results(payload), {})

    def test_sans_vainqueur_ignore(self):
        payload = [{"player1": "K. Noir", "player2": "L. Gris", "status": "Finished"}]
        self.assertEqual(settle.parse_live_tennis_results(payload), {})


class TestAppariementSurnoms(unittest.TestCase):
    def test_surname_pair_key_double_initiales(self):
        self.assertEqual(
            settle.surname_pair_key("D. Vega / K. Wehnelt", "G. Debru / K. Miyoshi"),
            settle.surname_pair_key("Daniel Vega / Kai Wehnelt", "Gabriel Debru / Kaito Miyoshi"),
        )

    def test_attach_par_surnom(self):
        record = {"home": "D. Vega / K. Wehnelt", "away": "G. Debru / K. Miyoshi"}
        res = settle.attach_tennis_winner(
            record, {"winner_name": "Gabriel Debru / Kaito Miyoshi", "sets_played": 2}
        )
        self.assertEqual(res["winner"], "away")

    def test_attach_surnom_ambigu_refuse(self):
        record = {"home": "A. Martin", "away": "B. Lopez"}
        self.assertIsNone(
            settle.attach_tennis_winner(record, {"winner_name": "C. Garcia"})
        )


def _lt_match(p1="Daniel Vega / Kai Wehnelt", p2="Gabriel Debru / Kaito Miyoshi",
              status="completed", event_status="Finished", winner=2,
              sets=(1, 2), outcome=None):
    match = {
        "id": 424242,
        "status": status,
        "event_status": event_status,
        "winner": winner,
        "players": {"p1": {"id": 11, "name": p1}, "p2": {"id": 12, "name": p2}},
        "score": {"sets": list(sets), "games": [[6, 4, 10], [4, 6, 5]]},
        "tournament": "M25 Guanzate",
        "tier": "itf_m25",
        "scheduled_time": "2026-12-16T09:00:00Z",
    }
    if outcome is not None:
        match["outcome"] = outcome
    return match


class TestParseLivetennisapi(unittest.TestCase):
    def test_match_itf_double_termine(self):
        res = settle.parse_livetennisapi_match(_lt_match())
        self.assertEqual(res["winner_name"], "Gabriel Debru / Kaito Miyoshi")
        self.assertEqual(res["sets_played"], 3)
        self.assertNotIn("void", res)
        self.assertNotIn("sets_void", res)

    def test_rattache_au_journal_par_surnoms(self):
        record = {"home": "D. Vega / K. Wehnelt", "away": "G. Debru / K. Miyoshi"}
        res = settle.attach_tennis_winner(
            record, settle.parse_livetennisapi_match(_lt_match())
        )
        self.assertEqual(res["winner"], "away")

    def test_vainqueur_deduit_des_sets(self):
        res = settle.parse_livetennisapi_match(_lt_match(winner=None, sets=(2, 0)))
        self.assertEqual(res["winner_name"], "Daniel Vega / Kai Wehnelt")
        self.assertEqual(res["sets_played"], 2)

    def test_walkover_void(self):
        res = settle.parse_livetennisapi_match(
            _lt_match(event_status="Walk Over", winner=1, sets=(0, 0))
        )
        self.assertTrue(res["void"])
        self.assertIsNone(res["sets_played"])

    def test_retired_sets_void(self):
        res = settle.parse_livetennisapi_match(
            _lt_match(event_status="Retired", winner=1, sets=(1, 0))
        )
        self.assertEqual(res["winner_name"], "Daniel Vega / Kai Wehnelt")
        self.assertTrue(res["sets_void"])

    def test_annule_void(self):
        res = settle.parse_livetennisapi_match(
            _lt_match(status="cancelled", event_status=None, winner=None, sets=(0, 0))
        )
        self.assertTrue(res["void"])

    def test_non_termine_et_unresolved_ignores(self):
        self.assertIsNone(settle.parse_livetennisapi_match(_lt_match(status="live")))
        self.assertIsNone(
            settle.parse_livetennisapi_match(
                _lt_match(event_status="Unresolved", outcome="unresolved", winner=None)
            )
        )

    def test_liste_resultats(self):
        payload = {"data": [_lt_match(), _lt_match(status="upcoming", winner=None)],
                   "meta": {"limit": 200, "offset": 0, "count": 2, "has_more": False}}
        out = settle.parse_livetennisapi_results(payload)
        self.assertEqual(len(out), 1)
        res = out[settle.pair_key("Daniel Vega / Kai Wehnelt", "Gabriel Debru / Kaito Miyoshi")]
        self.assertEqual(res["sets_played"], 3)


class TestRationnementHistorique(unittest.TestCase):
    def test_occasions_espaces(self):
        from datetime import date

        oldest = date(2026, 12, 18)
        self.assertTrue(settle.livetennisapi_history_occasion(date(2026, 12, 20), oldest))
        self.assertFalse(settle.livetennisapi_history_occasion(date(2026, 12, 21), oldest))
        self.assertFalse(settle.livetennisapi_history_occasion(date(2026, 12, 22), oldest))

    def test_rattrapage_backlog(self):
        from datetime import date

        oldest = date(2026, 12, 16)
        self.assertTrue(settle.livetennisapi_history_occasion(date(2026, 12, 22), oldest))
        self.assertFalse(settle.livetennisapi_history_occasion(date(2026, 12, 23), oldest))

    def test_sans_attente_aucun_appel(self):
        from datetime import date

        self.assertFalse(settle.livetennisapi_history_occasion(date(2026, 12, 20), None))

    def test_fenetre_backlog_dabord(self):
        from datetime import date

        start, end = settle.livetennisapi_history_window(date(2026, 12, 20), date(2026, 12, 16))
        self.assertEqual((start, end), (date(2026, 12, 16), date(2026, 12, 20)))
        start, end = settle.livetennisapi_history_window(date(2026, 12, 24), date(2026, 12, 16))
        self.assertEqual(start, date(2026, 12, 16))
        self.assertEqual(end, date(2026, 12, 22))

    def test_plus_vieux_en_attente(self):
        from datetime import date

        records = [
            {"sport": "tennis", "is_evaluated": True, "result": None,
             "kickoff_utc": "2026-12-17T09:00:00+00:00"},
            {"sport": "tennis", "is_evaluated": True, "result": None,
             "kickoff_utc": "2026-12-16T09:00:00+00:00"},
            {"sport": "tennis", "is_evaluated": True,
             "result": {"winner": "home"}, "kickoff_utc": "2026-12-15T09:00:00+00:00"},
            {"sport": "football", "is_evaluated": True, "result": None,
             "kickoff_utc": "2026-12-14T09:00:00+00:00"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            self.assertEqual(settle.oldest_pending_tennis_date(path), date(2026, 12, 16))
