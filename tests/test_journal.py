import json
import tempfile
import unittest
from pathlib import Path

from journal import (
    append_predictions_to_journal,
    build_journal_record,
    football_match_id,
    is_before_kickoff,
    read_journal,
    tennis_match_id,
)

FOOT_PRED = {
    "sport": "football",
    "competition": "Bundesliga",
    "home": "Bayern",
    "away": "Bremen",
    "match": "Bayern vs Bremen",
    "status": "TIMED",
    "kickoff_utc": "2026-12-18T19:30:00+00:00",
    "start_time": "2026-12-18T19:30:00+00:00",
    "prediction": "1 (Bayern)",
    "reliability": 58.3,
    "data_quality": "standings_stats",
    "goals_prediction": "Plus de 2.5 buts",
    "goals_reliability": 75.1,
    "source_match_id": 12345,
    "details": {
        "home_win": 52.3,
        "draw": 23.7,
        "away_win": 24.0,
        "xg_home": 2.37,
        "xg_away": 1.58,
        "over_2_5": 75.1,
        "under_2_5": 24.9,
    },
}

TENNIS_PRED = {
    "sport": "tennis",
    "competition": "ATP · Test Open",
    "player1": "J. Sinner",
    "player2": "C. Alcaraz",
    "match": "J. Sinner vs C. Alcaraz",
    "kickoff_utc": "2026-12-18T14:00:00+00:00",
    "start_time": "2026-12-18T14:00:00+00:00",
    "prediction": "Victoire C. Alcaraz",
    "reliability": 55.0,
    "data_quality": "rank_elo",
    "sets_prediction": "3 sets",
    "sets_reliability": 54.0,
    "source": "espn-atp",
    "details": {"elo_p1": 1740, "elo_p2": 1760, "prob_p1": 47.1, "prob_p2": 52.9},
}

GEN = "2026-12-16T11:00:00+00:00"


class TestMatchIds(unittest.TestCase):
    def test_football_id_from_source(self):
        self.assertEqual(football_match_id(source_match_id=12345), "football-data:12345")

    def test_football_id_fallback_is_deterministic(self):
        a = football_match_id(competition="Ligue 1", home="PSG", away="Lyon", kickoff_utc="2026-12-20T20:00:00+00:00")
        b = football_match_id(competition="Ligue 1", home="PSG", away="Lyon", kickoff_utc="2026-12-20T21:00:00+00:00")
        self.assertEqual(a, b)

    def test_tennis_id_stable_when_players_swapped(self):
        a = tennis_match_id("espn-atp", "J. Sinner", "C. Alcaraz", "2026-12-18T14:00:00+00:00", "Test Open")
        b = tennis_match_id("espn-atp", "C. Alcaraz", "J. Sinner", "2026-12-18T15:00:00+00:00", "Test Open")
        self.assertEqual(a, b)

    def test_tennis_id_normalizes_accents_and_case(self):
        a = tennis_match_id("espn-atp", "Gaël Monfils", "x y", "2026-12-18T14:00:00+00:00", "T")
        b = tennis_match_id("ESPN-ATP", "gael monfils", "X Y", "2026-12-18T14:00:00+00:00", "t")
        self.assertEqual(a, b)


class TestBuildRecord(unittest.TestCase):
    def test_football_record_fields(self):
        rec = build_journal_record(FOOT_PRED, generated_at=GEN, run_id="run-1", is_evaluated=True, prediction_id="p1")
        self.assertEqual(rec["match_id"], "football-data:12345")
        self.assertEqual(rec["model_version"], "v1")
        self.assertEqual(rec["pick"], "1")
        self.assertAlmostEqual(rec["pick_prob"], 0.523)
        self.assertAlmostEqual(rec["probs"]["over_2_5"], 0.751)
        self.assertEqual(rec["goals_pick"], "over_2_5")
        self.assertIsNone(rec["odds"])
        self.assertIsNone(rec["result"])
        self.assertIsNone(rec["outcome"])
        self.assertTrue(rec["is_evaluated"])
        self.assertEqual(rec["inputs"]["xg_home"], 2.37)

    def test_tennis_record_livetennisapi_id(self):
        pred = dict(TENNIS_PRED)
        pred["livetennisapi_id"] = 424242
        rec = build_journal_record(pred, generated_at=GEN, run_id="run-1", is_evaluated=True, prediction_id="p3")
        self.assertEqual(rec["inputs"]["livetennisapi_id"], 424242)
        rec_sans = build_journal_record(TENNIS_PRED, generated_at=GEN, run_id="run-1", is_evaluated=True, prediction_id="p4")
        self.assertIsNone(rec_sans["inputs"]["livetennisapi_id"])

    def test_tennis_record_fields(self):
        rec = build_journal_record(TENNIS_PRED, generated_at=GEN, run_id="run-1", is_evaluated=True, prediction_id="p2")
        self.assertEqual(rec["home"], "J. Sinner")
        self.assertEqual(rec["away"], "C. Alcaraz")
        self.assertEqual(rec["pick"], "p2")
        self.assertAlmostEqual(rec["pick_prob"], 0.529)
        self.assertEqual(rec["sets_pick"], "3_sets")
        self.assertEqual(rec["inputs"]["elo_p2"], 1760)

    def test_draw_pick_code(self):
        pred = dict(FOOT_PRED, prediction="N (Match nul)")
        rec = build_journal_record(pred, generated_at=GEN, run_id="r", is_evaluated=False)
        self.assertEqual(rec["pick"], "N")
        self.assertAlmostEqual(rec["pick_prob"], 0.237)


class TestBeforeKickoff(unittest.TestCase):
    def test_before(self):
        self.assertTrue(is_before_kickoff("2026-12-16T11:00:00+00:00", "2026-12-18T19:30:00+00:00"))

    def test_after(self):
        self.assertFalse(is_before_kickoff("2026-12-18T20:00:00+00:00", "2026-12-18T19:30:00+00:00"))

    def test_bmed_generated_format(self):
        self.assertTrue(is_before_kickoff("2026-12-16 11:00:00 UTC", "2026-12-18T19:30:00+00:00"))

    def test_midnight_kickoff_same_day(self):
        self.assertTrue(is_before_kickoff("2026-12-18T11:00:00+00:00", "2026-12-18T00:00:00+00:00"))

    def test_missing_kickoff_is_not_evaluable(self):
        self.assertFalse(is_before_kickoff(GEN, ""))


class TestAppend(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.journal = Path(self.tmp.name) / "history" / "predictions.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_creates_and_accumulates(self):
        s1 = append_predictions_to_journal([FOOT_PRED], self.journal, generated_at=GEN, run_id="run-1")
        self.assertEqual(s1["written"], 1)
        self.assertEqual(s1["evaluated"], 1)
        s2 = append_predictions_to_journal([TENNIS_PRED], self.journal, generated_at=GEN, run_id="run-2")
        self.assertEqual(s2["written"], 1)
        records = read_journal(self.journal)
        self.assertEqual(len(records), 2)

    def test_second_run_same_match_not_evaluated(self):
        append_predictions_to_journal([FOOT_PRED], self.journal, generated_at=GEN, run_id="run-1")
        s2 = append_predictions_to_journal(
            [FOOT_PRED], self.journal, generated_at="2026-12-16T16:00:00+00:00", run_id="run-2"
        )
        self.assertEqual(s2["written"], 1)
        self.assertEqual(s2["evaluated"], 0)
        records = read_journal(self.journal)
        self.assertTrue(records[0]["is_evaluated"])
        self.assertFalse(records[1]["is_evaluated"])

    def test_prediction_after_kickoff_not_evaluated(self):
        late = dict(FOOT_PRED, kickoff_utc="2026-12-16T10:00:00+00:00")
        s = append_predictions_to_journal([late], self.journal, generated_at=GEN, run_id="run-1")
        self.assertEqual(s["evaluated"], 0)

    def test_duplicate_in_same_batch_first_wins(self):
        s = append_predictions_to_journal([FOOT_PRED, FOOT_PRED], self.journal, generated_at=GEN, run_id="run-1")
        self.assertEqual(s["written"], 2)
        self.assertEqual(s["evaluated"], 1)

    def test_journal_is_valid_jsonl(self):
        append_predictions_to_journal([FOOT_PRED, TENNIS_PRED], self.journal, generated_at=GEN, run_id="run-1")
        lines = self.journal.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            obj = json.loads(line)
            self.assertIn("prediction_id", obj)
            self.assertIn("match_id", obj)

    def test_read_missing_journal_returns_empty(self):
        self.assertEqual(read_journal(Path(self.tmp.name) / "nope.jsonl"), [])


if __name__ == "__main__":
    unittest.main()
