import math
import unittest

from metrics import (
    brier_binary,
    brier_multiclass,
    calibration_buckets,
    compute_metrics,
    format_summary,
    log_loss,
    wilson_interval,
)


def foot_record(pick="1", winner="home", over=True, quality="standings_stats", probs=None):
    return {
        "sport": "football",
        "data_quality": quality,
        "is_evaluated": True,
        "probs": probs or {"home": 0.52, "draw": 0.24, "away": 0.24, "over_2_5": 0.75, "under_2_5": 0.25},
        "pick": pick,
        "pick_prob": {"1": 0.52, "N": 0.24, "2": 0.24}[pick],
        "goals_pick": "over_2_5",
        "result": {"winner": winner, "over_2_5": over, "home_goals": 3, "away_goals": 1},
        "outcome": "hit" if {"1": "home", "N": "draw", "2": "away"}[pick] == winner else "miss",
        "inputs": {},
    }


def tennis_record(winner="away", sets=3, quality="rank_elo", elo1=1740, elo2=1760):
    return {
        "sport": "tennis",
        "data_quality": quality,
        "is_evaluated": True,
        "probs": {"p1": 0.471, "p2": 0.529},
        "pick": "p2",
        "pick_prob": 0.529,
        "sets_pick": "3_sets",
        "sets_pick_prob": 0.54,
        "result": {"winner": winner, "sets_played": sets},
        "outcome": "hit" if winner == "away" else "miss",
        "inputs": {"elo_p1": elo1, "elo_p2": elo2},
    }


class TestMath(unittest.TestCase):
    def test_wilson_known_interval(self):
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)

    def test_wilson_zero_n(self):
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_brier_binary(self):
        self.assertAlmostEqual(brier_binary(1.0, True), 0.0)
        self.assertAlmostEqual(brier_binary(0.0, True), 1.0)
        self.assertAlmostEqual(brier_binary(0.5, True), 0.25)

    def test_brier_multiclass(self):
        self.assertAlmostEqual(brier_multiclass([1.0, 0.0, 0.0], 0), 0.0)
        self.assertAlmostEqual(brier_multiclass([1.0, 0.0, 0.0], 2), 2.0)
        self.assertAlmostEqual(
            brier_multiclass([0.5, 0.25, 0.25], 0), 0.25 + 0.0625 + 0.0625
        )

    def test_log_loss(self):
        self.assertAlmostEqual(log_loss(1.0), 0.0)
        self.assertAlmostEqual(log_loss(0.5), math.log(2))
        self.assertTrue(math.isfinite(log_loss(0.0)))

    def test_calibration_buckets(self):
        pairs = [(0.55, True), (0.58, False), (0.92, True)]
        buckets = calibration_buckets(pairs)
        by_name = {b["bucket"]: b for b in buckets}
        self.assertEqual(by_name["0.5-0.6"]["n"], 2)
        self.assertAlmostEqual(by_name["0.5-0.6"]["observed_frequency"], 0.5)
        self.assertEqual(by_name["0.9-1.0"]["n"], 1)
        self.assertAlmostEqual(by_name["0.9-1.0"]["observed_frequency"], 1.0)


class TestComputeMetrics(unittest.TestCase):
    def test_empty(self):
        m = compute_metrics([])
        self.assertEqual(m["records_evaluated_settled"], 0)
        self.assertIn("Aucun pronostic réglé", format_summary(m))

    def test_football_groups_and_baselines(self):
        records = [
            foot_record(pick="1", winner="home", over=True),
            foot_record(pick="1", winner="away", over=False),
            foot_record(pick="N", winner="draw", over=False, quality="baseline_no_stats"),
        ]
        m = compute_metrics(records)
        self.assertEqual(m["records_evaluated_settled"], 3)
        g = m["groups"]["football"]["1N2"]["ALL"]
        self.assertEqual(g["n"], 3)
        self.assertAlmostEqual(g["hit_rate"], 2 / 3, places=3)
        # Étalon « toujours domicile » : 1 victoire domicile sur 3.
        self.assertAlmostEqual(g["baseline_hit_rate"], 1 / 3, places=3)
        self.assertGreater(g["baseline_brier"], g["brier"])
        over_g = m["groups"]["football"]["over_2_5"]["ALL"]
        self.assertEqual(over_g["n"], 3)
        self.assertAlmostEqual(over_g["hit_rate"], 1 / 3, places=3)
        # Séparation par data_quality.
        self.assertEqual(m["groups"]["football"]["1N2"]["standings_stats"]["n"], 2)
        self.assertEqual(m["groups"]["football"]["1N2"]["baseline_no_stats"]["n"], 1)

    def test_tennis_baseline_higher_ranked(self):
        # Elo2 > Elo1 : l'étalon choisit le joueur 2, qui gagne.
        m = compute_metrics([tennis_record(winner="away", sets=3)])
        g = m["groups"]["tennis"]["tennis_winner"]["ALL"]
        self.assertEqual(g["n"], 1)
        self.assertAlmostEqual(g["hit_rate"], 1.0)
        self.assertAlmostEqual(g["baseline_hit_rate"], 1.0)
        sets_g = m["groups"]["tennis"]["tennis_sets"]["ALL"]
        self.assertAlmostEqual(sets_g["hit_rate"], 1.0)

    def test_unsettled_and_unevaluated_excluded(self):
        unsettled = foot_record()
        unsettled["result"] = None
        unsettled["outcome"] = None
        unevaluated = foot_record()
        unevaluated["is_evaluated"] = False
        voided = foot_record()
        voided["outcome"] = "void"
        m = compute_metrics([unsettled, unevaluated, voided, foot_record()])
        self.assertEqual(m["records_total"], 4)
        self.assertEqual(m["records_evaluated_settled"], 1)

    def test_summary_mentions_sample_warning(self):
        m = compute_metrics([foot_record()])
        text = format_summary(m)
        self.assertIn("football", text)
        self.assertIn("échantillon < 200", text)


if __name__ == "__main__":
    unittest.main()
