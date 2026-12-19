"""Métriques de mesure BMED (PR 1) : le modèle est jugé sur ses probabilités.

Lit ``history/predictions.jsonl``, ne garde que les pronostics
``is_evaluated=true`` et réglés (``result`` non nul), puis calcule,
par sport / marché / ``data_quality`` :

- taux de réussite du pick, avec intervalle de Wilson à 95 % ;
- Brier score et log loss sur les probabilités (critère principal) ;
- calibration par tranches de 10 points de probabilité ;
- étalons simples : « toujours domicile » (foot), « toujours le
  mieux classé » (tennis, via l'Elo issu du rang), et la
  climatologie (fréquences de base de l'échantillon).

Critères de décision (revue du 2026-12-15, fixés avant les résultats) :
minimum 200 pronostics réglés par sport et par marché avant tout
verdict ; un progrès est retenu si le Brier baisse d'au moins 0,01
avec un intervalle de confiance excluant 0. Le taux de réussite seul
ne décide jamais.

Bibliothèque standard uniquement. Usage :

    python metrics.py                      # résumé texte
    python metrics.py --json rapport.json  # + rapport JSON
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from journal import DEFAULT_JOURNAL_PATH, read_journal

EPS = 1e-15
Z_95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Mathématiques de base (testées unitairement)
# ---------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Intervalle de Wilson pour une proportion. (0, 1) si n = 0."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def brier_binary(prob_event: float, happened: bool) -> float:
    """Brier binaire : (p - y)^2, entre 0 (parfait) et 1."""
    y = 1.0 if happened else 0.0
    return (float(prob_event) - y) ** 2


def brier_multiclass(probs: list[float], actual_index: int) -> float:
    """Brier multiclasse : somme_k (p_k - y_k)^2, entre 0 et 2."""
    total = 0.0
    for i, p in enumerate(probs):
        y = 1.0 if i == actual_index else 0.0
        total += (float(p) - y) ** 2
    return total


def log_loss(prob_actual: float) -> float:
    """Log loss : -ln(p du résultat réel), bornée pour éviter l'infini."""
    p = min(max(float(prob_actual), EPS), 1.0)
    return -math.log(p)


def calibration_buckets(
    pairs: list[tuple[float, bool]],
    bucket_width: float = 0.10,
) -> list[dict[str, Any]]:
    """Calibration par tranches : probabilité annoncée vs fréquence réelle."""
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for prob, happened in pairs:
        p = min(max(float(prob), 0.0), 1.0)
        idx = min(int(p / bucket_width), int(1.0 / bucket_width) - 1)
        buckets.setdefault(idx, []).append((p, happened))
    out: list[dict[str, Any]] = []
    for idx in sorted(buckets):
        items = buckets[idx]
        n = len(items)
        mean_pred = sum(p for p, _ in items) / n
        observed = sum(1 for _, h in items if h) / n
        out.append(
            {
                "bucket": f"{idx * bucket_width:.1f}-{(idx + 1) * bucket_width:.1f}",
                "n": n,
                "mean_predicted": round(mean_pred, 4),
                "observed_frequency": round(observed, 4),
                "gap": round(observed - mean_pred, 4),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Extraction des marchés depuis un enregistrement réglé
# ---------------------------------------------------------------------------

def settled_evaluated(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        r
        for r in records
        if r.get("is_evaluated") and isinstance(r.get("result"), dict) and r.get("outcome") in {"hit", "miss"}
    ]


def _football_winner_index(result: dict[str, Any]) -> int | None:
    winner = str(result.get("winner") or "")
    return {"home": 0, "draw": 1, "away": 2}.get(winner)


def _market_observations(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Transforme un enregistrement réglé en observations par marché.

    Chaque observation : {market, pick_hit, brier, log_loss,
    calib_pair (prob, happened), baseline_hit, baseline_brier,
    baseline_log_loss}. Les marchés sans résultat exploitable
    (ex. sets en best-of-5) sont simplement absents.
    """
    obs: list[dict[str, Any]] = []
    result = record.get("result") or {}
    probs = record.get("probs") or {}
    sport = str(record.get("sport") or "")

    if sport == "football":
        idx = _football_winner_index(result)
        p = [probs.get("home"), probs.get("draw"), probs.get("away")]
        if idx is not None and all(isinstance(x, (int, float)) for x in p):
            pick = str(record.get("pick") or "")
            pick_idx = {"1": 0, "N": 1, "2": 2}.get(pick)
            winner_obs: dict[str, Any] = {
                "market": "1N2",
                "pick_hit": (pick_idx == idx) if pick_idx is not None else None,
                "brier": brier_multiclass([float(x) for x in p], idx),
                "log_loss": log_loss(float(p[idx])),
                "calib_pair": (
                    float(record["pick_prob"]),
                    pick_idx == idx,
                )
                if isinstance(record.get("pick_prob"), (int, float)) and pick_idx is not None
                else None,
                # Étalon « toujours domicile » : pick = 1, probas one-hot.
                "baseline_hit": idx == 0,
                "baseline_brier": brier_multiclass([1.0, 0.0, 0.0], idx),
                "baseline_log_loss": log_loss(1.0 if idx == 0 else EPS),
            }
            # Shadow nul recalibré : noté sur le même match réglé,
            # comparé au Brier v1 du même sous-ensemble dans le résumé.
            shadow = record.get("shadow_foot") or {}
            sp = [shadow.get("home"), shadow.get("draw"), shadow.get("away")]
            if shadow.get("available") and all(
                isinstance(x, (int, float)) for x in sp
            ):
                shadow_pick_idx = {"1": 0, "N": 1, "2": 2}.get(
                    str(shadow.get("pick") or "")
                )
                winner_obs["shadow_foot_brier"] = brier_multiclass(
                    [float(x) for x in sp], idx
                )
                winner_obs["shadow_foot_log_loss"] = log_loss(float(sp[idx]))
                winner_obs["shadow_foot_hit"] = (
                    shadow_pick_idx == idx if shadow_pick_idx is not None else None
                )
                winner_obs["shadow_foot_draw_pair"] = (float(sp[1]), idx == 1)
                winner_obs["v1_draw_pair"] = (float(p[1]), idx == 1)
            obs.append(winner_obs)
        over = result.get("over_2_5")
        p_over = probs.get("over_2_5")
        if isinstance(over, bool) and isinstance(p_over, (int, float)):
            goals_pick = str(record.get("goals_pick") or "")
            pick_hit = None
            if goals_pick == "over_2_5":
                pick_hit = over
            elif goals_pick == "under_2_5":
                pick_hit = not over
            obs.append(
                {
                    "market": "over_2_5",
                    "pick_hit": pick_hit,
                    "brier": brier_binary(float(p_over), over),
                    "log_loss": log_loss(float(p_over) if over else 1.0 - float(p_over)),
                    "calib_pair": (float(p_over), over),
                    # Étalon : toujours « Plus de 2,5 buts », proba 1.
                    "baseline_hit": over,
                    "baseline_brier": brier_binary(1.0, over),
                    "baseline_log_loss": log_loss(1.0 if over else EPS),
                }
            )

    elif sport == "tennis":
        winner_side = str(result.get("winner") or "")  # "home" (p1) ou "away" (p2)
        p1 = probs.get("p1")
        if winner_side in {"home", "away"} and isinstance(p1, (int, float)):
            p1_won = winner_side == "home"
            pick = str(record.get("pick") or "")
            pick_hit = None
            if pick == "p1":
                pick_hit = p1_won
            elif pick == "p2":
                pick_hit = not p1_won
            inputs = record.get("inputs") or {}
            elo1, elo2 = inputs.get("elo_p1"), inputs.get("elo_p2")
            # Étalon « toujours le mieux classé » : Elo le plus haut
            # (l'Elo v1 est dérivé du rang). Égalité ou Elo absent -> joueur 1.
            baseline_picks_p1 = not (
                isinstance(elo1, (int, float))
                and isinstance(elo2, (int, float))
                and elo2 > elo1
            )
            baseline_hit = p1_won if baseline_picks_p1 else not p1_won
            baseline_p1_prob = 1.0 if baseline_picks_p1 else 0.0
            winner_obs = {
                "market": "tennis_winner",
                "pick_hit": pick_hit,
                "brier": brier_binary(float(p1), p1_won),
                "log_loss": log_loss(float(p1) if p1_won else 1.0 - float(p1)),
                "calib_pair": (float(p1), p1_won),
                "baseline_hit": baseline_hit,
                "baseline_brier": brier_binary(baseline_p1_prob, p1_won),
                "baseline_log_loss": log_loss(1.0 if baseline_hit else EPS),
            }
            # Shadow v2 (classements réels) : noté sur le même match réglé,
            # comparé au Brier v1 du même sous-ensemble dans le résumé.
            shadow = record.get("shadow") or {}
            shadow_p1 = shadow.get("prob_p1")
            if shadow.get("available") and isinstance(shadow_p1, (int, float)):
                shadow_pick = str(shadow.get("pick") or "")
                winner_obs["shadow_brier"] = brier_binary(float(shadow_p1), p1_won)
                winner_obs["shadow_log_loss"] = log_loss(
                    float(shadow_p1) if p1_won else 1.0 - float(shadow_p1)
                )
                winner_obs["shadow_hit"] = (
                    p1_won if shadow_pick == "p1" else (not p1_won if shadow_pick == "p2" else None)
                )
            obs.append(winner_obs)
        sets_played = result.get("sets_played")
        sets_pick = str(record.get("sets_pick") or "")
        sets_pick_prob = record.get("sets_pick_prob")
        if sets_played in (2, 3) and sets_pick in {"2_sets", "3_sets"} and isinstance(
            sets_pick_prob, (int, float)
        ):
            three_sets = sets_played == 3
            p_three = float(sets_pick_prob) if sets_pick == "3_sets" else 1.0 - float(sets_pick_prob)
            obs.append(
                {
                    "market": "tennis_sets",
                    "pick_hit": three_sets if sets_pick == "3_sets" else not three_sets,
                    "brier": brier_binary(p_three, three_sets),
                    "log_loss": log_loss(p_three if three_sets else 1.0 - p_three),
                    "calib_pair": (p_three, three_sets),
                    # Étalon : toujours « 3 sets ».
                    "baseline_hit": three_sets,
                    "baseline_brier": brier_binary(1.0, three_sets),
                    "baseline_log_loss": log_loss(1.0 if three_sets else EPS),
                }
            )

    return obs


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------

def _summarize_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(observations)
    if n == 0:
        return {"n": 0}
    hits = [o for o in observations if o.get("pick_hit") is True]
    pick_n = sum(1 for o in observations if o.get("pick_hit") is not None)
    baseline_hits = sum(1 for o in observations if o.get("baseline_hit") is True)
    calib_pairs = [o["calib_pair"] for o in observations if o.get("calib_pair") is not None]
    lo, hi = wilson_interval(len(hits), pick_n) if pick_n else (0.0, 1.0)
    summary = {
        "n": n,
        "pick_n": pick_n,
        "hit_rate": round(len(hits) / pick_n, 4) if pick_n else None,
        "hit_rate_wilson95": [round(lo, 4), round(hi, 4)] if pick_n else None,
        "brier": round(sum(o["brier"] for o in observations) / n, 4),
        "log_loss": round(sum(o["log_loss"] for o in observations) / n, 4),
        "baseline_hit_rate": round(baseline_hits / n, 4),
        "baseline_brier": round(sum(o["baseline_brier"] for o in observations) / n, 4),
        "baseline_log_loss": round(sum(o["baseline_log_loss"] for o in observations) / n, 4),
        "calibration": calibration_buckets(calib_pairs),
    }
    shadow_obs = [o for o in observations if o.get("shadow_brier") is not None]
    if shadow_obs:
        sn = len(shadow_obs)
        shadow_hits = sum(1 for o in shadow_obs if o.get("shadow_hit") is True)
        shadow_brier = sum(o["shadow_brier"] for o in shadow_obs) / sn
        v1_brier_same = sum(o["brier"] for o in shadow_obs) / sn
        summary["shadow"] = {
            "n": sn,
            "hit_rate": round(shadow_hits / sn, 4),
            "brier": round(shadow_brier, 4),
            "log_loss": round(sum(o["shadow_log_loss"] for o in shadow_obs) / sn, 4),
            "v1_brier_same_subset": round(v1_brier_same, 4),
            # Positif = le shadow est meilleur que la v1 sur ces matchs.
            "brier_improvement_vs_v1": round(v1_brier_same - shadow_brier, 4),
        }
    shadow_foot_obs = [
        o for o in observations if o.get("shadow_foot_brier") is not None
    ]
    if shadow_foot_obs:
        sn = len(shadow_foot_obs)
        sf_brier = sum(o["shadow_foot_brier"] for o in shadow_foot_obs) / sn
        v1_brier_same = sum(o["brier"] for o in shadow_foot_obs) / sn
        improvement = v1_brier_same - sf_brier
        sf_hits = sum(1 for o in shadow_foot_obs if o.get("shadow_foot_hit") is True)
        sf_pick_n = sum(
            1 for o in shadow_foot_obs if o.get("shadow_foot_hit") is not None
        )
        draw_pairs = [
            o["shadow_foot_draw_pair"]
            for o in shadow_foot_obs
            if o.get("shadow_foot_draw_pair") is not None
        ]
        v1_draw_pairs = [
            o["v1_draw_pair"] for o in shadow_foot_obs if o.get("v1_draw_pair")
        ]
        summary["shadow_foot"] = {
            "n": sn,
            "hit_rate": round(sf_hits / sf_pick_n, 4) if sf_pick_n else None,
            "brier": round(sf_brier, 4),
            "log_loss": round(
                sum(o["shadow_foot_log_loss"] for o in shadow_foot_obs) / sn, 4
            ),
            "v1_brier_same_subset": round(v1_brier_same, 4),
            # Positif = le shadow est meilleur que la v1 sur ces matchs.
            "brier_improvement_vs_v1": round(improvement, 4),
            "draw_announced_avg": round(
                sum(x for x, _ in draw_pairs) / len(draw_pairs), 4
            )
            if draw_pairs
            else None,
            "draw_real_rate": round(
                sum(1 for _, happened in draw_pairs if happened) / len(draw_pairs), 4
            )
            if draw_pairs
            else None,
            "v1_draw_announced_avg": round(
                sum(x for x, _ in v1_draw_pairs) / len(v1_draw_pairs), 4
            )
            if v1_draw_pairs
            else None,
            # Critère d'activation pré-enregistré : ≥ 200 réglés couverts
            # et Brier meilleur que v1 d'au moins 0,01.
            "activation_criterion_met": bool(sn >= 200 and improvement >= 0.01),
        }
    return summary


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les métriques par sport / marché / data_quality (+ total)."""
    usable = settled_evaluated(records)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in usable:
        sport = str(record.get("sport") or "unknown")
        quality = str(record.get("data_quality") or "unknown")
        for obs in _market_observations(record):
            groups.setdefault((sport, obs["market"], quality), []).append(obs)
            groups.setdefault((sport, obs["market"], "ALL"), []).append(obs)

    by_group: dict[str, Any] = {}
    for (sport, market, quality), observations in sorted(groups.items()):
        by_group.setdefault(sport, {}).setdefault(market, {})[quality] = _summarize_observations(
            observations
        )

    return {
        "records_total": len(records),
        "records_evaluated_settled": len(usable),
        "groups": by_group,
        "decision_criteria": {
            "min_settled_per_sport_market": 200,
            "primary_metric": "brier",
            "min_brier_improvement": 0.01,
            "note": "Aucun verdict avant 200 pronostics réglés par sport et par marché.",
        },
    }


def compact_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Résumé compact des métriques pour l'affichage brainbot.

    Agrège les observations des marchés « winner » (le marché principal
    de chaque sport) : nombre réglé, taux de réussite, Brier moyen, et
    le comparatif shadow tennis vs v1 sur le même sous-ensemble.
    """
    usable = settled_evaluated(records)
    hits = sum(1 for r in usable if r.get("outcome") == "hit")
    winner_obs: list[dict[str, Any]] = []
    for record in usable:
        for obs in _market_observations(record):
            if obs.get("market") in {"1N2", "tennis_winner"}:
                winner_obs.append(obs)
    summary: dict[str, Any] = {
        "settled": len(usable),
        "hits": hits,
        "hit_rate": round(hits / len(usable), 4) if usable else None,
        "brier": (
            round(sum(o["brier"] for o in winner_obs) / len(winner_obs), 4)
            if winner_obs
            else None
        ),
        "shadow": None,
    }
    shadow_obs = [o for o in winner_obs if o.get("shadow_brier") is not None]
    if shadow_obs:
        sn = len(shadow_obs)
        shadow_brier = sum(o["shadow_brier"] for o in shadow_obs) / sn
        v1_brier = sum(o["brier"] for o in shadow_obs) / sn
        summary["shadow"] = {
            "n": sn,
            "target": 200,
            "brier": round(shadow_brier, 4),
            "v1_brier_same_subset": round(v1_brier, 4),
            "brier_improvement_vs_v1": round(v1_brier - shadow_brier, 4),
        }
    return summary


def format_summary(metrics: dict[str, Any]) -> str:
    """Résumé texte lisible sur téléphone."""
    lines: list[str] = []
    lines.append(
        f"BMED — mesure : {metrics.get('records_evaluated_settled', 0)} pronostic(s) "
        f"évalué(s) et réglé(s) sur {metrics.get('records_total', 0)} au journal."
    )
    groups = metrics.get("groups") or {}
    if not groups:
        lines.append("Aucun pronostic réglé pour l'instant : les métriques apparaîtront après les premiers règlements.")
        return "\n".join(lines)
    for sport in sorted(groups):
        for market in sorted(groups[sport]):
            for quality in sorted(groups[sport][market]):
                s = groups[sport][market][quality]
                if not s.get("n"):
                    continue
                hr = s.get("hit_rate")
                wilson = s.get("hit_rate_wilson95") or [0, 0]
                hr_txt = (
                    f"{hr * 100:.0f}% [IC95 {wilson[0] * 100:.0f}-{wilson[1] * 100:.0f}%]"
                    if hr is not None
                    else "n/a"
                )
                lines.append(
                    f"{sport} · {market} · {quality} : n={s['n']}, "
                    f"réussite {hr_txt}, Brier {s['brier']:.3f} "
                    f"(étalon {s['baseline_brier']:.3f}), "
                    f"log loss {s['log_loss']:.3f}, "
                    f"étalon réussite {s['baseline_hit_rate'] * 100:.0f}%"
                )
                if s["n"] < 200:
                    lines.append("  -> échantillon < 200 : pas encore de verdict, on continue de mesurer.")
                shadow = s.get("shadow")
                if shadow:
                    lines.append(
                        f"  shadow v2 (classements) : n={shadow['n']}, "
                        f"réussite {shadow['hit_rate'] * 100:.0f}%, "
                        f"Brier {shadow['brier']:.3f} contre v1 {shadow['v1_brier_same_subset']:.3f} "
                        f"(écart {shadow['brier_improvement_vs_v1']:+.3f}, positif = shadow meilleur)"
                    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Métriques BMED depuis le journal")
    parser.add_argument("--journal", default=str(DEFAULT_JOURNAL_PATH))
    parser.add_argument("--json", default="", help="Chemin optionnel du rapport JSON")
    args = parser.parse_args()

    records = read_journal(args.journal)
    metrics = compute_metrics(records)
    print(format_summary(metrics))
    if args.json:
        Path(args.json).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Rapport JSON écrit : {args.json}")


if __name__ == "__main__":
    main()
