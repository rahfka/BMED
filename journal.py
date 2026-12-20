"""Journal append-only des pronostics BMED (PR 1 — mesure).

Chaque run du bot ajoute une ligne JSON par pronostic dans
``history/predictions.jsonl``. Le journal n'est jamais écrasé :
les pronostics déjà écrits restent tels quels (seul ``settle.py``
complète ensuite les champs de résultat, de façon documentée).

Règle d'évaluation (décidée dans la revue du 2026-12-15) :
seul le **premier** pronostic émis avant le coup d'envoi pour un
``match_id`` donné compte pour les métriques (``is_evaluated=true``).
Les runs suivants pour le même match sont journalisés avec
``is_evaluated=false`` : ils restent visibles, mais ne faussent pas
les statistiques.

Ce module n'utilise que la bibliothèque standard : il est testable
sans réseau et sans dépendance.
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

MODEL_VERSION = "v1"
DEFAULT_JOURNAL_PATH = Path(__file__).resolve().parent / "history" / "predictions.jsonl"


# ---------------------------------------------------------------------------
# Petits utilitaires (dates, noms) — autonomes, sans import de bot.py
# ---------------------------------------------------------------------------

def parse_datetime(raw: Any) -> datetime | None:
    """Parse une date ISO ou le format historique BMED, en UTC.

    Formats acceptés : ISO 8601 (avec ``Z`` ou offset) et
    ``"2026-12-15 14:52:00 UTC"`` (format de ``generated_at``).
    Retourne ``None`` si la valeur est vide ou illisible.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith(" UTC"):
        try:
            return datetime.strptime(s, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_name(text: Any) -> str:
    """Normalise un nom pour les clés stables : minuscules, sans accents."""
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", no_accents.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _slug(text: Any) -> str:
    return normalize_name(text).replace(" ", "-")


def _date_part(kickoff_utc: Any) -> str:
    dt = parse_datetime(kickoff_utc)
    if dt is None:
        return "nodate"
    return dt.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Identifiants stables de match
# ---------------------------------------------------------------------------

def football_match_id(
    source_match_id: Any = None,
    competition: str = "",
    home: str = "",
    away: str = "",
    kickoff_utc: str = "",
) -> str:
    """Id stable football : l'id football-data.org quand il existe.

    Sans id source (ex. pronostics de test), repli sur une clé
    composite compétition + équipes + date, toujours déterministe.
    """
    if source_match_id is not None and str(source_match_id).strip():
        return f"football-data:{str(source_match_id).strip()}"
    return (
        f"football:{_slug(competition)}:{_slug(home)}-vs-{_slug(away)}"
        f":{_date_part(kickoff_utc)}"
    )


def tennis_match_id(
    source: str = "tennis",
    player1: str = "",
    player2: str = "",
    kickoff_utc: str = "",
    tournament: str = "",
) -> str:
    """Id stable tennis : source + joueurs normalisés + date + tournoi.

    Les joueurs sont triés dans la clé : si une source inverse
    l'ordre joueur1/joueur2 d'un run à l'autre, le match garde le
    même identifiant. L'ordre réel d'émission reste conservé dans
    les champs ``home``/``away`` de l'enregistrement.
    """
    pair = "-vs-".join(sorted([_slug(player1), _slug(player2)]))
    return (
        f"tennis:{_slug(source) or 'tennis'}:{pair}"
        f":{_date_part(kickoff_utc)}:{_slug(tournament) or 'tournoi'}"
    )


def match_id_for_prediction(pred: dict[str, Any]) -> str:
    """Retourne le match_id d'un pronostic, en le calculant si absent."""
    existing = str(pred.get("match_id") or "").strip()
    if existing:
        return existing
    sport = str(pred.get("sport") or "").strip().lower()
    kickoff = pred.get("kickoff_utc") or pred.get("start_time") or ""
    competition = str(pred.get("competition") or pred.get("tournament") or "")
    if sport == "tennis":
        return tennis_match_id(
            source=str(pred.get("source") or "tennis"),
            player1=str(pred.get("player1") or pred.get("home") or ""),
            player2=str(pred.get("player2") or pred.get("away") or ""),
            kickoff_utc=str(kickoff),
            tournament=competition,
        )
    return football_match_id(
        source_match_id=pred.get("source_match_id"),
        competition=competition,
        home=str(pred.get("home") or ""),
        away=str(pred.get("away") or ""),
        kickoff_utc=str(kickoff),
    )


# ---------------------------------------------------------------------------
# Conversion pronostic -> enregistrement de journal
# ---------------------------------------------------------------------------

def _pct_to_prob(value: Any) -> float | None:
    try:
        return round(float(value) / 100.0, 4)
    except (TypeError, ValueError):
        return None


def _football_pick_code(prediction_text: str) -> str:
    text = str(prediction_text or "").strip()
    if text.startswith("1"):
        return "1"
    if text.upper().startswith("N"):
        return "N"
    if text.startswith("2"):
        return "2"
    return text


def build_journal_record(
    pred: dict[str, Any],
    generated_at: str,
    run_id: str,
    is_evaluated: bool,
    prediction_id: str | None = None,
) -> dict[str, Any]:
    """Construit un enregistrement de journal depuis un pronostic BMED.

    Les probabilités sont converties en 0-1. Le pick principal est
    normalisé (foot : ``1``/``N``/``2`` ; tennis : ``p1``/``p2``) et
    le texte d'origine est conservé dans ``pick_raw``. Les marchés
    secondaires (buts, sets) sont stockés à côté pour que
    ``metrics.py`` puisse les noter séparément.
    """
    sport = str(pred.get("sport") or "").strip().lower() or "unknown"
    details = pred.get("details") if isinstance(pred.get("details"), dict) else {}
    kickoff = str(pred.get("kickoff_utc") or pred.get("start_time") or "")
    kickoff_dt = parse_datetime(kickoff)
    kickoff_iso = kickoff_dt.isoformat() if kickoff_dt is not None else kickoff

    record: dict[str, Any] = {
        "prediction_id": prediction_id or uuid.uuid4().hex,
        "match_id": match_id_for_prediction(pred),
        "sport": sport,
        "competition": str(pred.get("competition") or pred.get("tournament") or ""),
        "home": "",
        "away": "",
        "kickoff_utc": kickoff_iso,
        "generated_at": generated_at,
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "data_quality": str(pred.get("data_quality") or ""),
        "probs": {},
        "pick": "",
        "pick_prob": None,
        "pick_raw": str(pred.get("prediction") or ""),
        "inputs": {},
        "odds": None,
        "result": None,
        "settled_at": None,
        "outcome": None,
        "is_evaluated": bool(is_evaluated),
    }

    if sport == "football":
        home = str(pred.get("home") or "")
        away = str(pred.get("away") or "")
        probs = {
            "home": _pct_to_prob(details.get("home_win")),
            "draw": _pct_to_prob(details.get("draw")),
            "away": _pct_to_prob(details.get("away_win")),
            "over_2_5": _pct_to_prob(details.get("over_2_5")),
            "under_2_5": _pct_to_prob(details.get("under_2_5")),
        }
        pick = _football_pick_code(record["pick_raw"])
        pick_prob = {"1": probs["home"], "N": probs["draw"], "2": probs["away"]}.get(pick)
        goals_raw = str(pred.get("goals_prediction") or "")
        goals_pick = "over_2_5" if "plus" in goals_raw.lower() else (
            "under_2_5" if "moins" in goals_raw.lower() else ""
        )
        # Shadow nul recalibré (bot.recalibrate_draw_probs) : probabilités
        # déjà en 0-1, journalisées pour la mesure, sans effet sur le pick.
        shadow_raw = pred.get("shadow_foot") or {}

        def _prob01(value: Any) -> float | None:
            if isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0:
                return round(float(value), 4)
            return None

        shadow_foot = {
            "model": str(shadow_raw.get("model") or "shadow_draw_v1"),
            "available": bool(shadow_raw.get("available")),
            "home": _prob01(shadow_raw.get("home")),
            "draw": _prob01(shadow_raw.get("draw")),
            "away": _prob01(shadow_raw.get("away")),
            "pick": str(shadow_raw.get("pick") or ""),
        }
        record.update(
            {
                "home": home,
                "away": away,
                "probs": probs,
                "pick": pick,
                "pick_prob": pick_prob,
                "shadow_foot": shadow_foot,
                "goals_pick": goals_pick,
                "goals_pick_prob": probs.get(goals_pick) if goals_pick else None,
                "goals_pick_raw": goals_raw,
                "inputs": {
                    "xg_home": details.get("xg_home"),
                    "xg_away": details.get("xg_away"),
                    "reliability": pred.get("reliability"),
                    "goals_reliability": pred.get("goals_reliability"),
                    "status": pred.get("status"),
                    "source": pred.get("source") or "football-data.org",
                    "source_match_id": pred.get("source_match_id"),
                },
            }
        )
    elif sport == "tennis":
        player1 = str(pred.get("player1") or pred.get("home") or "")
        player2 = str(pred.get("player2") or pred.get("away") or "")
        probs = {
            "p1": _pct_to_prob(details.get("prob_p1")),
            "p2": _pct_to_prob(details.get("prob_p2")),
        }
        pick_raw_norm = normalize_name(record["pick_raw"])
        if normalize_name(player1) and normalize_name(player1) in pick_raw_norm:
            pick = "p1"
        elif normalize_name(player2) and normalize_name(player2) in pick_raw_norm:
            pick = "p2"
        else:
            pick = ""
        sets_raw = str(pred.get("sets_prediction") or "")
        sets_pick = "3_sets" if sets_raw.strip().startswith("3") else (
            "2_sets" if sets_raw.strip().startswith("2") else ""
        )
        shadow_raw = pred.get("shadow") or {}
        shadow = {
            "model": str(shadow_raw.get("model") or "shadow_rank_v2"),
            "available": bool(shadow_raw.get("available")),
            "rank_p1": shadow_raw.get("rank_p1"),
            "rank_p2": shadow_raw.get("rank_p2"),
            "elo_p1": shadow_raw.get("elo_p1"),
            "elo_p2": shadow_raw.get("elo_p2"),
            "prob_p1": _pct_to_prob(shadow_raw.get("prob_p1")),
            "prob_p2": _pct_to_prob(shadow_raw.get("prob_p2")),
            "pick": str(shadow_raw.get("pick") or ""),
        }
        record.update(
            {
                "home": player1,
                "away": player2,
                "probs": probs,
                "pick": pick,
                "pick_prob": probs.get(pick) if pick else None,
                "shadow": shadow,
                "sets_pick": sets_pick,
                "sets_pick_prob": _pct_to_prob(pred.get("sets_reliability")),
                "sets_pick_raw": sets_raw,
                "inputs": {
                    "elo_p1": details.get("elo_p1"),
                    "elo_p2": details.get("elo_p2"),
                    "reliability": pred.get("reliability"),
                    "sets_reliability": pred.get("sets_reliability"),
                    "source": pred.get("source") or "tennis",
                    "source_match_id": pred.get("source_match_id"),
                    "livetennisapi_id": pred.get("livetennisapi_id"),
                },
            }
        )
    else:
        record.update(
            {
                "home": str(pred.get("home") or pred.get("player1") or ""),
                "away": str(pred.get("away") or pred.get("player2") or ""),
                "inputs": {"details": details},
            }
        )

    return record


# ---------------------------------------------------------------------------
# Éligibilité à l'évaluation
# ---------------------------------------------------------------------------

def is_before_kickoff(generated_at: Any, kickoff_utc: Any) -> bool:
    """Vrai si le pronostic est émis avant le début du match.

    Cas particuliers documentés :
    - coup d'envoi illisible ou absent : ``False`` (on ne peut pas
      prouver que le pronostic est d'avant-match, donc on ne le note pas) ;
    - coup d'envoi à minuit pile (date seule, fréquent en tennis) :
      on compare au niveau du jour — émis le jour même ou avant = avant-match.
    """
    gen = parse_datetime(generated_at)
    kick = parse_datetime(kickoff_utc)
    if gen is None or kick is None:
        return False
    if gen < kick:
        return True
    if kick.hour == 0 and kick.minute == 0 and kick.second == 0:
        return gen.date() <= kick.date()
    return False


# ---------------------------------------------------------------------------
# Lecture / écriture du journal
# ---------------------------------------------------------------------------

def read_journal(path: str | Path = DEFAULT_JOURNAL_PATH) -> list[dict[str, Any]]:
    """Lit le journal. Lignes vides ou illisibles ignorées (jamais bloquant)."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def evaluated_match_ids(records: Iterable[dict[str, Any]]) -> set[str]:
    return {
        str(r.get("match_id"))
        for r in records
        if r.get("is_evaluated") and r.get("match_id")
    }


def append_predictions_to_journal(
    predictions: Iterable[dict[str, Any]],
    journal_path: str | Path = DEFAULT_JOURNAL_PATH,
    generated_at: str = "",
    run_id: str = "",
) -> dict[str, Any]:
    """Ajoute les pronostics d'un run au journal (append-only).

    Retourne un résumé ``{written, evaluated, journal_path}``.
    Ne lève pas d'exception pour un pronostic individuel illisible :
    il est journalisé au mieux ou ignoré s'il n'a pas de match_id.
    L'appelant (bot.py) enveloppe de toute façon l'appel dans un
    try/except pour ne jamais bloquer l'envoi à brainbot.
    """
    path = Path(journal_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    already_evaluated = evaluated_match_ids(read_journal(path))
    written = 0
    evaluated = 0

    with path.open("a", encoding="utf-8") as f:
        for pred in predictions:
            if not isinstance(pred, dict):
                continue
            match_id = match_id_for_prediction(pred)
            if not match_id:
                continue
            kickoff = pred.get("kickoff_utc") or pred.get("start_time") or ""
            is_eval = (
                match_id not in already_evaluated
                and is_before_kickoff(generated_at, kickoff)
            )
            record = build_journal_record(
                pred,
                generated_at=generated_at,
                run_id=run_id,
                is_evaluated=is_eval,
            )
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if is_eval:
                evaluated += 1
                already_evaluated.add(match_id)

    return {"written": written, "evaluated": evaluated, "journal_path": str(path)}
