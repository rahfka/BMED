"""Règlement des pronostics BMED (PR 1) : pronostic -> résultat réel.

Pour chaque pronostic évalué (``is_evaluated=true``) pas encore réglé
et dont le match est terminé, ce script récupère le score final et
complète **uniquement** les champs de résultat de l'enregistrement :

- ``result`` : score final / vainqueur / sets ;
- ``settled_at`` : heure du règlement (UTC) ;
- ``outcome`` : ``hit`` | ``miss`` | ``void`` pour le pick principal ;
- ``goals_outcome`` / ``sets_outcome`` : même chose pour les marchés
  secondaires quand ils sont réglables.

Comment le journal « append-only » est mis à jour sans être réécrit
en douce : le fichier est relu ligne par ligne, les lignes des
enregistrements non modifiés sont recopiées **à l'identique**, seules
les lignes réglées sont ré-émises avec leurs champs de résultat, puis
le tout est écrit dans un fichier temporaire du même dossier et
remplace l'original par ``os.replace`` (atomique). Aucun pronostic
n'est jamais modifié dans ses champs d'origine.

Sources de résultats :
- Football : football-data.org ``/v4/matches/{id}`` (statut FINISHED),
  clé lue dans ``FOOTBALL_DATA_KEY`` / ``FOOTBALL_API_KEY``.
- Tennis : scoreboards ESPN ATP/WTA (paramètre ``dates=YYYYMMDD``),
  rapprochement par paire de joueurs normalisée + date ; puis
  livetennisapi.com si ``LIVETENNISAPI_KEY`` est présent (détail
  gratuit par id capturé, liste des terminés rationnée à quelques
  appels d'historique par mois : c'est la source challengers/ITF) ;
  repli best-effort sur live-tennis-api.com si
  ``LIVE_TENNIS_API_KEY`` est présent. Un match introuvable reste
  « en attente », jamais inventé.

Règles tennis : forfait (walkover) -> ``void`` ; abandon en cours de
match (retired) -> le vainqueur compte pour le marché vainqueur,
mais le marché sets est ``void`` ; 4 ou 5 sets (best-of-5) -> marché
sets ``void`` (le modèle v1 ne distingue pas les formats).

Les fonctions de calcul sont pures et testées avec des fixtures :
aucun appel réseau dans les tests. ``httpx`` n'est importé que dans
les fonctions de récupération.

Usage : ``python settle.py`` (option ``--dry-run`` pour simuler).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from journal import DEFAULT_JOURNAL_PATH, normalize_name, parse_datetime

FOOTBALL_MATCH_URL = "https://api.football-data.org/v4/matches/{match_id}"
FOOTBALL_MATCHES_URL = "https://api.football-data.org/v4/matches"
# Palier gratuit football-data : 10 requêtes/minute, fenêtre de dates
# de 10 jours max sur /matches. Diagnostic du 20/12/2026 : le
# règlement unitaire (1 appel par pronostic, ~55 appels en rafale
# juste après l'étape bot qui consomme déjà ~7 appels) heurtait le
# 429 dès le 5e match, silencieusement (statut ≠ 200 -> None sans
# log). Le règlement passe donc par un appel de masse FINISHED.
FOOTBALL_MIN_SPACING_SEC = 6.2
FOOTBALL_BULK_MAX_DAYS = 10
FOOTBALL_FALLBACK_MAX_CALLS = 12
ESPN_TENNIS_URLS = [
    ("ATP", "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"),
    ("WTA", "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"),
]
LIVE_TENNIS_URL = "https://live-tennis-api.com/api/v2/matches"
# livetennisapi.com (service distinct de live-tennis-api.com) : couvre
# ATP/WTA/Challenger/ITF. Le détail d'un match est gratuit ; la liste
# des matchs terminés relève de l'historique (20 appels gratuits par
# mois sur une clé gratuite), d'où le rationnement ci-dessous.
LIVETENNISAPI_BASE = "https://api.livetennisapi.com/api/public/v1"
# Budget « taste » gratuit : 20 appels d'historique par mois calendaire.
# L'état des dépenses est persisté dans history/livetennisapi_state.json
# (committé par le workflow) : sans mémoire entre runs, chaque run d'un
# jour d'occasion redépensait 3 appels (constaté le 20/12/2026 : 9 appels
# en 3 runs le même jour).
LIVETENNISAPI_HISTORY_MONTHLY_BUDGET = 20
HISTORY_STATE_PATH = (
    Path(__file__).resolve().parent / "history" / "livetennisapi_state.json"
)

VOID_FOOTBALL_STATUSES = {"CANCELLED", "POSTPONED", "SUSPENDED"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Résultats : calculs purs (testés)
# ---------------------------------------------------------------------------

def football_result_from_score(home_goals: int, away_goals: int) -> dict[str, Any]:
    winner = "home" if home_goals > away_goals else ("away" if away_goals > home_goals else "draw")
    total = int(home_goals) + int(away_goals)
    return {
        "home_goals": int(home_goals),
        "away_goals": int(away_goals),
        "winner": winner,
        "total_goals": total,
        "over_2_5": total >= 3,
    }


def football_outcome(pick: str, result: dict[str, Any]) -> str:
    pick_idx = {"1": "home", "N": "draw", "2": "away"}.get(str(pick or ""))
    if pick_idx is None:
        return "void"
    return "hit" if result.get("winner") == pick_idx else "miss"


def goals_outcome(goals_pick: str, result: dict[str, Any]) -> str:
    over = result.get("over_2_5")
    if not isinstance(over, bool):
        return "void"
    if goals_pick == "over_2_5":
        return "hit" if over else "miss"
    if goals_pick == "under_2_5":
        return "miss" if over else "hit"
    return "void"


def tennis_outcome(pick: str, result: dict[str, Any]) -> str:
    if result.get("void"):
        return "void"
    winner = str(result.get("winner") or "")
    if pick == "p1":
        return "hit" if winner == "home" else "miss"
    if pick == "p2":
        return "hit" if winner == "away" else "miss"
    return "void"


def sets_outcome(sets_pick: str, result: dict[str, Any]) -> str:
    if result.get("void") or result.get("sets_void"):
        return "void"
    sets_played = result.get("sets_played")
    if sets_played not in (2, 3):
        return "void"
    if sets_pick == "3_sets":
        return "hit" if sets_played == 3 else "miss"
    if sets_pick == "2_sets":
        return "hit" if sets_played == 2 else "miss"
    return "void"


def apply_result(record: dict[str, Any], result: dict[str, Any], settled_at: str) -> dict[str, Any]:
    """Retourne une copie de l'enregistrement complétée par le résultat.

    Seuls les champs de résultat sont ajoutés/modifiés ; tous les
    champs d'origine du pronostic sont conservés tels quels.
    """
    updated = dict(record)
    updated["result"] = result
    updated["settled_at"] = settled_at
    sport = str(record.get("sport") or "")
    if sport == "football":
        if result.get("void"):
            updated["outcome"] = "void"
            updated["goals_outcome"] = "void"
        else:
            updated["outcome"] = football_outcome(str(record.get("pick") or ""), result)
            updated["goals_outcome"] = goals_outcome(str(record.get("goals_pick") or ""), result)
    elif sport == "tennis":
        updated["outcome"] = tennis_outcome(str(record.get("pick") or ""), result)
        updated["sets_outcome"] = sets_outcome(str(record.get("sets_pick") or ""), result)
    else:
        updated["outcome"] = "void"
    return updated


def pair_key(name_a: str, name_b: str) -> str:
    """Clé de rapprochement tennis : paire de joueurs normalisée, triée."""
    return "::".join(sorted([normalize_name(name_a), normalize_name(name_b)]))


# ---------------------------------------------------------------------------
# Parsing des réponses API (pur, testé avec fixtures)
# ---------------------------------------------------------------------------

def parse_football_data_match(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Extrait le résultat d'une réponse football-data.org /matches/{id}.

    Retourne ``None`` si le match n'est pas terminé (à réessayer plus
    tard), un dict ``{void: True, ...}`` si annulé/reporté, sinon le
    résultat complet.
    """
    if not isinstance(payload, dict):
        return None
    status = str(payload.get("status") or "").upper()
    if status in VOID_FOOTBALL_STATUSES:
        return {"void": True, "status": status}
    if status != "FINISHED":
        return None
    score = payload.get("score") or {}
    full = score.get("fullTime") or {}
    home_goals = full.get("home")
    away_goals = full.get("away")
    if home_goals is None or away_goals is None:
        return None
    result = football_result_from_score(int(home_goals), int(away_goals))
    result["status"] = status
    return result


def parse_espn_tennis_results(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extrait les résultats tennis terminés d'un scoreboard ESPN.

    Retourne un dict ``pair_key -> résultat`` avec le vainqueur par
    nom, le nombre de sets joués et les drapeaux void/sets_void.
    Le vainqueur est ensuite rattaché à home/away par
    :func:`attach_tennis_winner` selon l'ordre du pronostic.
    """
    results: dict[str, dict[str, Any]] = {}
    if not isinstance(payload, dict):
        return results
    for ev in payload.get("events") or []:
        if not isinstance(ev, dict):
            continue
        competitions: list[dict[str, Any]] = []
        for grp in ev.get("groupings") or []:
            if isinstance(grp, dict) and isinstance(grp.get("competitions"), list):
                competitions.extend(c for c in grp["competitions"] if isinstance(c, dict))
        if isinstance(ev.get("competitions"), list):
            competitions.extend(c for c in ev["competitions"] if isinstance(c, dict))

        for comp in competitions:
            status = comp.get("status") or {}
            status_type = status.get("type") or {}
            state = str(status_type.get("state") or "").lower()
            if state != "post":
                continue
            competitors = comp.get("competitors") or []
            if len(competitors) < 2:
                continue
            names: list[str] = []
            winner_name = ""
            sets_won: list[int] = []
            for c in competitors[:2]:
                name = str(
                    ((c.get("athlete") or {}).get("displayName"))
                    or ((c.get("team") or {}).get("displayName"))
                    or ""
                ).strip()
                names.append(name)
                if c.get("winner") is True:
                    winner_name = name
                lines = c.get("linescores") or []
                sets_won.append(sum(1 for ls in lines if isinstance(ls, dict)))
            if not all(names) or not winner_name:
                continue
            detail = " ".join(
                str(status_type.get(k) or "") for k in ("name", "description", "detail")
            ).lower()
            is_walkover = "walkover" in detail or "w/o" in detail
            is_retired = "retir" in detail
            sets_played = max(sets_won) if sets_won else 0
            # linescores compte les sets disputés par joueur ; le total
            # de sets du match est le max des deux listes.
            result: dict[str, Any] = {
                "winner_name": winner_name,
                "sets_played": sets_played if sets_played > 0 else None,
                "status_detail": detail.strip(),
            }
            if is_walkover:
                result["void"] = True
            if is_retired:
                result["sets_void"] = True
            results[pair_key(names[0], names[1])] = result
    return results


def _surname_set(name: str) -> frozenset[str]:
    """Noms de famille d'un joueur ou d'une équipe de double.

    Le journal écrit « D. Vega / K. Wehnelt », les API renvoient tantôt
    des noms complets, tantôt des initiales : le nom de famille est le
    dénominateur commun stable."""
    surnames = set()
    for part in str(name or "").replace("/", " / ").split("/"):
        # Forme API « Vega, D. » : le nom précède la virgule.
        if "," in part:
            part = part.split(",", 1)[0]
        tokens = normalize_name(part).split()
        if tokens:
            surnames.add(tokens[-1])
    return frozenset(surnames)


def surname_pair_key(name_a: str, name_b: str) -> str:
    """Clé de rapprochement par noms de famille (repli de pair_key)."""
    return "::".join(sorted(["+".join(sorted(_surname_set(name_a))), "+".join(sorted(_surname_set(name_b)))]))


def attach_tennis_winner(record: dict[str, Any], espn_result: dict[str, Any]) -> dict[str, Any] | None:
    """Rattache un résultat à l'ordre home/away du pronostic.

    Égalité stricte d'abord, puis noms de famille (initiales et
    prénoms varient d'une source à l'autre)."""
    winner_name = normalize_name(espn_result.get("winner_name") or "")
    home = normalize_name(record.get("home") or "")
    away = normalize_name(record.get("away") or "")
    side = None
    if winner_name and winner_name == home:
        side = "home"
    elif winner_name and winner_name == away:
        side = "away"
    else:
        w_set = _surname_set(espn_result.get("winner_name") or "")
        if w_set and w_set == _surname_set(record.get("home") or ""):
            side = "home"
        elif w_set and w_set == _surname_set(record.get("away") or ""):
            side = "away"
    if side is None:
        return None
    result = dict(espn_result)
    result["winner"] = side
    return result


def _live_tennis_player_name(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for k in ("name", "displayName", "full_name", "player_name"):
            if str(value.get(k) or "").strip():
                return str(value[k]).strip()
    return ""


def _live_tennis_sets_played(item: dict[str, Any]) -> int | None:
    """Nombre de sets joués d'après les champs de score usuels, ou None."""
    for k in ("sets_played", "total_sets", "sets"):
        v = item.get(k)
        if isinstance(v, int) and v > 0:
            return v
    for k in ("event_final_result", "final_result", "final_score", "score", "result"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            parts = [p for p in v.replace(",", " ").split() if "-" in p]
            if parts:
                return len(parts)
    return None


def parse_live_tennis_results(payload: Any) -> dict[str, dict[str, Any]]:
    """Extrait les résultats terminés d'une réponse live-tennis-api.

    Même format de sortie que :func:`parse_espn_tennis_results`
    (``pair_key -> {winner_name, sets_played, void?, sets_void?}``) :
    le règlement ne dépend pas de la source. Un match sans vainqueur
    identifiable est ignoré (jamais inventé).
    """
    items: list[dict[str, Any]] = []

    def _collect(node: Any) -> None:
        if isinstance(node, list):
            for x in node:
                _collect(x)
        elif isinstance(node, dict):
            if any(k in node for k in ("player1", "event_first_player", "first_player", "p1")):
                items.append(node)
            for k in ("data", "matches", "results", "events", "items"):
                if k in node:
                    _collect(node[k])

    _collect(payload)
    results: dict[str, dict[str, Any]] = {}
    for item in items:
        status = str(item.get("status") or item.get("event_status") or "").lower()
        p1 = (
            _live_tennis_player_name(item.get("player1"))
            or _live_tennis_player_name(item.get("event_first_player"))
            or _live_tennis_player_name(item.get("first_player"))
            or _live_tennis_player_name(item.get("p1"))
        )
        p2 = (
            _live_tennis_player_name(item.get("player2"))
            or _live_tennis_player_name(item.get("event_second_player"))
            or _live_tennis_player_name(item.get("second_player"))
            or _live_tennis_player_name(item.get("p2"))
        )
        if not p1 or not p2:
            continue
        is_walkover = "walkover" in status or "w/o" in status
        is_retired = "retir" in status
        finished = any(t in status for t in ("finish", "ended", "completed", "post")) or is_walkover or is_retired
        if not finished:
            continue
        winner_raw = (
            item.get("winner")
            or item.get("winner_name")
            or item.get("event_winner")
            or item.get("winning_player")
            or ""
        )
        winner_name = _live_tennis_player_name(winner_raw)
        if isinstance(winner_raw, str):
            w = winner_raw.strip().lower()
            if w in ("player1", "p1", "home", "first", "1"):
                winner_name = p1
            elif w in ("player2", "p2", "away", "second", "2"):
                winner_name = p2
        if not winner_name:
            # Repli : sets gagnés par joueur quand ils sont fournis
            # (0 est une valeur valide : ne pas passer par `or`).
            s1 = item.get("player1_sets")
            if s1 is None:
                s1 = item.get("p1_sets")
            s2 = item.get("player2_sets")
            if s2 is None:
                s2 = item.get("p2_sets")
            if isinstance(s1, int) and isinstance(s2, int) and s1 != s2:
                winner_name = p1 if s1 > s2 else p2
        if not winner_name and not is_walkover:
            continue
        result: dict[str, Any] = {
            "winner_name": winner_name,
            "sets_played": _live_tennis_sets_played(item),
            "status_detail": status.strip(),
        }
        if is_walkover:
            result["void"] = True
        if is_retired:
            result["sets_void"] = True
        results[pair_key(p1, p2)] = result
    return results


def _livetennisapi_player_name(player: Any) -> str:
    if isinstance(player, dict):
        return str(player.get("name") or "").strip()
    return str(player or "").strip()


def parse_livetennisapi_match(match: Any) -> dict[str, Any] | None:
    """Extrait le résultat d'un match livetennisapi.com, ou ``None``.

    Même format de sortie que les autres parseurs tennis
    (``winner_name``, ``sets_played``, ``void?``, ``sets_void?``).
    Règles BMED : forfait (walkover) -> ``void`` ; abandon ou
    disqualification -> vainqueur compté, marché sets ``void`` ;
    match annulé -> ``void`` ; résultat « unresolved » -> ``None``
    (la source peut encore publier le résultat définitif, le
    pronostic reste en attente plutôt que d'être réglé sur du sable).
    """
    if not isinstance(match, dict):
        return None
    players = match.get("players") or {}
    p1 = _livetennisapi_player_name(players.get("p1"))
    p2 = _livetennisapi_player_name(players.get("p2"))
    if not p1 or not p2:
        return None
    status = str(match.get("status") or "").strip().lower()
    event_status = str(match.get("event_status") or "").strip()
    outcome = str(match.get("outcome") or "").strip().lower()

    winner_int = match.get("winner")
    winner_name = p1 if winner_int == 1 else (p2 if winner_int == 2 else "")

    score = match.get("score") or {}
    sets = score.get("sets") if isinstance(score, dict) else None
    sets_played: int | None = None
    if (
        isinstance(sets, list)
        and len(sets) == 2
        and all(isinstance(s, int) and not isinstance(s, bool) for s in sets)
    ):
        sets_played = int(sets[0]) + int(sets[1])
        if not winner_name and sets[0] != sets[1]:
            winner_name = p1 if sets[0] > sets[1] else p2

    if status == "cancelled":
        return {
            "winner_name": winner_name,
            "sets_played": None,
            "status_detail": event_status,
            "void": True,
        }
    if status != "completed":
        return None
    if outcome == "unresolved" or event_status == "Unresolved":
        return None
    if not winner_name:
        return None

    result: dict[str, Any] = {
        "winner_name": winner_name,
        "sets_played": sets_played,
        "status_detail": event_status,
    }
    if event_status == "Walk Over" or outcome == "walkover":
        result["void"] = True
        result["sets_played"] = None
    if event_status in ("Retired", "Defaulted", "Awarded") or outcome in (
        "retired",
        "default",
    ):
        result["sets_void"] = True
    return result


def parse_livetennisapi_results(payload: Any) -> dict[str, dict[str, Any]]:
    """Extrait les résultats terminés d'une liste livetennisapi.com.

    Retourne ``pair_key -> résultat`` comme les autres parseurs.
    Les lignes non terminées ou sans vainqueur identifiable sont
    ignorées (jamais inventées).
    """
    items: list[Any] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        items = payload["data"]
    elif isinstance(payload, list):
        items = payload
    results: dict[str, dict[str, Any]] = {}
    for match in items:
        parsed = parse_livetennisapi_match(match)
        if parsed is None:
            continue
        players = (match.get("players") or {}) if isinstance(match, dict) else {}
        p1 = _livetennisapi_player_name(players.get("p1"))
        p2 = _livetennisapi_player_name(players.get("p2"))
        if p1 and p2:
            results[pair_key(p1, p2)] = parsed
    return results


def load_livetennisapi_history_state(
    path: str | Path = HISTORY_STATE_PATH,
) -> dict[str, Any]:
    """État persisté des dépenses d'historique (mois, appels, dernier jour).

    Fichier absent ou illisible -> état vide (aucune dépense connue) :
    le premier run écrira l'état après sa dépense.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {"month": None, "calls_spent": 0, "last_spend_date": None}
    if not isinstance(data, dict):
        return {"month": None, "calls_spent": 0, "last_spend_date": None}
    try:
        calls_spent = int(data.get("calls_spent") or 0)
    except (TypeError, ValueError):
        calls_spent = 0
    return {
        "month": data.get("month"),
        "calls_spent": max(0, calls_spent),
        "last_spend_date": data.get("last_spend_date"),
    }


def save_livetennisapi_history_state(
    state: dict[str, Any], path: str | Path = HISTORY_STATE_PATH
) -> None:
    """Écrit l'état des dépenses (le workflow le committe avec le journal)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def livetennisapi_history_budget_remaining(state: dict[str, Any], today: Any) -> int:
    """Appels d'historique restants ce mois-ci selon l'état persisté."""
    if state.get("month") != today.strftime("%Y-%m"):
        return LIVETENNISAPI_HISTORY_MONTHLY_BUDGET
    return max(
        0, LIVETENNISAPI_HISTORY_MONTHLY_BUDGET - int(state.get("calls_spent") or 0)
    )


def record_livetennisapi_history_spend(
    state: dict[str, Any], today: Any, calls: int
) -> dict[str, Any]:
    """Nouvel état après une dépense de ``calls`` appels le jour ``today``."""
    month = today.strftime("%Y-%m")
    spent = int(state.get("calls_spent") or 0) if state.get("month") == month else 0
    return {
        "month": month,
        "calls_spent": spent + max(0, int(calls)),
        "last_spend_date": today.isoformat(),
    }


def livetennisapi_history_occasion(
    today: Any, oldest_pending: Any, state: dict[str, Any] | None = None
) -> bool:
    """Dit si un appel « historique » livetennisapi peut être dépensé.

    Une clé gratuite dispose de 20 appels d'historique par mois : les
    occasions sont espacées (un jour sur quatre, soit 7 à 8 par mois)
    et un rattrapage de backlog (plus vieux pronostic en attente de
    6 jours ou plus) autorise un jour sur deux. Sans pronostic tennis
    en attente, aucun appel n'est dépensé.

    Quand l'état persisté est fourni, deux garde-fous s'ajoutent :
    une seule dépense par jour (les runs jumeaux dispatch + schedule
    ne redépensent pas) et le plafond mensuel de 20 appels.
    """
    if oldest_pending is None:
        return False
    if state is not None:
        if state.get("last_spend_date") == today.isoformat():
            return False
        if livetennisapi_history_budget_remaining(state, today) <= 0:
            return False
    if today.day % 4 == 0:
        return True
    if (today - oldest_pending).days >= 6 and today.day % 2 == 0:
        return True
    return False


def livetennisapi_history_window(today: Any, oldest_pending: Any) -> tuple[Any, Any]:
    """Fenêtre ``(from, to)`` d'un appel historique : le backlog d'abord.

    Part du plus vieux pronostic en attente, sans borne de 10 jours
    qui perdait le backlog, et couvre au plus 7 jours par appel pour
    régler les matchs les plus anciens avant les récents.
    """
    start = oldest_pending
    end = min(today, start + timedelta(days=6))
    return start, end


# ---------------------------------------------------------------------------
# Récupération réseau (jamais appelée par les tests)
# ---------------------------------------------------------------------------

def _football_reset_seconds(headers: Any) -> float:
    """Secondes avant réinitialisation du quota football-data (pur).

    En-têtes documentés : ``X-RequestCounter-Reset`` (secondes) et
    ``Retry-After``. Valeur bornée pour ne jamais bloquer un run.
    """
    for name in ("X-RequestCounter-Reset", "Retry-After", "retry-after"):
        try:
            value = headers.get(name) if headers is not None else None
        except Exception:
            value = None
        if value is None:
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        if seconds > 0:
            return min(seconds + 1.0, 75.0)
    return 61.0


def football_bulk_windows(date_from: Any, date_to: Any) -> list[tuple[Any, Any]]:
    """Découpe [date_from, date_to] en fenêtres de ≤10 jours (pur)."""
    if date_from is None or date_to is None or date_from > date_to:
        return []
    windows = []
    start = date_from
    while start <= date_to:
        end = min(start + timedelta(days=FOOTBALL_BULK_MAX_DAYS - 1), date_to)
        windows.append((start, end))
        start = end + timedelta(days=1)
    return windows


def parse_football_bulk(payload: Any) -> dict[str, dict[str, Any]]:
    """Résultats terminés d'une réponse /v4/matches, indexés par id (pur)."""
    results: dict[str, dict[str, Any]] = {}
    if not isinstance(payload, dict):
        return results
    for match in payload.get("matches") or []:
        if not isinstance(match, dict) or match.get("id") is None:
            continue
        parsed = parse_football_data_match(match)
        if parsed is not None:
            results[str(match["id"])] = parsed
    return results


class FootballRateLimiter:
    """Espacement + réessai 429 pour football-data (10 req/min gratuit).

    ``sleep``/``clock`` injectables pour les tests. Chaque statut
    non-200 est journalisé avec sa raison : plus aucun échec muet.
    """

    def __init__(self, sleep: Any = None, clock: Any = None) -> None:
        import time as _time

        self._sleep = sleep or _time.sleep
        self._clock = clock or _time.monotonic
        self._last_call = 0.0
        self.calls = 0
        self.rate_limited = 0
        self.errors: dict[int, int] = {}

    def _wait_turn(self) -> None:
        now = self._clock()
        wait = self._last_call + FOOTBALL_MIN_SPACING_SEC - now
        if wait > 0:
            self._sleep(wait)

    def get(self, client: Any, url: str, **kwargs: Any) -> Any:
        self._wait_turn()
        self.calls += 1
        resp = client.get(url, timeout=15.0, **kwargs)
        self._last_call = self._clock()
        if resp.status_code == 429:
            self.rate_limited += 1
            reset = _football_reset_seconds(getattr(resp, "headers", None))
            print(
                f"[BMED settle] football-data 429 (quota minute) : "
                f"attente {reset:.0f} s puis réessai unique."
            )
            self._sleep(reset)
            self.calls += 1
            resp = client.get(url, timeout=15.0, **kwargs)
            self._last_call = self._clock()
        if resp.status_code != 200:
            self.errors[resp.status_code] = self.errors.get(resp.status_code, 0) + 1
            print(
                f"[BMED settle] football-data statut {resp.status_code} "
                f"sur {url.rsplit('/', 1)[-1]} : pronostic laissé en attente."
            )
        return resp

    def summary(self) -> str:
        return (
            f"football-data : {self.calls} appel(s), "
            f"{self.rate_limited} fois 429, erreurs {self.errors or 'aucune'}"
        )


def fetch_football_finished_bulk(
    limiter: FootballRateLimiter,
    client: Any,
    football_key: str,
    date_from: Any,
    date_to: Any,
) -> dict[str, dict[str, Any]]:
    """Tous les résultats FINISHED de la fenêtre en 1 appel/10 jours."""
    merged: dict[str, dict[str, Any]] = {}
    if not football_key:
        return merged
    for win_from, win_to in football_bulk_windows(date_from, date_to):
        resp = limiter.get(
            client,
            FOOTBALL_MATCHES_URL,
            params={
                "dateFrom": win_from.isoformat(),
                "dateTo": win_to.isoformat(),
                "status": "FINISHED",
            },
            headers={"X-Auth-Token": football_key},
        )
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            merged.update(parse_football_bulk(resp.json()))
    print(
        f"[BMED settle] football-data masse {date_from}..{date_to} : "
        f"{len(merged)} résultat(s) terminé(s)."
    )
    return merged


def fetch_football_result(
    limiter: FootballRateLimiter,
    client: Any,
    football_key: str,
    source_match_id: Any,
) -> dict[str, Any] | None:
    if not football_key or source_match_id is None or str(source_match_id).strip() == "":
        return None
    resp = limiter.get(
        client,
        FOOTBALL_MATCH_URL.format(match_id=str(source_match_id).strip()),
        headers={"X-Auth-Token": football_key},
    )
    if resp.status_code != 200:
        return None
    return parse_football_data_match(resp.json() if isinstance(resp.json(), dict) else {})


def fetch_espn_tennis_results(client: Any, date_yyyymmdd: str) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for _tour, url in ESPN_TENNIS_URLS:
        try:
            resp = client.get(
                url,
                params={"dates": date_yyyymmdd},
                headers={"Accept": "application/json"},
                timeout=15.0,
            )
            if resp.status_code == 200 and isinstance(resp.json(), dict):
                merged.update(parse_espn_tennis_results(resp.json()))
        except Exception:
            continue
    return merged


# ---------------------------------------------------------------------------
# Règlement du fichier journal
# ---------------------------------------------------------------------------

def pending_records(records: list[dict[str, Any]], now: datetime | None = None) -> list[dict[str, Any]]:
    """Pronostics évalués, non réglés, dont le match a commencé."""
    now = now or datetime.now(timezone.utc)
    pending: list[dict[str, Any]] = []
    for r in records:
        if not r.get("is_evaluated"):
            continue
        if r.get("result") is not None:
            continue
        kickoff = parse_datetime(r.get("kickoff_utc"))
        if kickoff is not None and kickoff > now:
            continue
        pending.append(r)
    return pending


def settle_journal_file(
    journal_path: str | Path,
    result_provider: Callable[[dict[str, Any]], dict[str, Any] | None],
    settled_at: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Règle le journal via ``result_provider(record) -> résultat | None``.

    Réécriture atomique documentée en tête de module : lignes non
    modifiées recopiées à l'identique, seules les lignes réglées
    changent (champs de résultat uniquement).
    """
    path = Path(journal_path)
    settled_at = settled_at or _utc_now_iso()
    if not path.exists():
        return {"settled": 0, "pending": 0, "journal_path": str(path)}

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    parsed: list[dict[str, Any] | None] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            parsed.append(None)
            continue
        try:
            obj = json.loads(stripped)
            parsed.append(obj if isinstance(obj, dict) else None)
        except json.JSONDecodeError:
            parsed.append(None)

    records = [r for r in parsed if r is not None]
    pending_ids = {id(r) for r in pending_records(records)}

    settled = 0
    still_pending = 0
    new_lines: list[str] = []
    for raw, record in zip(raw_lines, parsed):
        if record is None or id(record) not in pending_ids:
            new_lines.append(raw)
            continue
        result = result_provider(record)
        if result is None:
            still_pending += 1
            new_lines.append(raw)
            continue
        updated = apply_result(record, result, settled_at)
        new_lines.append(json.dumps(updated, ensure_ascii=False))
        settled += 1

    if settled and not dry_run:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return {"settled": settled, "pending": still_pending, "journal_path": str(path)}


def fetch_live_tennis_results(client: Any, tennis_key: str, date_iso: str) -> dict[str, dict[str, Any]]:
    if not tennis_key or not date_iso:
        return {}
    try:
        resp = client.get(
            LIVE_TENNIS_URL,
            params={"api_key": tennis_key, "lang": "en", "date": date_iso},
            headers={"Accept": "application/json"},
            timeout=20.0,
        )
        if resp.status_code == 200:
            return parse_live_tennis_results(resp.json())
    except Exception:
        return {}
    return {}


def fetch_livetennisapi_match(
    client: Any, api_key: str, match_id: Any
) -> dict[str, Any] | None:
    """Détail d'un match livetennisapi (gratuit, hors quota historique)."""
    if not api_key or match_id is None or str(match_id).strip() == "":
        return None
    try:
        resp = client.get(
            f"{LIVETENNISAPI_BASE}/matches/{str(match_id).strip()}",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            timeout=20.0,
        )
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            payload = resp.json()
            match = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            return parse_livetennisapi_match(match)
    except Exception:
        return None
    return None


def livetennisapi_403_reason(payload: Any) -> str:
    """Raison lisible d'un 403 livetennisapi, depuis le corps (pur).

    La doc distingue le « taste » gratuit épuisé (``free_history_taste:
    "used"``) du simple palier insuffisant (``upgrade_required`` sans
    ce champ). Le run du 20/12 12:00 a reçu un 403 dès le premier
    appel d'historique sans que le corps soit journalisé : impossible
    de trancher entre taste déjà consommé, e-mail non vérifié ou
    palier. Ce corps est désormais toujours journalisé.
    """
    if not isinstance(payload, dict):
        return "corps non JSON"
    error = str(payload.get("error") or "?")
    taste = payload.get("free_history_taste")
    if taste == "used":
        return f"{error} — taste historique gratuit du mois épuisé (reset le 1er du mois suivant)"
    if taste:
        return f"{error} — free_history_taste={taste}"
    return f"{error} — aucun champ free_history_taste (palier ou compte à vérifier)"


def fetch_livetennisapi_usage(client: Any, api_key: str) -> dict[str, Any] | None:
    """Usage de la clé (GET /usage, hors quota) — diagnostic avant dépense."""
    if not api_key:
        return None
    try:
        resp = client.get(
            f"{LIVETENNISAPI_BASE}/usage",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            timeout=20.0,
        )
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            return resp.json()
        print(f"[BMED settle] livetennisapi /usage : statut {resp.status_code}.")
    except Exception as exc:
        print(f"[BMED settle] livetennisapi /usage indisponible : {exc}")
    return None


def fetch_livetennisapi_completed_counted(
    client: Any,
    api_key: str,
    from_date: Any,
    to_date: Any,
    max_pages: int = 3,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Liste des matchs terminés livetennisapi sur une fenêtre (historique).

    Retourne aussi le nombre d'appels d'historique réellement
    dépensés, pour alimenter l'état persisté du budget mensuel.
    Chaque page dépensée est comptée et journalisée : le palier
    gratuit accorde 20 appels d'historique par mois calendaire
    (« taste », servi comme un appel entitled ; au-delà, 403
    ``upgrade_required`` avec ``free_history_taste: "used"``).
    Pages de 200 (maximum de /history/matches) pour dépenser
    ≤3 appels par occasion. Un 403 laisse les pronostics en
    attente, corps journalisé, sans erreur fatale.
    """
    if not api_key:
        return {}, 0
    usage = fetch_livetennisapi_usage(client, api_key)
    if usage is not None:
        today = usage.get("today") or {}
        print(
            f"[BMED settle] livetennisapi usage : palier {usage.get('tier')}, "
            f"{today.get('calls')} appel(s) aujourd'hui, "
            f"{today.get('errors')} erreur(s), "
            f"restant jour {today.get('remaining_day')}."
        )
    merged: dict[str, dict[str, Any]] = {}
    calls = 0
    offset = 0
    for _page in range(max_pages):
        try:
            # Le quota gratuit d'historique (20 appels/mois) ne s'applique
            # qu'aux endpoints /history/* (doc livetennisapi) : /matches?
            # status=completed répond 403 sans champ free_history_taste.
            resp = client.get(
                f"{LIVETENNISAPI_BASE}/history/matches",
                params={
                    "from": from_date.isoformat(),
                    "to": to_date.isoformat(),
                    "limit": 200,
                    "offset": offset,
                },
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                },
                timeout=20.0,
            )
        except Exception:
            break
        calls += 1
        if resp.status_code == 403:
            try:
                body = resp.json()
            except Exception:
                body = None
            print(
                "[BMED settle] livetennisapi 403 historique : "
                f"{livetennisapi_403_reason(body)} ; pronostics laissés en attente."
            )
            break
        if resp.status_code != 200 or not isinstance(resp.json(), dict):
            print(
                f"[BMED settle] livetennisapi : statut {resp.status_code}, "
                "liste historique ignorée pour ce run."
            )
            break
        payload = resp.json()
        # /history/matches ne liste que des matchs terminés : si une ligne
        # ne porte pas de statut explicite, la traiter comme terminée.
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for row in payload["data"]:
                if isinstance(row, dict) and not row.get("status"):
                    row["status"] = "completed"
        merged.update(parse_livetennisapi_results(payload))
        meta = payload.get("meta") or {}
        if not meta.get("has_more"):
            break
        offset += 200
    print(
        f"[BMED settle] livetennisapi completed "
        f"{from_date.isoformat()}..{to_date.isoformat()} : "
        f"{len(merged)} résultat(s) terminé(s), {calls} appel(s) historique."
    )
    return merged, calls


def fetch_livetennisapi_completed(
    client: Any,
    api_key: str,
    from_date: Any,
    to_date: Any,
    max_pages: int = 3,
) -> dict[str, dict[str, Any]]:
    """Variante historique sans comptage (voir la variante comptée)."""
    merged, _calls = fetch_livetennisapi_completed_counted(
        client, api_key, from_date, to_date, max_pages=max_pages
    )
    return merged


def oldest_pending_date(
    journal_path: str | Path, sport: str, now: datetime | None = None
) -> Any:
    """Date (UTC) du plus vieux pronostic évalué non réglé du sport, ou None."""
    path = Path(journal_path)
    if not path.exists():
        return None
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    oldest = None
    for record in pending_records(records, now=now):
        if str(record.get("sport") or "") != sport:
            continue
        kickoff = parse_datetime(record.get("kickoff_utc"))
        if kickoff is not None and (oldest is None or kickoff < oldest):
            oldest = kickoff
    return oldest.date() if oldest is not None else None


def oldest_pending_tennis_date(
    journal_path: str | Path, now: datetime | None = None
) -> Any:
    """Date (UTC) du plus vieux pronostic tennis évalué non réglé, ou None."""
    return oldest_pending_date(journal_path, "tennis", now=now)


def _by_surname(results: dict[str, dict[str, Any]], skey: str) -> dict[str, Any] | None:
    """Retrouve un résultat par clé noms de famille dans un dict pair_key."""
    for k, v in results.items():
        parts = k.split("::")
        if len(parts) == 2 and surname_pair_key(parts[0], parts[1]) == skey:
            return v
    return None


def build_live_result_provider(
    oldest_pending_tennis: Any = None,
    oldest_pending_football: Any = None,
) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    """Fournisseur de résultats réel (réseau). Import paresseux de httpx.

    ``oldest_pending_tennis`` (date du plus vieux pronostic tennis en
    attente) pilote le rationnement des appels d'historique
    livetennisapi ; sans lui, aucun appel d'historique n'est dépensé.
    ``oldest_pending_football`` borne la fenêtre de l'appel de masse
    football-data (défaut : 10 derniers jours).
    """
    import httpx

    football_key = (os.getenv("FOOTBALL_DATA_KEY") or os.getenv("FOOTBALL_API_KEY") or "").strip()
    tennis_key = (
        os.getenv("LIVE_TENNIS_API_KEY")
        or os.getenv("TENNIS_API_KEY")
        or os.getenv("API_TENNIS_KEY")
        or ""
    ).strip()
    livetennisapi_key = (os.getenv("LIVETENNISAPI_KEY") or "").strip()
    espn_cache: dict[str, dict[str, dict[str, Any]]] = {}
    live_tennis_cache: dict[str, dict[str, dict[str, Any]]] = {}
    livetennisapi_cache: dict[str, dict[str, dict[str, Any]]] = {}
    livetennisapi_detail_cache: dict[str, dict[str, Any] | None] = {}
    history_state: dict[str, Any] | None = None
    football_limiter = FootballRateLimiter()
    football_bulk: dict[str, Any] = {"loaded": False, "results": {}, "fallback_calls": 0}
    client_holder: dict[str, Any] = {}

    def get_client() -> Any:
        # Client créé paresseusement : un journal sans pronostic en
        # attente ne doit jamais dépendre du réseau.
        if "client" not in client_holder:
            client_holder["client"] = httpx.Client(follow_redirects=True)
        return client_holder["client"]

    def provider(record: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal history_state
        sport = str(record.get("sport") or "")
        try:
            client = get_client()
            if sport == "football":
                inputs = record.get("inputs") or {}
                source_id = inputs.get("source_match_id")
                # Masse d'abord : 1 appel FINISHED couvre toute la
                # fenêtre en attente (le unitaire heurtait le quota
                # 10/min dès le 5e match, diagnostic du 20/12).
                if not football_bulk["loaded"]:
                    football_bulk["loaded"] = True
                    today = datetime.now(timezone.utc).date()
                    win_from = oldest_pending_football or (
                        today - timedelta(days=FOOTBALL_BULK_MAX_DAYS - 1)
                    )
                    football_bulk["results"] = fetch_football_finished_bulk(
                        football_limiter, client, football_key, win_from, today
                    )
                if source_id is not None and str(source_id).strip() in football_bulk["results"]:
                    return football_bulk["results"][str(source_id).strip()]
                # Repli unitaire borné (matchs void/absents de la
                # masse) : espacé, compté, journalisé ; au-delà du
                # budget, le pronostic reste candidat au run suivant.
                if football_bulk["fallback_calls"] >= FOOTBALL_FALLBACK_MAX_CALLS:
                    return None
                football_bulk["fallback_calls"] += 1
                result = fetch_football_result(
                    football_limiter, client, football_key, source_id
                )
                if football_bulk["fallback_calls"] == FOOTBALL_FALLBACK_MAX_CALLS:
                    print(
                        "[BMED settle] football-data : budget de repli unitaire "
                        f"épuisé ({FOOTBALL_FALLBACK_MAX_CALLS} appels), "
                        "les matchs restants attendront le prochain run."
                    )
                return result
            if sport == "tennis":
                kickoff = parse_datetime(record.get("kickoff_utc"))
                key = pair_key(str(record.get("home") or ""), str(record.get("away") or ""))
                # ESPN d'abord (J et J+1 : un match tardif bascule souvent
                # sur le scoreboard du lendemain), puis repli
                # live-tennis-api (challengers/ITF absents d'ESPN).
                date_keys = []
                if kickoff:
                    date_keys = [
                        kickoff.strftime("%Y%m%d"),
                        (kickoff + timedelta(days=1)).strftime("%Y%m%d"),
                    ]
                skey = surname_pair_key(
                    str(record.get("home") or ""), str(record.get("away") or "")
                )
                for date_key in date_keys:
                    if date_key not in espn_cache:
                        espn_cache[date_key] = fetch_espn_tennis_results(client, date_key)
                        print(
                            f"[BMED settle] ESPN {date_key} : "
                            f"{len(espn_cache[date_key])} résultat(s) terminé(s)."
                        )
                    found = espn_cache[date_key].get(key) or _by_surname(
                        espn_cache[date_key], skey
                    )
                    if found is not None:
                        return attach_tennis_winner(record, found)
                # livetennisapi : détail gratuit par id capturé à la
                # génération du pronostic, puis liste historique
                # rationnée (challengers/ITF absents d'ESPN).
                if livetennisapi_key and kickoff:
                    inputs = record.get("inputs") or {}
                    lt_id = inputs.get("livetennisapi_id")
                    if lt_id is not None and str(lt_id).strip() != "":
                        lt_key = str(lt_id).strip()
                        if lt_key not in livetennisapi_detail_cache:
                            livetennisapi_detail_cache[lt_key] = (
                                fetch_livetennisapi_match(client, livetennisapi_key, lt_key)
                            )
                        found = livetennisapi_detail_cache[lt_key]
                        if found is not None:
                            return attach_tennis_winner(record, found)
                    today = datetime.now(timezone.utc).date()
                    if history_state is None:
                        history_state = load_livetennisapi_history_state()
                    if livetennisapi_history_occasion(
                        today, oldest_pending_tennis, history_state
                    ):
                        win_from, win_to = livetennisapi_history_window(
                            today, oldest_pending_tennis
                        )
                        win_key = f"{win_from.isoformat()}..{win_to.isoformat()}"
                        if win_key not in livetennisapi_cache:
                            budget = livetennisapi_history_budget_remaining(
                                history_state, today
                            )
                            merged, spent = fetch_livetennisapi_completed_counted(
                                client,
                                livetennisapi_key,
                                win_from,
                                win_to,
                                max_pages=min(3, budget),
                            )
                            livetennisapi_cache[win_key] = merged
                            history_state = record_livetennisapi_history_spend(
                                history_state, today, spent
                            )
                            try:
                                save_livetennisapi_history_state(history_state)
                            except Exception as exc:
                                print(
                                    "[BMED settle] état historique non "
                                    f"enregistré : {exc}"
                                )
                            print(
                                "[BMED settle] budget historique livetennisapi : "
                                f"{history_state['calls_spent']}/"
                                f"{LIVETENNISAPI_HISTORY_MONTHLY_BUDGET} appel(s) "
                                f"dépensé(s) en {history_state['month']}."
                            )
                        found = livetennisapi_cache[win_key].get(key) or _by_surname(
                            livetennisapi_cache[win_key], skey
                        )
                        if found is not None:
                            return attach_tennis_winner(record, found)
                if kickoff:
                    for delta in (0, 1):
                        date_iso = (kickoff + timedelta(days=delta)).strftime("%Y-%m-%d")
                        if date_iso not in live_tennis_cache:
                            live_tennis_cache[date_iso] = fetch_live_tennis_results(
                                client, tennis_key, date_iso
                            )
                            print(
                                f"[BMED settle] live-tennis {date_iso} : "
                                f"{len(live_tennis_cache[date_iso])} résultat(s) terminé(s)."
                            )
                        found = live_tennis_cache[date_iso].get(key) or _by_surname(
                            live_tennis_cache[date_iso], skey
                        )
                        if found is not None:
                            return attach_tennis_winner(record, found)
                return None
        except Exception as exc:  # un échec API laisse le pronostic en attente
            print(f"[BMED settle] Résultat introuvable pour {record.get('match_id')} : {exc}")
            return None
        return None

    return provider


def main() -> None:
    parser = argparse.ArgumentParser(description="Règlement des pronostics BMED")
    parser.add_argument("--journal", default=str(DEFAULT_JOURNAL_PATH))
    parser.add_argument("--dry-run", action="store_true", help="Simuler sans écrire")
    args = parser.parse_args()

    summary = settle_journal_file(
        args.journal,
        result_provider=build_live_result_provider(
            oldest_pending_tennis=oldest_pending_tennis_date(args.journal),
            oldest_pending_football=oldest_pending_date(args.journal, "football"),
        ),
        dry_run=args.dry_run,
    )
    mode = " (simulation)" if args.dry_run else ""
    print(
        f"[BMED settle] {summary['settled']} pronostic(s) réglé(s), "
        f"{summary['pending']} en attente{mode}."
    )


if __name__ == "__main__":
    main()
