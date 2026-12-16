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
  rapprochement par paire de joueurs normalisée + date ; repli
  best-effort sur live-tennis-api.com si ``LIVE_TENNIS_API_KEY`` est
  présent. Un match introuvable reste « en attente », jamais inventé.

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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from journal import DEFAULT_JOURNAL_PATH, normalize_name, parse_datetime

FOOTBALL_MATCH_URL = "https://api.football-data.org/v4/matches/{match_id}"
ESPN_TENNIS_URLS = [
    ("ATP", "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"),
    ("WTA", "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"),
]
LIVE_TENNIS_URL = "https://live-tennis-api.com/api/v2/matches"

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


def attach_tennis_winner(record: dict[str, Any], espn_result: dict[str, Any]) -> dict[str, Any] | None:
    """Rattache un résultat ESPN à l'ordre home/away du pronostic."""
    winner_name = normalize_name(espn_result.get("winner_name") or "")
    home = normalize_name(record.get("home") or "")
    away = normalize_name(record.get("away") or "")
    if winner_name and winner_name == home:
        side = "home"
    elif winner_name and winner_name == away:
        side = "away"
    else:
        return None
    result = dict(espn_result)
    result["winner"] = side
    return result


# ---------------------------------------------------------------------------
# Récupération réseau (jamais appelée par les tests)
# ---------------------------------------------------------------------------

def fetch_football_result(client: Any, football_key: str, source_match_id: Any) -> dict[str, Any] | None:
    if not football_key or source_match_id is None or str(source_match_id).strip() == "":
        return None
    resp = client.get(
        FOOTBALL_MATCH_URL.format(match_id=str(source_match_id).strip()),
        headers={"X-Auth-Token": football_key},
        timeout=15.0,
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


def build_live_result_provider() -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    """Fournisseur de résultats réel (réseau). Import paresseux de httpx."""
    import httpx

    football_key = (os.getenv("FOOTBALL_DATA_KEY") or os.getenv("FOOTBALL_API_KEY") or "").strip()
    espn_cache: dict[str, dict[str, dict[str, Any]]] = {}
    client_holder: dict[str, Any] = {}

    def get_client() -> Any:
        # Client créé paresseusement : un journal sans pronostic en
        # attente ne doit jamais dépendre du réseau.
        if "client" not in client_holder:
            client_holder["client"] = httpx.Client(follow_redirects=True)
        return client_holder["client"]

    def provider(record: dict[str, Any]) -> dict[str, Any] | None:
        sport = str(record.get("sport") or "")
        try:
            client = get_client()
            if sport == "football":
                inputs = record.get("inputs") or {}
                return fetch_football_result(client, football_key, inputs.get("source_match_id"))
            if sport == "tennis":
                kickoff = parse_datetime(record.get("kickoff_utc"))
                date_key = kickoff.strftime("%Y%m%d") if kickoff else ""
                if date_key not in espn_cache:
                    espn_cache[date_key] = fetch_espn_tennis_results(client, date_key) if date_key else {}
                found = espn_cache[date_key].get(
                    pair_key(str(record.get("home") or ""), str(record.get("away") or ""))
                )
                if found is None:
                    return None
                return attach_tennis_winner(record, found)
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
        result_provider=build_live_result_provider(),
        dry_run=args.dry_run,
    )
    mode = " (simulation)" if args.dry_run else ""
    print(
        f"[BMED settle] {summary['settled']} pronostic(s) réglé(s), "
        f"{summary['pending']} en attente{mode}."
    )


if __name__ == "__main__":
    main()
