"""Classements ATP/WTA publics (projet Sackmann) pour le shadow tennis.

La v1 BMED retombe sur un Elo factice 1520/1520 quand la source du jour
(live-tennis-api) ne fournit pas de classements : ses pronostics tennis
sont alors des piles ou faces. Ce module récupère les classements
hebdomadaires publics ATP/WTA (fichiers CSV du projet Jeff Sackmann sur
GitHub, sans clé) pour alimenter un modèle « shadow » mesuré en
parallèle, sans changer aucun pick v1.

Tout échec (réseau, format) dégrade proprement : classements vides,
shadow marqué indisponible, v1 inchangée.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from typing import Any, Callable

ATP_PLAYERS_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_players.csv"
ATP_RANKINGS_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_rankings_current.csv"
WTA_PLAYERS_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_players.csv"
WTA_RANKINGS_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_rankings_current.csv"

_RANKINGS_CACHE: dict[str, int] | None = None


def normalize_player_name(text: Any) -> str:
    """Minuscules, sans accents, espaces simples (même esprit que journal)."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_players_csv(text: str) -> dict[str, str]:
    """player_id -> nom normalisé « prenom nom »."""
    players: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(text or "")):
        pid = str(row.get("player_id") or "").strip()
        first = str(row.get("name_first") or "").strip()
        last = str(row.get("name_last") or "").strip()
        if pid and (first or last):
            players[pid] = normalize_player_name(f"{first} {last}")
    return players


def parse_rankings_csv(text: str, players: dict[str, str]) -> dict[str, int]:
    """Nom normalisé -> rang, pour la date de classement la plus récente."""
    rows = list(csv.DictReader(io.StringIO(text or "")))
    if not rows:
        return {}
    latest = max(str(r.get("ranking_date") or "") for r in rows)
    out: dict[str, int] = {}
    for row in rows:
        if str(row.get("ranking_date") or "") != latest:
            continue
        name = players.get(str(row.get("player_id") or "").strip())
        try:
            rank = int(float(row.get("ranking") or 0))
        except (TypeError, ValueError):
            continue
        if name and rank > 0:
            out[name] = rank
    return out


def find_rank(name: Any, rankings: dict[str, int]) -> int | None:
    """Apparie un nom de joueur au classement.

    Essaie : nom complet normalisé, nom inversé (« nom prenom »), puis
    nom de famille seul s'il est unique dans le classement.
    """
    if not rankings:
        return None
    key = normalize_player_name(name)
    if not key:
        return None
    if key in rankings:
        return rankings[key]
    parts = key.split(" ")
    if len(parts) >= 2:
        reversed_key = " ".join([parts[-1]] + parts[:-1])
        if reversed_key in rankings:
            return rankings[reversed_key]
        # « nom prenom » -> « prenom nom » (dernier mot = prénom)
        reversed2 = " ".join(parts[1:] + [parts[0]])
        if reversed2 in rankings:
            return rankings[reversed2]
    surname = parts[-1] if parts else ""
    matches = [r for n, r in rankings.items() if n.split(" ")[-1] == surname]
    if len(matches) == 1:
        return matches[0]
    return None


def fetch_rankings(client: Any = None, timeout: float = 20.0) -> dict[str, int]:
    """Récupère ATP + WTA. Retourne {} en cas d'échec (jamais d'exception)."""
    global _RANKINGS_CACHE
    if _RANKINGS_CACHE is not None:
        return _RANKINGS_CACHE
    rankings: dict[str, int] = {}
    try:
        import httpx

        own_client = client is None
        client = client or httpx.Client(timeout=timeout)
        try:
            for players_url, rankings_url in (
                (ATP_PLAYERS_URL, ATP_RANKINGS_URL),
                (WTA_PLAYERS_URL, WTA_RANKINGS_URL),
            ):
                try:
                    players_text = client.get(players_url).text
                    rankings_text = client.get(rankings_url).text
                    rankings.update(
                        parse_rankings_csv(rankings_text, parse_players_csv(players_text))
                    )
                except Exception:
                    continue
        finally:
            if own_client:
                client.close()
    except Exception:
        rankings = {}
    _RANKINGS_CACHE = rankings
    return rankings


def compute_shadow(
    player1: str,
    player2: str,
    rank_to_elo: Callable[[Any], int | None],
    rankings: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Probabilités shadow basées sur les classements réels.

    Même formule Elo que le chemin rank_elo de la v1. Si un classement
    manque, le shadow est marqué indisponible (aucune probabilité
    inventée).
    """
    rankings = fetch_rankings() if rankings is None else rankings
    rank_p1 = find_rank(player1, rankings)
    rank_p2 = find_rank(player2, rankings)
    base = {
        "model": "shadow_rank_v2",
        "available": False,
        "rank_p1": rank_p1,
        "rank_p2": rank_p2,
        "elo_p1": None,
        "elo_p2": None,
        "prob_p1": None,
        "prob_p2": None,
        "pick": "",
    }
    if rank_p1 is None or rank_p2 is None:
        return base
    elo_p1 = rank_to_elo(rank_p1)
    elo_p2 = rank_to_elo(rank_p2)
    if elo_p1 is None or elo_p2 is None:
        return base
    expected_p1 = 1.0 / (1.0 + 10.0 ** ((elo_p2 - elo_p1) / 400.0))
    prob_p1 = round(min(88.0, max(12.0, expected_p1 * 100.0)), 1)
    prob_p2 = round(max(0.0, 100.0 - prob_p1), 1)
    base.update(
        {
            "available": True,
            "elo_p1": elo_p1,
            "elo_p2": elo_p2,
            "prob_p1": prob_p1,
            "prob_p2": prob_p2,
            "pick": "p1" if prob_p1 >= prob_p2 else "p2",
        }
    )
    return base
