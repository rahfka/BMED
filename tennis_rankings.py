"""Classements ATP/WTA officiels pour le shadow tennis.

La v1 BMED retombe sur un Elo factice 1520/1520 quand la source du jour
(live-tennis-api) ne fournit pas de classements : ses pronostics tennis
sont alors des piles ou faces. Ce module récupère les classements
hebdomadaires officiels pour alimenter un modèle « shadow » mesuré en
parallèle, sans changer aucun pick v1.

Sources (vérifiées le 2026-12-16) :
- WTA : API publique officielle api.wtatennis.com, JSON paginé
  (100 joueurs par page, ~1 550 joueuses classées).
- ATP : PDF officiel hebdomadaire protennislive.com (classement complet,
  ~2 340 joueurs), parsé avec pypdf si disponible.

Historique : la première version lisait les CSV du projet Sackmann sur
GitHub ; ces dépôts renvoient 404 depuis août 2026, le shadow était donc
silencieusement indisponible. D'où le log de couverture ci-dessous :
chaque récupération annonce combien de joueurs ATP et WTA ont été lus,
pour qu'une source morte ne passe plus inaperçue.

Tout échec (réseau, format, pypdf absent) dégrade proprement :
classements partiels ou vides, shadow marqué indisponible pour les
joueurs non trouvés, v1 inchangée.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

WTA_RANKINGS_URL = (
    "https://api.wtatennis.com/tennis/players/ranked"
    "?page={page}&pageSize=100&type=rankSingles&sort=asc&name=&metric=SINGLES"
)
ATP_RANKINGS_PDF_URL = (
    "https://www.protennislive.com/posting/ramr/singles_entry_numerical.pdf"
)

_RANKINGS_CACHE: dict[str, int] | None = None

# Ligne du PDF ATP : « 417  Moriya, Hiroki (JPN) 119 0 0 0280 119 »
# La nationalité est parfois absente (ex. Medvedev).
_ATP_LINE_RE = re.compile(
    r"^(\d{1,4})\s+(.+?),\s*(.+?)\s+(?:\([A-Z]{3}\)\s+)?\d", re.M
)


def normalize_player_name(text: Any) -> str:
    """Minuscules, sans accents, espaces simples (même esprit que journal)."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_wta_rankings(rows: Any) -> dict[str, int]:
    """Lignes JSON de l'API WTA -> {nom normalisé « prenom nom »: rang}."""
    out: dict[str, int] = {}
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        player = row.get("player") or {}
        name = normalize_player_name(player.get("fullName"))
        try:
            rank = int(row.get("ranking") or 0)
        except (TypeError, ValueError):
            continue
        if name and rank > 0:
            out[name] = rank
    return out


def parse_atp_rankings_text(text: str) -> dict[str, int]:
    """Texte extrait du PDF ATP -> {nom normalisé « prenom nom »: rang}."""
    out: dict[str, int] = {}
    for match in _ATP_LINE_RE.finditer(text or ""):
        try:
            rank = int(match.group(1))
        except ValueError:
            continue
        last = match.group(2).strip()
        first = match.group(3).strip()
        name = normalize_player_name(f"{first} {last}")
        if name and rank > 0:
            out[name] = rank
    return out


def find_rank(name: Any, rankings: dict[str, int]) -> int | None:
    """Apparie un nom de joueur au classement.

    Essaie : nom complet normalisé, nom inversé (« nom prenom »),
    initiale + nom de famille si elle désigne un seul joueur classé
    (live-tennis-api donne souvent « H. Moriya »), puis nom de famille
    seul s'il est unique dans le classement.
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
    if len(parts) == 2 and len(parts[0]) == 1:
        initial, surname = parts
        candidates = [
            rank
            for player_name, rank in rankings.items()
            if player_name.split(" ")[-1] == surname
            and player_name.split(" ")[0].startswith(initial)
        ]
        # L'initiale fait foi : si elle ne désigne personne, ne pas
        # retomber sur le nom de famille seul (elle le contredirait).
        if len(candidates) == 1:
            return candidates[0]
        return None
    surname = parts[-1] if parts else ""
    matches = [r for n, r in rankings.items() if n.split(" ")[-1] == surname]
    if len(matches) == 1:
        return matches[0]
    return None


def _fetch_wta(client: Any) -> dict[str, int]:
    rankings: dict[str, int] = {}
    for page in range(30):
        rows = client.get(WTA_RANKINGS_URL.format(page=page)).json()
        parsed = parse_wta_rankings(rows)
        if not parsed:
            break
        rankings.update(parsed)
        if not isinstance(rows, list) or len(rows) < 100:
            break
    return rankings


def _fetch_atp(client: Any) -> dict[str, int]:
    try:
        from pypdf import PdfReader
    except Exception:
        print("[SHADOW] pypdf absent : classements ATP ignorés (WTA seule).")
        return {}
    import io

    content = client.get(ATP_RANKINGS_PDF_URL).content
    reader = PdfReader(io.BytesIO(content))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    return parse_atp_rankings_text(text)


def fetch_rankings(client: Any = None, timeout: float = 30.0) -> dict[str, int]:
    """Récupère ATP + WTA. Retourne {} en cas d'échec (jamais d'exception)."""
    global _RANKINGS_CACHE
    if _RANKINGS_CACHE is not None:
        return _RANKINGS_CACHE
    rankings: dict[str, int] = {}
    try:
        import httpx

        own_client = client is None
        client = client or httpx.Client(
            timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            try:
                wta = _fetch_wta(client)
            except Exception as exc:
                print(f"[SHADOW] Classements WTA indisponibles : {exc}")
                wta = {}
            try:
                atp = _fetch_atp(client)
            except Exception as exc:
                print(f"[SHADOW] Classements ATP indisponibles : {exc}")
                atp = {}
            rankings.update(atp)
            rankings.update(wta)
            print(
                f"[SHADOW] Classements récupérés : ATP {len(atp)} joueurs, "
                f"WTA {len(wta)} joueuses."
            )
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
