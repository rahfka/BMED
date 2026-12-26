import hashlib
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from journal import append_predictions_to_journal, football_match_id, read_journal, tennis_match_id
from metrics import compact_summary
from tennis_rankings import compute_shadow

BASE_DIR = Path(__file__).resolve().parent
PREDICTIONS_FILE = str(BASE_DIR / "predictions.json")
JOURNAL_FILE = BASE_DIR / "history" / "predictions.jsonl"
BOT_NAME = "bmed"
BRAINBOT_BOT_TOKEN = (os.getenv("BRAINBOT_BOT_TOKEN") or "").strip()
LIVE_TENNIS_URL = "https://live-tennis-api.com/api/v2/matches"
ESPN_TENNIS_URLS = [
    ("ATP", "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"),
    ("WTA", "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"),
]


def _normalize_brainbot_url(raw_url: str | None) -> str:
    cleaned = (raw_url or "https://brainbot-wknq.onrender.com").strip().rstrip("/")
    for suffix in (
        "/api/predictions",
        "/api/report",
        "/api/bots/request-key",
        "/api/keys",
    ):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
    return cleaned


BRAINBOT_URL = _normalize_brainbot_url(os.getenv("BRAINBOT_URL"))
BRAIN_TOKEN = (
    os.getenv("BRAIN_TOKEN")
    or os.getenv("ORCHESTRATOR_SECRET")
    or os.getenv("API_SECRET")
    or ""
).strip()

ALLOW_TEST_FALLBACK = (os.getenv("ALLOW_TEST_FALLBACK") or "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_str() -> str:
    return _utc_now().strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_iso_utc(raw_dt: str | None) -> datetime | None:
    if not raw_dt:
        return None
    s = str(raw_dt).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _normalize_iso_utc(raw_dt: str | None) -> str:
    dt = _parse_iso_utc(raw_dt)
    if dt is not None:
        return dt.isoformat()
    return str(raw_dt or "").strip()


def _is_valid_participant_name(name: str | None) -> bool:
    cleaned = str(name or "").strip()
    if len(cleaned) < 2:
        return False
    upper = cleaned.upper()
    invalid_tokens = {"TBD", "TBA", "BYE", "UNKNOWN", "N/A", "NULL", "NONE", "QUALIFIER", "WINNER"}
    if upper in invalid_tokens:
        return False
    if any(tok in upper.split() for tok in {"TBD", "TBA"}):
        return False
    return True


def _is_upcoming_or_live(kickoff_utc: str | None, grace_hours: float = 3.0) -> bool:
    dt = _parse_iso_utc(kickoff_utc)
    if dt is None:
        return True
    cutoff = _utc_now() - timedelta(hours=grace_hours)
    return dt >= cutoff


def _build_auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if BRAINBOT_BOT_TOKEN:
        # Token par bot : requis pour les clés du coffre brainbot
        # (le secret partagé y est refusé) ; accepté aussi sur
        # /api/predictions et /api/report pour le bot bmed.
        headers["X-Bot-Token"] = BRAINBOT_BOT_TOKEN
    if BRAIN_TOKEN:
        headers["Authorization"] = f"Bearer {BRAIN_TOKEN}"
        headers["X-Orchestrator-Secret"] = BRAIN_TOKEN
        headers["X-Brain-Token"] = BRAIN_TOKEN
    return headers


def _extract_key_from_response(data: Any, candidate_names: list[str]) -> str:
    if not isinstance(data, dict):
        return ""

    lower_candidates = {name.lower() for name in candidate_names}

    def _walk(obj: Any) -> str:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if (
                    isinstance(k, str)
                    and k.lower() in lower_candidates
                    and isinstance(v, str)
                    and v.strip()
                ):
                    return v.strip()
            for v in obj.values():
                found = _walk(v)
                if found:
                    return found
        elif isinstance(obj, list):
            for item in obj:
                found = _walk(item)
                if found:
                    return found
        return ""

    return _walk(data)


def request_api_key_from_brainbot(
    client: httpx.Client,
    key_name: str,
    env_fallbacks: list[str],
) -> str:
    headers = _build_auth_headers()
    candidate_names = [key_name, *env_fallbacks, "api_key", "key", "value", "secret"]

    if BRAINBOT_URL:
        endpoints_and_payloads: list[tuple[str, dict[str, Any]]] = [
            (
                f"{BRAINBOT_URL}/api/bots/request-key",
                {"bot": BOT_NAME, "key_name": key_name, "service": key_name},
            ),
            (
                f"{BRAINBOT_URL}/api/keys",
                {"bot": BOT_NAME, "key_name": key_name, "service": key_name},
            ),
        ]

        for url, payload in endpoints_and_payloads:
            try:
                resp = client.post(url, headers=headers, json=payload, timeout=15.0)
                if 200 <= resp.status_code < 300:
                    key_val = _extract_key_from_response(resp.json(), candidate_names)
                    if key_val:
                        print(f"[BMED] Clé '{key_name}' récupérée depuis BrainBot.")
                        return key_val
            except Exception as exc:
                print(f"[BMED] Impossible de récupérer '{key_name}' via {url} : {exc}")

    for env_var in env_fallbacks:
        val = (os.getenv(env_var) or "").strip()
        if val:
            print(f"[BMED] Clé '{key_name}' chargée depuis l'environnement ({env_var}).")
            return val

    return ""


def _poisson_pmf(k: int, lam: float) -> float:
    if lam < 0:
        return 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _strip_accents_and_punct(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", no_accents.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _team_lookup_keys(team_obj: dict[str, Any], fallback_name: str = "") -> list[str]:
    raw_names = [
        str(team_obj.get("name") or ""),
        str(team_obj.get("shortName") or ""),
        str(team_obj.get("tla") or ""),
        fallback_name,
    ]
    stop_words = {
        "fc",
        "afc",
        "cf",
        "sc",
        "ac",
        "as",
        "rc",
        "cd",
        "ud",
        "sd",
        "ssc",
        "fbc",
        "sv",
        "vfb",
        "fsv",
        "tsg",
        "rb",
        "ogc",
        "los",
        "stade",
        "olympique",
        "athletic",
        "atletico",
        "deportivo",
        "real",
        "club",
        "united",
        "city",
        "town",
        "rovers",
        "wanderers",
        "albion",
        "athletic",
        "hotspur",
        "county",
        "borough",
        "argyle",
        "latics",
        "forest",
        "villa",
        "palace",
        "wednesday",
        "north",
        "south",
        "east",
        "west",
    }
    keys: list[str] = []
    seen: set[str] = set()

    for rn in raw_names:
        norm = _strip_accents_and_punct(rn)
        if norm and norm not in seen:
            seen.add(norm)
            keys.append(norm)
        tokens = [tok for tok in norm.split() if tok not in stop_words and len(tok) >= 2]
        if tokens:
            joined = " ".join(tokens)
            if joined not in seen:
                seen.add(joined)
                keys.append(joined)
            first_tok = tokens[0]
            if len(first_tok) >= 3 and first_tok not in seen:
                seen.add(first_tok)
                keys.append(first_tok)

    return keys


def _match_team_stats(
    team_map: dict[str, dict[str, float]],
    team_obj: dict[str, Any],
    fallback_name: str,
) -> dict[str, float] | None:
    if not team_map:
        return None
    keys = _team_lookup_keys(team_obj, fallback_name)
    for k in keys:
        if k in team_map:
            return team_map[k]
    for k in keys:
        if len(k) >= 4:
            for map_key, stats in team_map.items():
                if len(map_key) >= 4 and (k in map_key or map_key in k):
                    return stats
    return None


def _pseudo_team_offset(team_name: str) -> float:
    digest = hashlib.sha256(_strip_accents_and_punct(team_name).encode("utf-8")).hexdigest()
    val = int(digest[:8], 16) / 0xFFFFFFFF
    return round((val - 0.5) * 0.24, 3)


def _competition_goal_profile(competition: str) -> tuple[float, float, float]:
    c = (competition or "").lower()
    if any(k in c for k in ("bundesliga", "eredivisie")):
        return (1.05, 1.05, 1.15)
    if any(k in c for k in ("champions", "europa", "conference")):
        return (1.00, 1.04, 1.25)
    if any(k in c for k in ("ligue 1", "serie a", "la liga", "premier league", "championship")):
        return (0.96, 1.05, 1.35)
    return (0.95, 1.04, 1.30)


def recalibrate_draw_probs(
    prob_home: float, prob_draw: float, prob_away: float
) -> dict[str, Any]:
    """Shadow football : recalibre la probabilité de nul vers la fréquence réelle.

    Mesure du 19/12/2026 : v1 annonce en moyenne 0,359 de nul sur
    670 pronostics, contre ~0,25 de nuls réels dans les championnats
    suivis. Le shadow ramène la probabilité de nul vers 0,25
    (``0,4 × p_nul + 0,6 × 0,25``) et renormalise domicile/extérieur
    au prorata. Il est journalisé à côté de v1 sans changer ni le
    pick publié ni l'envoi brainbot. Activation seulement si, sur
    ≥ 200 matchs réglés couverts, son Brier 1X2 bat v1 d'au moins
    0,01 (critère suivi par metrics.py).
    """
    ph = _clamp(float(prob_home), 0.0, 1.0)
    pd = _clamp(float(prob_draw), 0.0, 1.0)
    pa = _clamp(float(prob_away), 0.0, 1.0)
    total = ph + pd + pa
    if total <= 0:
        return {"model": "shadow_draw_v1", "available": False}
    ph, pd, pa = ph / total, pd / total, pa / total
    new_draw = 0.4 * pd + 0.6 * 0.25
    rest = ph + pa
    if rest <= 0:
        new_home = new_away = (1.0 - new_draw) / 2.0
    else:
        scale = (1.0 - new_draw) / rest
        new_home, new_away = ph * scale, pa * scale
    best = max(
        (("1", new_home), ("N", new_draw), ("2", new_away)),
        key=lambda item: item[1],
    )[0]
    return {
        "model": "shadow_draw_v1",
        "available": True,
        "home": round(new_home, 4),
        "draw": round(new_draw, 4),
        "away": round(new_away, 4),
        "pick": best,
    }


def _compute_football_prediction(
    home: str,
    away: str,
    competition: str = "",
    status: str = "SCHEDULED",
    kickoff_utc: str = "",
    home_strength_raw: float | None = None,
    away_strength_raw: float | None = None,
    home_attack_xg: float | None = None,
    away_attack_xg: float | None = None,
    home_defense_xg: float | None = None,
    away_defense_xg: float | None = None,
    source_match_id: Any = None,
    source: str = "football-data.org",
) -> dict[str, Any]:
    goal_scale, home_adv, draw_mult = _competition_goal_profile(competition)

    has_real_metrics = any(
        v is not None
        for v in (
            home_strength_raw,
            away_strength_raw,
            home_attack_xg,
            away_attack_xg,
            home_defense_xg,
            away_defense_xg,
        )
    )

    home_offset = _pseudo_team_offset(home)
    away_offset = _pseudo_team_offset(away)

    if home_attack_xg is not None and away_defense_xg is not None:
        xg_home = _clamp(
            (0.55 * float(home_attack_xg) + 0.45 * float(away_defense_xg)) * home_adv * goal_scale,
            0.40,
            3.20,
        )
    elif home_strength_raw is not None:
        s_h = _clamp(float(home_strength_raw), 0.65, 1.85)
        xg_home = _clamp(1.15 * s_h * home_adv * goal_scale, 0.40, 3.20)
    else:
        xg_home = _clamp((1.12 + home_offset) * home_adv * goal_scale, 0.55, 2.40)

    if away_attack_xg is not None and home_defense_xg is not None:
        xg_away = _clamp(
            (0.55 * float(away_attack_xg) + 0.45 * float(home_defense_xg)) * goal_scale,
            0.30,
            2.90,
        )
    elif away_strength_raw is not None:
        s_a = _clamp(float(away_strength_raw), 0.65, 1.85)
        xg_away = _clamp(1.05 * s_a * goal_scale, 0.30, 2.90)
    else:
        xg_away = _clamp((1.04 + away_offset) * goal_scale, 0.45, 2.25)

    xg_home = round(xg_home, 2)
    xg_away = round(xg_away, 2)

    xg_diff = abs(xg_home - xg_away)
    total_xg = xg_home + xg_away
    parity_draw_boost = 1.0 + max(0.0, (0.75 - xg_diff) * 0.75)
    low_scoring_boost = 1.0 + max(0.0, (2.40 - total_xg) * 0.22)

    max_goals = 7
    p_home_raw = 0.0
    p_draw_raw = 0.0
    p_away_raw = 0.0
    p_over_25 = 0.0

    for gh in range(max_goals + 1):
        ph = _poisson_pmf(gh, xg_home)
        for ga in range(max_goals + 1):
            pa = _poisson_pmf(ga, xg_away)
            p_cell = ph * pa
            if gh > ga:
                p_home_raw += p_cell
            elif gh == ga:
                score_weight = 1.22 if gh <= 1 else (1.08 if gh == 2 else 0.90)
                p_draw_raw += p_cell * draw_mult * parity_draw_boost * low_scoring_boost * score_weight
            else:
                p_away_raw += p_cell
            if (gh + ga) >= 3:
                p_over_25 += p_cell

    total_raw = p_home_raw + p_draw_raw + p_away_raw
    if total_raw <= 0:
        prob_h_exact, prob_d_exact, prob_a_exact = 0.36, 0.30, 0.34
    else:
        prob_h_exact = p_home_raw / total_raw
        prob_d_exact = p_draw_raw / total_raw
        prob_a_exact = p_away_raw / total_raw

    home_win = round(prob_h_exact * 100.0, 1)
    draw_prob = round(prob_d_exact * 100.0, 1)
    away_win = round(max(0.0, 100.0 - home_win - draw_prob), 1)

    close_match_bonus = 0.015 if xg_diff <= 0.25 else 0.0
    effective_draw = prob_d_exact + close_match_bonus

    sorted_exact = sorted([prob_h_exact, prob_d_exact, prob_a_exact], reverse=True)
    margin_pct = (sorted_exact[0] - sorted_exact[1]) * 100.0
    quality_factor = 1.0 if has_real_metrics else 0.85
    max_cap = 84.0 if has_real_metrics else 62.0
    min_floor = 25.0

    if effective_draw >= prob_h_exact and effective_draw >= prob_a_exact and prob_d_exact >= 0.24:
        raw_rel = (prob_d_exact * 100.0) * quality_factor + min(5.0, margin_pct * 0.35)
        rel = round(_clamp(raw_rel, min_floor, max_cap), 1)
        pick = "N (Match nul)"
    elif prob_h_exact >= prob_a_exact:
        raw_rel = (prob_h_exact * 100.0) * quality_factor + min(6.0, margin_pct * 0.35)
        rel = round(_clamp(raw_rel, min_floor, max_cap), 1)
        pick = f"1 ({home})"
    else:
        raw_rel = (prob_a_exact * 100.0) * quality_factor + min(6.0, margin_pct * 0.35)
        rel = round(_clamp(raw_rel, min_floor, max_cap), 1)
        pick = f"2 ({away})"

    over_25_pct = round(_clamp(p_over_25 * 100.0, 15.0, 82.0 if has_real_metrics else 68.0), 1)
    under_25_pct = round(max(0.0, 100.0 - over_25_pct), 1)
    if over_25_pct >= under_25_pct:
        goals_pick = "Plus de 2.5 buts"
        goals_rel = round(_clamp(over_25_pct * quality_factor, 25.0, 82.0), 1)
    else:
        goals_pick = "Moins de 2.5 buts"
        goals_rel = round(_clamp(under_25_pct * quality_factor, 25.0, 82.0), 1)

    iso_kickoff = _normalize_iso_utc(kickoff_utc)

    return {
        "sport": "football",
        "match_id": football_match_id(
            source_match_id=source_match_id,
            competition=competition,
            home=home,
            away=away,
            kickoff_utc=iso_kickoff,
        ),
        "source": source,
        "source_match_id": source_match_id,
        "competition": competition or "Football",
        "home": home,
        "away": away,
        "match": f"{home} vs {away}",
        "status": status,
        "kickoff_utc": iso_kickoff,
        "start_time": iso_kickoff,
        "prediction": pick,
        "reliability": rel,
        # Shadow nul recalibré : journalisé seulement, ne change ni
        # le pick v1 ni l'envoi brainbot (voir recalibrate_draw_probs).
        "shadow_foot": recalibrate_draw_probs(
            prob_h_exact, prob_d_exact, prob_a_exact
        ),
        "data_quality": "standings_stats" if has_real_metrics else "baseline_no_stats",
        "goals_prediction": goals_pick,
        "goals_reliability": goals_rel,
        "details": {
            "home_win": home_win,
            "draw": draw_prob,
            "away_win": away_win,
            "xg_home": xg_home,
            "xg_away": xg_away,
            "over_2_5": over_25_pct,
            "under_2_5": under_25_pct,
        },
    }


def _rank_to_elo(rank_val: Any) -> int | None:
    try:
        r = int(rank_val)
        if r <= 0:
            return None
        return int(_clamp(1920.0 - math.log2(r + 1) * 62.0, 1320.0, 1920.0))
    except (TypeError, ValueError):
        return None


def _compute_tennis_prediction(
    player1: str,
    player2: str,
    tournament: str = "ATP/WTA",
    kickoff_utc: str = "",
    elo_p1_raw: int | None = None,
    elo_p2_raw: int | None = None,
    source: str = "tennis",
    source_match_id: Any = None,
) -> dict[str, Any]:
    has_real_elo = elo_p1_raw is not None and elo_p2_raw is not None

    if has_real_elo:
        elo_p1 = int(_clamp(float(elo_p1_raw), 1100.0, 2400.0))
        elo_p2 = int(_clamp(float(elo_p2_raw), 1100.0, 2400.0))
        expected_p1 = 1.0 / (1.0 + 10.0 ** ((elo_p2 - elo_p1) / 400.0))
        prob_p1 = round(_clamp(expected_p1 * 100.0, 12.0, 88.0), 1)
        prob_p2 = round(max(0.0, 100.0 - prob_p1), 1)
    else:
        elo_p1 = 1520
        elo_p2 = 1520
        prob_p1 = 50.0
        prob_p2 = 50.0

    if prob_p1 >= prob_p2:
        winner_pick = f"Victoire {player1}"
        winner_rel = round(_clamp(prob_p1 * (1.0 if has_real_elo else 0.85), 35.0, 86.0), 1)
    else:
        winner_pick = f"Victoire {player2}"
        winner_rel = round(_clamp(prob_p2 * (1.0 if has_real_elo else 0.85), 35.0, 86.0), 1)

    diff_prob = abs(prob_p1 - prob_p2)
    if not has_real_elo:
        sets_pick = "3 sets"
        sets_rel = 52.0
    elif diff_prob >= 24.0:
        sets_pick = "2 sets secs"
        sets_rel = round(_clamp(55.0 + diff_prob * 0.50, 55.0, 76.0), 1)
    else:
        sets_pick = "3 sets"
        sets_rel = round(_clamp(53.0 + (24.0 - diff_prob) * 0.40, 53.0, 68.0), 1)

    iso_kickoff = _normalize_iso_utc(kickoff_utc)

    return {
        "sport": "tennis",
        "match_id": tennis_match_id(
            source=source,
            player1=player1,
            player2=player2,
            kickoff_utc=iso_kickoff,
            tournament=tournament,
        ),
        "source": source,
        "source_match_id": source_match_id,
        "competition": tournament or "ATP/WTA",
        "player1": player1,
        "player2": player2,
        "match": f"{player1} vs {player2}",
        "kickoff_utc": iso_kickoff,
        "start_time": iso_kickoff,
        "prediction": winner_pick,
        "reliability": winner_rel,
        "data_quality": "rank_elo" if has_real_elo else "estimated_no_rank",
        "sets_prediction": sets_pick,
        "sets_reliability": sets_rel,
        "details": {
            "elo_p1": elo_p1,
            "elo_p2": elo_p2,
            "prob_p1": prob_p1,
            "prob_p2": prob_p2,
        },
        # Shadow v2 (classements réels ATP/WTA) : mesuré en parallèle
        # dans le journal, ne change ni le pick v1 ni l'envoi brainbot.
        "shadow": compute_shadow(player1, player2, _rank_to_elo),
    }


def _form_bonus(form_str: str | None) -> float:
    if not form_str:
        return 0.0
    tokens = [t.strip().upper() for t in str(form_str).replace(",", " ").split() if t.strip()]
    if not tokens:
        return 0.0
    recent = tokens[-5:]
    pts = sum(3.0 if t == "W" else (1.0 if t == "D" else 0.0) for t in recent)
    avg_pts = pts / len(recent)
    return _clamp((avg_pts - 1.35) * 0.10, -0.15, 0.15)


def _fetch_competition_team_metrics(
    client: httpx.Client,
    football_key: str,
    comp_code: str,
    cache: dict[str, dict[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    if comp_code in cache:
        return cache[comp_code]

    team_map: dict[str, dict[str, float]] = {}
    try:
        resp = client.get(
            f"https://api.football-data.org/v4/competitions/{comp_code}/standings",
            headers={"X-Auth-Token": football_key},
            timeout=15.0,
        )
        if resp.status_code != 200:
            cache[comp_code] = team_map
            return team_map

        payload = resp.json() if isinstance(resp.json(), dict) else {}
        standings = payload.get("standings") or []
        for st in standings:
            if not isinstance(st, dict):
                continue
            st_type = str(st.get("type") or "TOTAL").upper()
            if st_type not in {"TOTAL", "HOME", "AWAY"}:
                continue
            for row in st.get("table") or []:
                if not isinstance(row, dict):
                    continue
                team_obj = row.get("team") or {}
                played = max(1, int(row.get("playedGames") or 1))
                gf = float(row.get("goalsFor") or 0.0)
                ga = float(row.get("goalsAgainst") or 0.0)
                pos = int(row.get("position") or 10)
                attack_pg = _clamp(gf / played, 0.45, 3.10)
                defense_pg = _clamp(ga / played, 0.40, 2.80)
                pos_factor = _clamp(1.22 - (pos - 1) * 0.025, 0.75, 1.25)
                form_adj = _form_bonus(row.get("form"))
                strength = _clamp(pos_factor + form_adj, 0.70, 1.55)

                entry = {
                    "strength": round(strength, 3),
                    "attack_xg": round(attack_pg, 3),
                    "defense_xg": round(defense_pg, 3),
                }
                for key in _team_lookup_keys(team_obj):
                    if key and key not in team_map:
                        team_map[key] = entry
    except Exception as exc:
        print(f"[BMED] Classement {comp_code} indisponible : {exc}")

    cache[comp_code] = team_map
    return team_map


def _fetch_football_matches(client: httpx.Client, football_key: str) -> list[dict[str, Any]]:
    if not football_key:
        print("[BMED] Aucune clé football disponible.")
        return []

    now = _utc_now()
    date_from = now.strftime("%Y-%m-%d")
    date_to = (now + timedelta(days=4)).strftime("%Y-%m-%d")

    try:
        resp = client.get(
            "https://api.football-data.org/v4/matches",
            params={"dateFrom": date_from, "dateTo": date_to},
            headers={"X-Auth-Token": football_key},
            timeout=15.0,
        )
        if resp.status_code != 200:
            print(f"[BMED] football-data.org statut {resp.status_code} : {resp.text[:200]}")
            return []

        payload = resp.json() if isinstance(resp.json(), dict) else {}
        matches = payload.get("matches") or []
        results: list[dict[str, Any]] = []
        seen_matches: set[str] = set()
        standings_cache: dict[str, dict[str, dict[str, float]]] = {}

        for m in matches:
            if not isinstance(m, dict):
                continue
            status = str(m.get("status") or "SCHEDULED").upper()
            if status in {"FINISHED", "CANCELLED", "POSTPONED", "SUSPENDED", "AWARDED"}:
                continue

            home_obj = m.get("homeTeam") or {}
            away_obj = m.get("awayTeam") or {}
            home = str(home_obj.get("shortName") or home_obj.get("name") or "").strip()
            away = str(away_obj.get("shortName") or away_obj.get("name") or "").strip()
            if not _is_valid_participant_name(home) or not _is_valid_participant_name(away):
                continue

            utc_date = str(m.get("utcDate") or "")
            if not _is_upcoming_or_live(utc_date, grace_hours=2.5):
                continue

            match_key = f"{home.lower()}::{away.lower()}"
            if match_key in seen_matches:
                continue
            seen_matches.add(match_key)

            comp_obj = m.get("competition") or {}
            comp = str(comp_obj.get("name") or "Football").strip()
            comp_code = str(comp_obj.get("code") or "").strip()

            h_stats: dict[str, float] | None = None
            a_stats: dict[str, float] | None = None
            if comp_code and len(standings_cache) < 15:
                comp_teams = _fetch_competition_team_metrics(
                    client, football_key, comp_code, standings_cache
                )
                h_stats = _match_team_stats(comp_teams, home_obj, home)
                a_stats = _match_team_stats(comp_teams, away_obj, away)

            pred = _compute_football_prediction(
                home=home,
                away=away,
                competition=comp,
                status=status,
                kickoff_utc=utc_date,
                home_strength_raw=h_stats["strength"] if h_stats else None,
                away_strength_raw=a_stats["strength"] if a_stats else None,
                home_attack_xg=h_stats["attack_xg"] if h_stats else None,
                away_attack_xg=a_stats["attack_xg"] if a_stats else None,
                home_defense_xg=h_stats["defense_xg"] if h_stats else None,
                away_defense_xg=a_stats["defense_xg"] if a_stats else None,
                source_match_id=m.get("id"),
            )
            results.append(pred)

            if len(results) >= 40:
                break

        print(f"[BMED] {len(results)} match(s) de football récupéré(s).")
        return results
    except Exception as exc:
        print(f"[BMED] Erreur récupération football : {exc}")
        return []


def _fetch_espn_tennis_matches(client: httpx.Client) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    seen_matches: set[str] = set()

    for tour_label, url in ESPN_TENNIS_URLS:
        for day_offset in range(4):
            try:
                day = (_utc_now() + timedelta(days=day_offset)).strftime("%Y%m%d")
                resp = client.get(url, params={"dates": day}, headers={"Accept": "application/json"}, timeout=15.0)
                if resp.status_code != 200:
                    print(f"[BMED] ESPN Tennis {tour_label} statut {resp.status_code}")
                    continue

                data = resp.json() if isinstance(resp.json(), dict) else {}
                events = data.get("events") or []

                for ev in events:
                    if not isinstance(ev, dict):
                        continue
                    ev_name = str(ev.get("name") or tour_label).strip()
                    ev_date = str(ev.get("date") or "")
                    groupings = ev.get("groupings") or []
                    competitions: list[dict[str, Any]] = []
                    for grp in groupings:
                        if isinstance(grp, dict) and isinstance(grp.get("competitions"), list):
                            competitions.extend([c for c in grp["competitions"] if isinstance(c, dict)])
                    if isinstance(ev.get("competitions"), list):
                        competitions.extend([c for c in ev["competitions"] if isinstance(c, dict)])

                    for comp in competitions:
                        status_state = str(
                            ((comp.get("status") or {}).get("type") or {}).get("state") or ""
                        ).lower()
                        if status_state == "post":
                            continue

                        competitors = comp.get("competitors") or []
                        if len(competitors) < 2:
                            continue

                        c0 = competitors[0]
                        c1 = competitors[1]
                        p1 = str(
                            ((c0.get("athlete") or {}).get("displayName"))
                            or ((c0.get("team") or {}).get("displayName"))
                            or ""
                        ).strip()
                        p2 = str(
                            ((c1.get("athlete") or {}).get("displayName"))
                            or ((c1.get("team") or {}).get("displayName"))
                            or ""
                        ).strip()
                        if not _is_valid_participant_name(p1) or not _is_valid_participant_name(p2):
                            continue

                        comp_date = str(comp.get("date") or ev_date or "")
                        if not _is_upcoming_or_live(comp_date, grace_hours=2.5):
                            continue

                        match_key = f"{p1.lower()}::{p2.lower()}"
                        if match_key in seen_matches:
                            continue
                        seen_matches.add(match_key)

                        rank1 = (c0.get("curatedRank") or {}).get("current") or c0.get("rank")
                        rank2 = (c1.get("curatedRank") or {}).get("current") or c1.get("rank")
                        elo1 = _rank_to_elo(rank1)
                        elo2 = _rank_to_elo(rank2)

                        parsed.append(
                            _compute_tennis_prediction(
                                player1=p1,
                                player2=p2,
                                tournament=f"{tour_label} · {ev_name}",
                                kickoff_utc=comp_date,
                                elo_p1_raw=elo1,
                                elo_p2_raw=elo2,
                                source=f"espn-{tour_label.lower()}",
                                source_match_id=comp.get("id"),
                            )
                        )
                        if len(parsed) >= 30:
                            print(f"[BMED] {len(parsed)} match(s) de tennis récupéré(s) via ESPN.")
                            return parsed
            except Exception as exc:
                print(f"[BMED] Erreur ESPN Tennis {tour_label} : {exc}")

    if parsed:
        print(f"[BMED] {len(parsed)} match(s) de tennis récupéré(s) via ESPN.")
    else:
        print("[BMED] ESPN Tennis : aucun match ATP/WTA actif ou à venir aujourd'hui.")
    return parsed


def _extract_player_name(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        if isinstance(val.get("players"), list):
            names: list[str] = []
            for pl in val["players"]:
                if isinstance(pl, dict):
                    n = str(pl.get("name") or pl.get("full_name") or pl.get("player_name") or "").strip()
                    if n:
                        names.append(n)
                elif isinstance(pl, str) and pl.strip():
                    names.append(pl.strip())
            if names:
                return " / ".join(names)
        for k in ("name", "full_name", "short_name", "player", "player_name", "title"):
            if isinstance(val.get(k), str) and val[k].strip():
                return val[k].strip()
    return ""


def _extract_tournament_name(item: dict[str, Any], default_tour: str = "ATP/WTA") -> str:
    tour_obj = item.get("tournament")
    if isinstance(tour_obj, dict):
        for k in ("name", "title", "competition"):
            if isinstance(tour_obj.get(k), str) and tour_obj[k].strip():
                return tour_obj[k].strip()
    elif isinstance(tour_obj, str) and tour_obj.strip():
        return tour_obj.strip()

    for k in ("tournament_name", "competition", "league", "_tournament"):
        if isinstance(item.get(k), str) and item[k].strip():
            return item[k].strip()

    return default_tour


def _extract_kickoff_from_tennis_item(item: dict[str, Any], date_iso: str) -> str:
    for k in ("start_time", "kickoff_utc", "date_time", "datetime", "commence_time", "utc_date"):
        val = item.get(k)
        if isinstance(val, str) and val.strip():
            return _normalize_iso_utc(val)

    raw_date = str(item.get("date") or date_iso).strip()
    raw_time = str(item.get("time") or item.get("start_hour") or "").strip()
    if raw_date and raw_time:
        return _normalize_iso_utc(f"{raw_date}T{raw_time}")
    if raw_date:
        return _normalize_iso_utc(raw_date)
    return ""


def _extract_tennis_items(data: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    def _collect(node: Any, tournament_hint: str = "ATP/WTA") -> None:
        if isinstance(node, list):
            for entry in node:
                _collect(entry, tournament_hint)
        elif isinstance(node, dict):
            tour = _extract_tournament_name(node, tournament_hint)
            has_p1 = bool(_extract_player_name(
                node.get("player1")
                or node.get("event_first_player")
                or node.get("home")
                or node.get("home_team")
                or node.get("p1")
                or node.get("first_player")
            ))
            has_p2 = bool(_extract_player_name(
                node.get("player2")
                or node.get("event_second_player")
                or node.get("away")
                or node.get("away_team")
                or node.get("p2")
                or node.get("second_player")
            ))

            if has_p1 and has_p2:
                copy_item = dict(node)
                copy_item["_tournament"] = tour
                items.append(copy_item)
                return

            for container_key in (
                "matches",
                "result",
                "results",
                "events",
                "fixtures",
                "data",
                "tournaments",
                "games",
            ):
                if container_key in node and node[container_key] is not None:
                    _collect(node[container_key], tour)

    _collect(data)
    return items


def _fetch_live_tennis_api_matches(client: httpx.Client, tennis_key: str) -> list[dict[str, Any]]:
    if not tennis_key:
        return []

    date_iso = _utc_now().strftime("%Y-%m-%d")
    try:
        resp = client.get(
            LIVE_TENNIS_URL,
            params={"api_key": tennis_key, "lang": "en", "date": date_iso},
            headers={"Accept": "application/json"},
            timeout=20.0,
        )
        if resp.status_code != 200:
            print(f"[BMED] Tennis {LIVE_TENNIS_URL} statut {resp.status_code} : {resp.text[:220]}")
            return []

        data = resp.json()
        if isinstance(data, dict) and "credits_remaining" in data:
            print(f"[BMED] Tennis credits_remaining={data['credits_remaining']}")

        raw_items = _extract_tennis_items(data)
        parsed: list[dict[str, Any]] = []
        seen_matches: set[str] = set()

        for item in raw_items:
            status_val = str(item.get("status") or item.get("event_status") or "").lower()
            if any(tok in status_val for tok in ("finished", "ended", "retired", "walkover", "cancelled", "postponed")):
                continue

            p1 = (
                _extract_player_name(item.get("player1"))
                or _extract_player_name(item.get("event_first_player"))
                or _extract_player_name(item.get("home"))
                or _extract_player_name(item.get("home_team"))
                or _extract_player_name(item.get("p1"))
                or _extract_player_name(item.get("first_player"))
            )
            p2 = (
                _extract_player_name(item.get("player2"))
                or _extract_player_name(item.get("event_second_player"))
                or _extract_player_name(item.get("away"))
                or _extract_player_name(item.get("away_team"))
                or _extract_player_name(item.get("p2"))
                or _extract_player_name(item.get("second_player"))
            )
            if not _is_valid_participant_name(p1) or not _is_valid_participant_name(p2):
                continue

            kickoff = _extract_kickoff_from_tennis_item(item, date_iso)
            if not _is_upcoming_or_live(kickoff, grace_hours=2.5):
                continue

            match_key = f"{p1.lower()}::{p2.lower()}"
            if match_key in seen_matches:
                continue
            seen_matches.add(match_key)

            tour = _extract_tournament_name(item, "ATP/WTA")
            rank1 = item.get("player1_rank") or item.get("p1_rank") or item.get("home_rank")
            rank2 = item.get("player2_rank") or item.get("p2_rank") or item.get("away_rank")

            parsed.append(
                _compute_tennis_prediction(
                    player1=p1,
                    player2=p2,
                    tournament=tour,
                    kickoff_utc=kickoff,
                    elo_p1_raw=_rank_to_elo(rank1),
                    elo_p2_raw=_rank_to_elo(rank2),
                    source="live-tennis-api",
                    source_match_id=item.get("id") or item.get("match_id") or item.get("event_key"),
                )
            )

            if len(parsed) >= 30:
                break

        if parsed:
            print(f"[BMED] {len(parsed)} match(s) de tennis récupéré(s) via {LIVE_TENNIS_URL}.")
        return parsed
    except Exception as exc:
        print(f"[BMED] Erreur récupération tennis ({LIVE_TENNIS_URL}) : {exc}")
        return []


LIVETENNISAPI_BASE = "https://api.livetennisapi.com/api/public/v1"


def _lt_surname_set(name: str) -> frozenset[str]:
    """Noms de famille d'un joueur ou d'une équipe de double.

    Même convention que le règlement (settle.py) : les sources
    écrivent tantôt « D. Vega / K. Wehnelt », tantôt les noms
    complets ; le nom de famille est le dénominateur commun stable.
    """
    surnames = set()
    for part in str(name or "").replace("/", " / ").split("/"):
        if "," in part:
            part = part.split(",", 1)[0]
        tokens = _strip_accents_and_punct(part).split()
        if tokens:
            surnames.add(tokens[-1])
    return frozenset(surnames)


def _lt_pair_key(name_a: str, name_b: str) -> str:
    return "::".join(
        sorted(["+".join(sorted(_lt_surname_set(name_a))), "+".join(sorted(_lt_surname_set(name_b)))])
    )


def _livetennisapi_id_map_from_payloads(payloads: list[Any]) -> dict[str, Any]:
    """Construit ``clé paire de surnoms -> id livetennisapi`` (pur, testé).

    Une paire de surnoms portée par deux ids différents est ambiguë :
    elle est retirée plutôt que rattachée au hasard.
    """
    id_map: dict[str, Any] = {}
    ambiguous: set[str] = set()
    for payload in payloads:
        items = []
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            items = payload["data"]
        elif isinstance(payload, list):
            items = payload
        for match in items:
            if not isinstance(match, dict):
                continue
            match_id = match.get("id")
            players = match.get("players") or {}
            p1 = players.get("p1") or {}
            p2 = players.get("p2") or {}
            n1 = str(p1.get("name") or "").strip() if isinstance(p1, dict) else ""
            n2 = str(p2.get("name") or "").strip() if isinstance(p2, dict) else ""
            if match_id is None or not n1 or not n2:
                continue
            key = _lt_pair_key(n1, n2)
            if key in id_map and id_map[key] != match_id:
                ambiguous.add(key)
            else:
                id_map[key] = match_id
    for key in ambiguous:
        id_map.pop(key, None)
    return id_map


def _fetch_livetennisapi_id_map(client: httpx.Client, api_key: str) -> dict[str, Any]:
    """Ids livetennisapi des matchs du jour et du lendemain (gratuit).

    Deux appels gratuits par run (``upcoming`` + ``live``) : l'id
    capturé avant le match permet ensuite de lire son résultat par
    le détail gratuit, sans dépenser le quota d'historique.
    """
    if not api_key:
        return {}
    today = _utc_now().date()
    payloads: list[Any] = []
    for status in ("upcoming", "live"):
        try:
            resp = client.get(
                f"{LIVETENNISAPI_BASE}/matches",
                params={
                    "status": status,
                    "from": today.isoformat(),
                    "to": (today + timedelta(days=1)).isoformat(),
                    "limit": 200,
                },
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                },
                timeout=20.0,
            )
            if resp.status_code == 200 and isinstance(resp.json(), dict):
                payloads.append(resp.json())
            else:
                print(
                    f"[BMED] livetennisapi {status} statut {resp.status_code} : "
                    "ids non capturés pour ce run."
                )
        except Exception as exc:
            print(f"[BMED] Erreur livetennisapi ({status}) : {exc}")
    id_map = _livetennisapi_id_map_from_payloads(payloads)
    if id_map:
        print(f"[BMED] livetennisapi : {len(id_map)} id(s) de match capturé(s).")
    return id_map


def _attach_livetennisapi_ids(
    predictions: list[dict[str, Any]], id_map: dict[str, Any]
) -> int:
    """Rattache l'id livetennisapi aux pronostics tennis (pur, testé)."""
    attached = 0
    for pred in predictions:
        if str(pred.get("sport") or "") != "tennis":
            continue
        p1 = str(pred.get("player1") or pred.get("home") or "")
        p2 = str(pred.get("player2") or pred.get("away") or "")
        match_id = id_map.get(_lt_pair_key(p1, p2))
        if match_id is not None:
            pred["livetennisapi_id"] = match_id
            attached += 1
    return attached


def _fetch_tennis_matches(client: httpx.Client, tennis_key: str) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    seen_pairs: set[str] = set()

    for source_list in (
        _fetch_espn_tennis_matches(client),
        _fetch_live_tennis_api_matches(client, tennis_key),
    ):
        for item in source_list:
            p1 = str(item.get("player1") or "").strip()
            p2 = str(item.get("player2") or "").strip()
            if not _is_valid_participant_name(p1) or not _is_valid_participant_name(p2):
                continue
            pair_key = "::".join(sorted([p1.lower(), p2.lower()]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            combined.append(item)
            if len(combined) >= 30:
                return combined

    return combined


def _sort_key_competition_then_datetime(item: dict[str, Any]) -> tuple[str, int, float, str]:
    comp = str(item.get("competition") or item.get("tournament") or "Autres").strip().lower()
    raw_dt = item.get("kickoff_utc") or item.get("start_time") or ""
    dt = _parse_iso_utc(raw_dt)
    match_name = str(item.get("match") or "").strip().lower()
    if dt is not None:
        return (comp, 0, dt.timestamp(), match_name)
    return (comp, 1, float("inf"), match_name)


def _fallback_sample_predictions() -> list[dict[str, Any]]:
    now = _utc_now()
    return [
        _compute_football_prediction(
            home="PSG",
            away="Lyon",
            competition="Ligue 1",
            status="SCHEDULED",
            kickoff_utc=(now + timedelta(hours=3)).isoformat(),
            home_strength_raw=1.45,
            away_strength_raw=1.02,
            source="fallback",
        ),
        _compute_tennis_prediction(
            player1="Carlos Alcaraz",
            player2="Jannik Sinner",
            tournament="ATP Tour",
            kickoff_utc=(now + timedelta(hours=6)).isoformat(),
            elo_p1_raw=1740,
            elo_p2_raw=1725,
            source="fallback",
        ),
        _compute_football_prediction(
            home="Real Madrid",
            away="FC Barcelone",
            competition="La Liga",
            status="SCHEDULED",
            kickoff_utc=(now + timedelta(hours=12)).isoformat(),
            home_strength_raw=1.42,
            away_strength_raw=1.38,
            source="fallback",
        ),
    ]


def build_predictions_payload() -> dict[str, Any]:
    now_str = _utc_now_str()
    predictions: list[dict[str, Any]] = []
    used_fallback = False

    with httpx.Client(follow_redirects=True) as client:
        football_key = request_api_key_from_brainbot(
            client,
            key_name="FOOTBALL_DATA_KEY",
            env_fallbacks=["FOOTBALL_DATA_KEY", "FOOTBALL_API_KEY"],
        )
        tennis_key = request_api_key_from_brainbot(
            client,
            key_name="LIVE_TENNIS_API_KEY",
            env_fallbacks=["LIVE_TENNIS_API_KEY", "TENNIS_API_KEY", "API_TENNIS_KEY"],
        )

        predictions.extend(_fetch_football_matches(client, football_key))
        tennis_predictions = _fetch_tennis_matches(client, tennis_key)
        livetennisapi_key = request_api_key_from_brainbot(
            client,
            key_name="LIVETENNISAPI_KEY",
            env_fallbacks=["LIVETENNISAPI_KEY"],
        )
        if livetennisapi_key and tennis_predictions:
            id_map = _fetch_livetennisapi_id_map(client, livetennisapi_key)
            attached = _attach_livetennisapi_ids(tennis_predictions, id_map)
            print(
                f"[BMED] livetennisapi : id rattaché à {attached}/"
                f"{len(tennis_predictions)} pronostic(s) tennis."
            )
        predictions.extend(tennis_predictions)

    if not predictions and ALLOW_TEST_FALLBACK:
        predictions = _fallback_sample_predictions()
        used_fallback = True
        print("[BMED] Utilisation des pronostics de test (ALLOW_TEST_FALLBACK=true).")

    predictions.sort(key=_sort_key_competition_then_datetime)

    return {
        "source": "BMED",
        "bot": BOT_NAME,
        "status": "ok" if predictions else "empty",
        "used_fallback": used_fallback,
        "generated_at": now_str,
        "timestamp": now_str,
        "count": len(predictions),
        "predictions": predictions,
    }


def save_local_predictions(payload: dict[str, Any]) -> None:
    with open(PREDICTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def send_to_brainbot(payload: dict[str, Any]) -> bool:
    if not BRAINBOT_URL:
        print("[BMED] BRAINBOT_URL manquant, envoi ignoré.")
        return False

    headers = _build_auth_headers()
    predictions_url = f"{BRAINBOT_URL}/api/predictions"
    report_url = f"{BRAINBOT_URL}/api/report"

    ok = False
    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        try:
            r1 = client.post(predictions_url, headers=headers, json=payload)
            print(f"[BMED] POST {predictions_url} -> {r1.status_code}")
            if 200 <= r1.status_code < 300:
                ok = True
        except Exception as exc:
            print(f"[BMED] Erreur POST {predictions_url} : {exc}")

        metrics_summary = None
        try:
            metrics_summary = compact_summary(read_journal(JOURNAL_FILE))
        except Exception as exc:
            print(f"[BMED] Métriques compactes indisponibles : {exc}")

        report_body = {
            "bot": BOT_NAME,
            "status": "ok" if payload.get("count", 0) > 0 else "warning",
            "active": True,
            "message": f"{payload.get('count', 0)} pronostic(s) foot & tennis ({payload.get('generated_at')})",
            "timestamp": payload.get("generated_at"),
            "details": {
                "count": payload.get("count", 0),
                "generated_at": payload.get("generated_at"),
                "used_fallback": payload.get("used_fallback", False),
                "predictions": payload.get("predictions", []),
                "metrics": metrics_summary,
            },
        }
        try:
            r2 = client.post(report_url, headers=headers, json=report_body)
            print(f"[BMED] POST {report_url} -> {r2.status_code}")
            if 200 <= r2.status_code < 300:
                ok = True
        except Exception as exc:
            print(f"[BMED] Erreur POST {report_url} : {exc}")

    return ok


def _current_run_id(generated_at: str) -> str:
    github_run = (os.getenv("GITHUB_RUN_ID") or "").strip()
    if github_run:
        return f"github-{github_run}"
    return f"local-{generated_at}"


def write_journal(payload: dict[str, Any]) -> None:
    """Ajoute les pronostics du run au journal append-only.

    Un échec d'écriture du journal ne doit jamais empêcher l'envoi
    des pronostics à brainbot : on journalise l'erreur et on continue.
    Les pronostics de test (fallback) ne sont pas journalisés, pour
    ne pas polluer la mesure.
    """
    if payload.get("used_fallback"):
        print("[BMED] Journal ignoré : pronostics de test (fallback).")
        return
    try:
        summary = append_predictions_to_journal(
            payload.get("predictions", []),
            journal_path=JOURNAL_FILE,
            generated_at=str(payload.get("generated_at") or ""),
            run_id=_current_run_id(str(payload.get("generated_at") or "")),
        )
        print(
            f"[BMED] Journal : {summary['written']} pronostic(s) ajouté(s), "
            f"{summary['evaluated']} évalué(s) -> {summary['journal_path']}"
        )
    except Exception as exc:
        print(f"[BMED] Échec d'écriture du journal (envoi poursuivi) : {exc}")


def main() -> None:
    payload = build_predictions_payload()
    save_local_predictions(payload)
    write_journal(payload)
    sent = send_to_brainbot(payload)
    print(f"[BMED] Terminé : {payload['count']} pronostic(s), envoyé à BrainBot={sent}")


if __name__ == "__main__":
    main()
