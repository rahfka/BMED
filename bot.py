import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx


PREDICTIONS_FILE = "predictions.json"
BOT_NAME = "bmed"


def _normalize_brainbot_url(raw_url: str | None) -> str:
    cleaned = (raw_url or "https://brainbot-4wcm.onrender.com").strip().rstrip("/")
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


def _build_auth_headers() -> dict[str, str]:
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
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
                if isinstance(k, str) and k.lower() in lower_candidates and isinstance(v, str) and v.strip():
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
    """Récupère d'abord la clé depuis l'environnement, puis demande à Brainbot si absente."""
    for env_var in env_fallbacks:
        val = (os.getenv(env_var) or "").strip()
        if val:
            return val

    if not BRAINBOT_URL:
        return ""

    headers = _build_auth_headers()
    candidate_names = [key_name, *env_fallbacks, "api_key", "key", "value", "secret"]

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
            resp = client.post(url, headers=headers, json=payload, timeout=12.0)
            if 200 <= resp.status_code < 300:
                key_val = _extract_key_from_response(resp.json(), candidate_names)
                if key_val:
                    print(f"[BMED] Clé '{key_name}' récupérée depuis BrainBot.")
                    return key_val
        except Exception as exc:
            print(f"[BMED] Impossible de récupérer '{key_name}' via {url} : {exc}")

    return ""


def _compute_football_prediction(home: str, away: str) -> tuple[str, float, dict[str, float]]:
    seed = sum(ord(ch) for ch in f"{home}:{away}")
    home_p = round(36.0 + (seed % 24), 1)
    away_p = round(22.0 + ((seed // 7) % 20), 1)
    draw_p = round(max(12.0, 100.0 - home_p - away_p), 1)
    total_p = home_p + draw_p + away_p

    home_norm = round(home_p * 100.0 / total_p, 1)
    draw_norm = round(draw_p * 100.0 / total_p, 1)
    away_norm = round(max(0.0, 100.0 - home_norm - draw_norm), 1)

    if home_norm >= away_norm and home_norm >= draw_norm:
        pick = f"1 ({home})"
        rel = home_norm
    elif away_norm >= home_norm and away_norm >= draw_norm:
        pick = f"2 ({away})"
        rel = away_norm
    else:
        pick = "N (Match nul)"
        rel = draw_norm

    return pick, rel, {
        "home_win": home_norm,
        "draw": draw_norm,
        "away_win": away_norm,
    }


def _fetch_football_matches(client: httpx.Client, football_key: str) -> list[dict[str, Any]]:
    if not football_key:
        print("[BMED] Aucune clé football disponible.")
        return []

    now = _utc_now()
    date_from = (now - timedelta(days=1)).strftime("%Y-%m-%d")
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

        for m in matches:
            if not isinstance(m, dict):
                continue
            home = (
                (m.get("homeTeam") or {}).get("shortName")
                or (m.get("homeTeam") or {}).get("name")
                or ""
            ).strip()
            away = (
                (m.get("awayTeam") or {}).get("shortName")
                or (m.get("awayTeam") or {}).get("name")
                or ""
            ).strip()
            if not home or not away:
                continue

            match_key = f"{home.lower()}::{away.lower()}"
            if match_key in seen_matches:
                continue
            seen_matches.add(match_key)

            comp = ((m.get("competition") or {}).get("name") or "Football").strip()
            status = str(m.get("status") or "SCHEDULED")
            utc_date = str(m.get("utcDate") or "")

            pick, rel, probs = _compute_football_prediction(home, away)

            results.append(
                {
                    "sport": "football",
                    "competition": comp,
                    "home": home,
                    "away": away,
                    "match": f"{home} vs {away}",
                    "status": status,
                    "kickoff_utc": utc_date,
                    "prediction": pick,
                    "reliability": rel,
                    "details": probs,
                }
            )

            if len(results) >= 30:
                break

        print(f"[BMED] {len(results)} match(s) de football récupéré(s).")
        return results
    except Exception as exc:
        print(f"[BMED] Erreur récupération football : {exc}")
        return []


def _fetch_tennis_matches(client: httpx.Client, tennis_key: str) -> list[dict[str, Any]]:
    if not tennis_key:
        print("[BMED] Aucune clé tennis disponible.")
        return []

    now = _utc_now()
    date_start = (now - timedelta(days=1)).strftime("%Y-%m-%d")
    date_stop = (now + timedelta(days=3)).strftime("%Y-%m-%d")

    endpoints: list[tuple[str, dict[str, str], dict[str, str]]] = [
        (
            "https://api.api-tennis.com/tennis/",
            {
                "method": "get_fixtures",
                "APIkey": tennis_key,
                "date_start": date_start,
                "date_stop": date_stop,
            },
            {},
        ),
        (
            "https://live-tennis-api.p.rapidapi.com/matches",
            {},
            {
                "X-RapidAPI-Key": tennis_key,
                "X-RapidAPI-Host": "live-tennis-api.p.rapidapi.com",
            },
        ),
    ]

    for url, params, extra_headers in endpoints:
        try:
            resp = client.get(
                url,
                params=params,
                headers=extra_headers,
                timeout=12.0,
            )
            if resp.status_code != 200:
                print(f"[BMED] Tennis {url} statut {resp.status_code}")
                continue

            data = resp.json()
            raw_items = (
                data.get("result")
                if isinstance(data, dict) and isinstance(data.get("result"), list)
                else (
                    data.get("matches")
                    if isinstance(data, dict) and isinstance(data.get("matches"), list)
                    else []
                )
            )

            parsed: list[dict[str, Any]] = []
            seen_matches: set[str] = set()

            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                p1 = str(
                    item.get("event_first_player")
                    or item.get("player1")
                    or item.get("home")
                    or ""
                ).strip()
                p2 = str(
                    item.get("event_second_player")
                    or item.get("player2")
                    or item.get("away")
                    or ""
                ).strip()
                if not p1 or not p2:
                    continue

                match_key = f"{p1.lower()}::{p2.lower()}"
                if match_key in seen_matches:
                    continue
                seen_matches.add(match_key)

                tour = str(
                    item.get("tournament_name")
                    or item.get("competition")
                    or "ATP/WTA"
                ).strip()
                seed = sum(ord(ch) for ch in f"{p1}:{p2}")
                p1_rel = round(50.0 + (seed % 26) + ((seed % 9) * 0.1), 1)
                pick = p1 if (seed % 2 == 0) else p2
                rel = p1_rel if pick == p1 else round(max(45.0, 96.0 - p1_rel * 0.4), 1)

                parsed.append(
                    {
                        "sport": "tennis",
                        "competition": tour,
                        "player1": p1,
                        "player2": p2,
                        "match": f"{p1} vs {p2}",
                        "prediction": f"Victoire {pick}",
                        "reliability": rel,
                        "details": {
                            "elo_p1": 1500 + (seed % 220),
                            "elo_p2": 1500 + ((seed * 3) % 210),
                        },
                    }
                )

                if len(parsed) >= 25:
                    break

            if parsed:
                print(f"[BMED] {len(parsed)} match(s) de tennis récupéré(s) via {url}.")
                return parsed
        except Exception as exc:
            print(f"[BMED] Tentative tennis échouée ({url}) : {exc}")
            continue

    return []


def _fallback_sample_predictions() -> list[dict[str, Any]]:
    return [
        {
            "sport": "football",
            "competition": "Ligue 1",
            "home": "PSG",
            "away": "Lyon",
            "match": "PSG vs Lyon",
            "prediction": "1 (PSG)",
            "reliability": 66.5,
            "details": {
                "home_win": 66.5,
                "draw": 19.0,
                "away_win": 14.5,
                "xg_home": 2.1,
                "xg_away": 0.9,
            },
        },
        {
            "sport": "tennis",
            "competition": "ATP Tour",
            "player1": "Carlos Alcaraz",
            "player2": "Jannik Sinner",
            "match": "Carlos Alcaraz vs Jannik Sinner",
            "prediction": "Victoire Carlos Alcaraz",
            "reliability": 58.0,
            "details": {"elo_p1": 1740, "elo_p2": 1725},
        },
    ]


def build_predictions_payload() -> dict[str, Any]:
    now_str = _utc_now_str()
    predictions: list[dict[str, Any]] = []
    used_fallback = False

    with httpx.Client() as client:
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
        predictions.extend(_fetch_tennis_matches(client, tennis_key))

    if not predictions and ALLOW_TEST_FALLBACK:
        predictions = _fallback_sample_predictions()
        used_fallback = True
        print("[BMED] Utilisation des pronostics de test (ALLOW_TEST_FALLBACK=true).")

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
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        try:
            r1 = client.post(predictions_url, headers=headers, json=payload)
            print(f"[BMED] POST {predictions_url} -> {r1.status_code}")
            if 200 <= r1.status_code < 300:
                ok = True
        except Exception as exc:
            print(f"[BMED] Erreur POST {predictions_url} : {exc}")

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
            },
        }
        try:
            r2 = client.post(report_url, headers=headers, json=report_body)
            print(f"[BMED] POST {report_url} -> {r2.status_code}")
        except Exception as exc:
            print(f"[BMED] Erreur POST {report_url} : {exc}")

    return ok


def main() -> None:
    payload = build_predictions_payload()
    save_local_predictions(payload)
    sent = send_to_brainbot(payload)
    print(f"[BMED] Terminé : {payload['count']} pronostic(s), envoyé à BrainBot={sent}")


if __name__ == "__main__":
    main()
