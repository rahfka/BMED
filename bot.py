import os
import json
import requests
from datetime import datetime, timedelta, timezone
from scipy.stats import poisson

# --- CONFIGURATION FOOTBALL (ESPN - Sans clé) ---
ESPN_SOCCER_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"

LEAGUES = {
    "Ligue 1": "fra.1",
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Serie A": "ita.1",
    "Bundesliga": "ger.1",
}

# --- CONFIGURATION TENNIS ---
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")
TENNIS_HEADERS = {"X-API-Key": TENNIS_API_KEY} if TENNIS_API_KEY else {}
TENNIS_BASE = "https://api.livetennisapi.com/api/public/v1"

# --- CONFIGURATION ENVOI VERS BRAINBOT ---
BRAINBOT_URL = os.environ.get("BRAINBOT_URL")
BRAINBOT_TOKEN = os.environ.get("BRAINBOT_TOKEN")


def _parse_score(val):
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def fetch_league_data(league_code, days_back=21, days_ahead=7):
    """Récupère les matchs terminés récents (pour les stats) et à venir depuis le scoreboard ESPN."""
    upcoming = []
    finished_by_id = {}
    now = datetime.now(timezone.utc)

    for offset in range(-days_back, days_ahead + 1):
        date_str = (now + timedelta(days=offset)).strftime("%Y%m%d")
        try:
            url = f"{ESPN_SOCCER_URL}/{league_code}/scoreboard?dates={date_str}"
            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                continue

            data = response.json()
            for event in data.get("events", []):
                event_id = event.get("id")
                competitions = event.get("competitions", [])
                if not event_id or not competitions:
                    continue

                competitors = competitions[0].get("competitors", [])
                if len(competitors) < 2:
                    continue

                home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                home_name = home.get("team", {}).get("displayName")
                away_name = away.get("team", {}).get("displayName")
                if not home_name or not away_name:
                    continue

                status_type = event.get("status", {}).get("type", {})
                state = status_type.get("state")
                completed = bool(status_type.get("completed"))

                if state == "pre" and offset >= 0:
                    upcoming.append({
                        "id": event_id,
                        "home": home_name,
                        "away": away_name,
                        "date": event.get("date"),
                    })
                elif completed or state == "post":
                    hs = _parse_score(home.get("score"))
                    aws = _parse_score(away.get("score"))
                    if hs is not None and aws is not None:
                        finished_by_id[event_id] = {
                            "home": home_name,
                            "away": away_name,
                            "home_goals": hs,
                            "away_goals": aws,
                        }
        except Exception as e:
            print(f"⚠️ Erreur scoreboard {league_code} ({date_str}): {e}")

    unique_upcoming = {m["id"]: m for m in upcoming}.values()
    return list(unique_upcoming), list(finished_by_id.values())


def build_team_stats_from_results(finished_matches):
    """Calcule les buts marqués/encaissés et la moyenne de la ligue sur les matchs récents."""
    if not finished_matches:
        return {}, 1.35

    teams = {}
    total_goals = 0
    total_games = 0

    for m in finished_matches:
        h = m["home"]
        a = m["away"]
        hg = m["home_goals"]
        ag = m["away_goals"]

        total_goals += hg + ag
        total_games += 1

        if h not in teams:
            teams[h] = {"name": h, "played": 0, "goals_for": 0.0, "goals_against": 0.0}
        if a not in teams:
            teams[a] = {"name": a, "played": 0, "goals_for": 0.0, "goals_against": 0.0}

        teams[h]["played"] += 1
        teams[h]["goals_for"] += hg
        teams[h]["goals_against"] += ag

        teams[a]["played"] += 1
        teams[a]["goals_for"] += ag
        teams[a]["goals_against"] += hg

    league_avg = (total_goals / (total_games * 2)) if total_games > 0 else 1.35
    if league_avg <= 0:
        league_avg = 1.35

    for stats in teams.values():
        played = max(stats["played"], 1)
        stats["attack_strength"] = (stats["goals_for"] / played) / league_avg
        stats["defense_strength"] = (stats["goals_against"] / played) / league_avg

    return teams, league_avg


def predict_football(home_stats, away_stats, league_avg):
    home_advantage = 1.15
    xg_home = max(
        0.1,
        home_stats.get("attack_strength", 1.0)
        * away_stats.get("defense_strength", 1.0)
        * league_avg
        * home_advantage,
    )
    xg_away = max(
        0.1,
        away_stats.get("attack_strength", 1.0)
        * home_stats.get("defense_strength", 1.0)
        * league_avg,
    )

    max_goals = 6
    prob_home = prob_draw = prob_away = prob_over = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = float(poisson.pmf(i, xg_home) * poisson.pmf(j, xg_away))
            if i > j:
                prob_home += p
            elif i == j:
                prob_draw += p
            else:
                prob_away += p
            if (i + j) > 2.5:
                prob_over += p

    max_prob = max(prob_home, prob_draw, prob_away)
    if max_prob == prob_home:
        prediction = f"Victoire {home_stats.get('name')}"
    elif max_prob == prob_away:
        prediction = f"Victoire {away_stats.get('name')}"
    else:
        prediction = "Match Nul"

    goals_pred = "Plus de 2.5 buts" if prob_over > 0.5 else "Moins de 2.5 buts"
    goals_rel = prob_over * 100 if prob_over > 0.5 else (1 - prob_over) * 100

    return {
        "prediction": prediction,
        "reliability": round(max_prob * 100, 1),
        "goals_prediction": goals_pred,
        "goals_reliability": round(goals_rel, 1),
        "details": {
            "home_win": round(prob_home * 100, 1),
            "draw": round(prob_draw * 100, 1),
            "away_win": round(prob_away * 100, 1),
            "xg_home": round(xg_home, 2),
            "xg_away": round(xg_away, 2),
        },
    }


def get_tennis_matches():
    if not TENNIS_API_KEY:
        print("ℹ️ LIVE_TENNIS_API_KEY non définie : aucun match tennis réel récupéré.")
        return []
    try:
        response = requests.get(f"{TENNIS_BASE}/fixtures", headers=TENNIS_HEADERS, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list):
                return data[:3]
            return data.get("matches", [])[:3]
        print(f"⚠️ API Tennis fixtures HTTP {response.status_code}")
    except Exception as e:
        print(f"⚠️ Erreur API Tennis fixtures: {e}")
    return []


def get_player_elo(player_id):
    if not player_id or not TENNIS_API_KEY:
        return None
    try:
        response = requests.get(
            f"{TENNIS_BASE}/players/{player_id}", headers=TENNIS_HEADERS, timeout=10
        )
        if response.status_code == 200:
            data = response.json()
            elo = data.get("elo")
            if elo is None and isinstance(data.get("ratings"), dict):
                elo = data["ratings"].get("elo")
            return float(elo) if elo is not None else None
    except Exception as e:
        print(f"⚠️ Erreur Elo joueur {player_id}: {e}")
    return None


def predict_tennis(p1_name, p2_name, elo1, elo2):
    if elo1 is None or elo2 is None:
        return {
            "prediction": "Données Elo insuffisantes",
            "reliability": 0.0,
            "sets_prediction": "Indéterminé",
            "sets_reliability": 0.0,
            "is_reliable": False,
            "details": {"elo_p1": elo1, "elo_p2": elo2},
        }

    prob_p1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    prob_p2 = 1 - prob_p1

    if prob_p1 >= prob_p2:
        winner, win_prob = p1_name, prob_p1
    else:
        winner, win_prob = p2_name, prob_p2

    if win_prob > 0.65:
        sets_pred, sets_rel = f"Victoire {winner} en 2 sets", win_prob * 0.75 * 100
    else:
        sets_pred, sets_rel = f"Victoire {winner} en 3 sets", win_prob * 0.50 * 100

    return {
        "prediction": f"Victoire {winner}",
        "reliability": round(win_prob * 100, 1),
        "sets_prediction": sets_pred,
        "sets_reliability": round(sets_rel, 1),
        "is_reliable": True,
        "details": {
            "elo_p1": round(elo1),
            "elo_p2": round(elo2),
            "prob_p1": round(prob_p1 * 100, 1),
            "prob_p2": round(prob_p2 * 100, 1),
        },
    }


def send_to_brainbot(payload):
    if not BRAINBOT_URL:
        print("ℹ️ BRAINBOT_URL non définie : envoi vers BrainBot ignoré.")
        return

    headers = {"Content-Type": "application/json"}
    if BRAINBOT_TOKEN:
        headers["Authorization"] = f"Bearer {BRAINBOT_TOKEN}"
        headers["X-Bot-Token"] = BRAINBOT_TOKEN

    try:
        resp = requests.post(BRAINBOT_URL, json=payload, headers=headers, timeout=15)
        print(f"📡 Envoi vers BrainBot ({BRAINBOT_URL}) -> HTTP {resp.status_code}")
    except Exception as e:
        print(f"❌ Échec envoi vers BrainBot: {e}")


def main():
    all_predictions = []

    for league_name, league_code in LEAGUES.items():
        print(f"\n--- Analyse de {league_name} ---")
        upcoming_matches, finished_matches = fetch_league_data(league_code)
        teams_stats, league_avg = build_team_stats_from_results(finished_matches)

        if not upcoming_matches:
            print(f"⚠️ Aucun match à venir trouvé sur 7 jours pour {league_name}")
            continue

        default_team = {"attack_strength": 1.0, "defense_strength": 1.0}
        for match in upcoming_matches[:3]:
            home_stats = teams_stats.get(match["home"], {"name": match["home"], **default_team})
            away_stats = teams_stats.get(match["away"], {"name": match["away"], **default_team})
            pred = predict_football(home_stats, away_stats, league_avg)
            all_predictions.append({
                "id": match["id"],
                "home": match["home"],
                "away": match["away"],
                "date": match.get("date"),
                "sport": "football",
                "competition": league_name,
                "is_reliable": True,
                **pred,
            })

    print("\n--- Analyse du Tennis ---")
    tennis_matches = get_tennis_matches()
    for match in tennis_matches:
        players = match.get("players", {})
        p1 = players.get("p1", {})
        p2 = players.get("p2", {})
        p1_name = p1.get("name", "Joueur 1")
        p2_name = p2.get("name", "Joueur 2")
        pred = predict_tennis(
            p1_name,
            p2_name,
            get_player_elo(p1.get("id")),
            get_player_elo(p2.get("id")),
        )
        all_predictions.append({
            "id": match.get("id"),
            "player1": p1_name,
            "player2": p2_name,
            "sport": "tennis",
            "competition": match.get("tournament", "ATP/WTA"),
            **pred,
        })

    output_data = {
        "source": "BMED",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(all_predictions),
        "predictions": all_predictions,
    }

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)

    send_to_brainbot(output_data)
    print(f"\n✅ {len(all_predictions)} pronostics générés dans predictions.json.")


if __name__ == "__main__":
    main()
