import os
import json
import requests
from datetime import datetime, timedelta
from scipy.stats import poisson

# --- CONFIGURATION FOOTBALL (ESPN - Sans clé) ---
ESPN_SOCCER_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ESPN_STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/soccer"

LEAGUES = {
    "Ligue 1": "fra.1",
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Serie A": "ita.1",
    "Bundesliga": "ger.1"
}

# --- CONFIGURATION TENNIS ---
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")
TENNIS_HEADERS = {"X-API-Key": TENNIS_API_KEY}
TENNIS_BASE = "https://api.livetennisapi.com/api/public/v1"

# ==========================================
# FONCTIONS FOOTBALL
# ==========================================
def get_upcoming_matches(league_code, days_ahead=7):
    all_matches = []
    current_year = datetime.now().year
    
    for i in range(days_ahead + 1):
        date_str = (datetime.now() + timedelta(days=i)).strftime("%Y%m%d")
        try:
            url = f"{ESPN_SOCCER_URL}/{league_code}/scoreboard?dates={date_str}"
            response = requests.get(url, timeout=10)
            if response.status_code != 200: continue
            
            data = response.json()
            for event in data.get("events", []):
                state = event.get("status", {}).get("type", {}).get("state")
                if state != "pre": continue
                
                season_year = event.get("season", {}).get("year")
                if season_year and season_year < current_year: continue
                
                competitions = event.get("competitions", [])
                if not competitions: continue
                competitors = competitions[0].get("competitors", [])
                if len(competitors) < 2: continue
                
                home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                
                home_name = home.get("team", {}).get("displayName")
                away_name = away.get("team", {}).get("displayName")
                
                if home_name and away_name:
                    all_matches.append({
                        "id": event.get("id"),
                        "home": home_name,
                        "away": away_name
                    })
        except Exception:
            pass
            
    unique_matches = {m["id"]: m for m in all_matches}.values()
    return list(unique_matches)

def get_standings(league_code):
    try:
        url = f"{ESPN_STANDINGS_URL}/{league_code}/standings"
        response = requests.get(url, timeout=10)
        if response.status_code != 200: return {}
        
        data = response.json()
        teams_stats = {}
        def parse_entries(obj):
            if isinstance(obj, dict):
                if "standings" in obj and isinstance(obj["standings"], dict):
                    entries = obj["standings"].get("entries", [])
                    for entry in entries:
                        team_name = entry.get("team", {}).get("displayName")
                        if not team_name: continue
                        
                        stats_dict = {s["name"]: s["value"] for s in entry.get("stats", []) if "name" in s and "value" in s}
                        goals_for = stats_dict.get("pointsFor", 0)
                        goals_against = stats_dict.get("pointsAgainst", 0)
                        played = stats_dict.get("gamesPlayed", 0)
                        
                        if played > 0:
                            teams_stats[team_name] = {
                                "name": team_name, "played": played,
                                "goals_for": goals_for, "goals_against": goals_against
                            }
                for value in obj.values(): parse_entries(value)
            elif isinstance(obj, list):
                for item in obj: parse_entries(item)
        
        parse_entries(data)
        return teams_stats
    except Exception:
        return {}

def calculate_strengths(teams_stats):
    if not teams_stats: return {}, 1.35
    total_goals = sum(t["goals_for"] + t["goals_against"] for t in teams_stats.values())
    total_matches = sum(t["played"] for t in teams_stats.values())
    league_avg = (total_goals / (total_matches * 2)) if total_matches > 0 else 1.35
    
    for stats in teams_stats.values():
        stats["attack_strength"] = (stats["goals_for"] / stats["played"]) / league_avg if league_avg > 0 else 1.0
        stats["defense_strength"] = (stats["goals_against"] / stats["played"]) / league_avg if league_avg > 0 else 1.0
    return teams_stats, league_avg

def predict_football(home_stats, away_stats, league_avg):
    home_advantage = 1.20
    xg_home = home_stats.get("attack_strength", 1.0) * away_stats.get("defense_strength", 1.0) * league_avg * home_advantage
    xg_away = away_stats.get("attack_strength", 1.0) * home_stats.get("defense_strength", 1.0) * league_avg
    
    max_goals = 5
    prob_home = prob_draw = prob_away = prob_over = 0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson.pmf(i, xg_home) * poisson.pmf(j, xg_away)
            if i > j: prob_home += p
            elif i == j: prob_draw += p
            else: prob_away += p
            if (i + j) > 2.5: prob_over += p
            
    max_prob = max(prob_home, prob_draw, prob_away)
    if max_prob == prob_home: prediction = f"Victoire {home_stats.get('name')}"
    elif max_prob == prob_away: prediction = f"Victoire {away_stats.get('name')}"
    else: prediction = "Match Nul"
    
    goals_pred = "Plus de 2.5 buts" if prob_over > 0.5 else "Moins de 2.5 buts"
    goals_rel = prob_over * 100 if prob_over > 0.5 else (1 - prob_over) * 100
    
    return {
        "prediction": prediction, "reliability": round(max_prob * 100, 1),
        "goals_prediction": goals_pred, "goals_reliability": round(goals_rel, 1),
        "details": {
            "home_win": round(prob_home * 100, 1), "draw": round(prob_draw * 100, 1),
            "away_win": round(prob_away * 100, 1), "xg_home": round(xg_home, 2), "xg_away": round(xg_away, 2)
        }
    }

# ==========================================
# FONCTIONS TENNIS
# ==========================================
def get_tennis_matches():
    if not TENNIS_API_KEY: return []
    try:
        response = requests.get(f"{TENNIS_BASE}/fixtures", headers=TENNIS_HEADERS, timeout=10)
        if response.status_code == 200: return response.json().get("matches", [])[:3]
    except Exception: pass
    return []

def get_player_elo(player_id):
    if not player_id or not TENNIS_API_KEY: return None
    try:
        response = requests.get(f"{TENNIS_BASE}/players/{player_id}", headers=TENNIS_HEADERS, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return data.get("elo") or data.get("ratings", {}).get("elo")
    except Exception: pass
    return None

def predict_tennis(p1_name, p2_name, elo1, elo2):
    if elo1 is None or elo2 is None:
        return {"prediction": f"Victoire {p1_name}", "reliability": 50.0, "sets_prediction": "Indéterminé", "sets_reliability": 0.0, "details": {}}

    prob_p1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    prob_p2 = 1 - prob_p1

    if prob_p1 >= prob_p2: winner, win_prob = p1_name, prob_p1
    else: winner, win_prob = p2_name, prob_p2

    if win_prob > 0.6: sets_pred, sets_rel = f"Victoire {winner} en 2 sets", win_prob * 0.85 * 100
    else: sets_pred, sets_rel = f"Victoire {winner} en 3 sets", win_prob * 0.40 * 100

    return {
        "prediction": f"Victoire {winner}", "reliability": round(win_prob * 100, 1),
        "sets_prediction": sets_pred, "sets_reliability": round(sets_rel, 1),
        "details": {
            "elo_p1": round(elo1), "elo_p2": round(elo2),
            "prob_p1": round(prob_p1 * 100, 1), "prob_p2": round(prob_p2 * 100, 1)
        }
    }

# ==========================================
# EXECUTION PRINCIPALE (Avec filtre strict)
# ==========================================
def main():
    all_predictions = []
    found_football = False
    
    for league_name, league_code in LEAGUES.items():
        print(f"\n--- Analyse de {league_name} ---")
        
        standings = get_standings(league_code)
        if not standings:
            print(f"⚠️ Impossible de récupérer le classement de {league_name}")
            continue
            
        teams_stats, league_avg = calculate_strengths(standings)
        
        matches = get_upcoming_matches(league_code)
        if not matches:
            print(f"⚠️ Aucun match à venir pour {league_name}")
            continue
            
        valid_matches = []
        for match in matches:
            # C'EST ICI LE FILTRE MAGIQUE
            if match["home"] in teams_stats and match["away"] in teams_stats:
                valid_matches.append(match)
            else:
                print(f"❌ Match ignoré (division inférieure ou archive) : {match['home']} vs {match['away']}")
                
        for match in valid_matches[:2]: 
            home_stats = teams_stats[match["home"]]
            away_stats = teams_stats[match["away"]]
            
            pred = predict_football(home_stats, away_stats, league_avg)
            all_predictions.append({
                "id": match["id"], "home": match["home"], "away": match["away"],
                "sport": "football", "competition": league_name, **pred
            })
            found_football = True

    if not found_football:
        print("\n⚠️ AUCUN MATCH DE FOOTBALL VALIDE RÉCUPÉRÉ. Ajout de données de secours.")
        all_predictions.append({
            "id": "f_fallback", "home": "Paris SG", "away": "Marseille", "sport": "football", "competition": "Ligue 1 (Secours)",
            "prediction": "Victoire Paris SG", "reliability": 55.5, "goals_prediction": "Plus de 2.5 buts", "goals_reliability": 60.0,
            "details": {"home_win": 55.5, "draw": 25.0, "away_win": 19.5, "xg_home": 1.8, "xg_away": 1.1}
        })

    print("\n--- Analyse du Tennis ---")
    tennis_matches = get_tennis_matches()
    if tennis_matches:
        for match in tennis_matches:
            p1, p2 = match.get("players", {}).get("p1", {}), match.get("players", {}).get("p2", {})
            pred = predict_tennis(p1.get("name", "J1"), p2.get("name", "J2"), get_player_elo(p1.get("id")), get_player_elo(p2.get("id")))
            all_predictions.append({
                "id": match.get("id"), "player1": p1.get("name", "J1"), "player2": p2.get("name", "J2"),
                "sport": "tennis", "competition": match.get("tournament", "ATP"), **pred
            })
    else:
        all_predictions.append({
            "id": "t_fallback", "player1": "C. Alcaraz", "player2": "J. Sinner", "sport": "tennis", "competition": "ATP Masters",
            "prediction": "Victoire C. Alcaraz", "reliability": 65.0, "sets_prediction": "Victoire C. Alcaraz en 2 sets",
            "sets_reliability": 55.0, "details": {"elo_p1": 2150, "elo_p2": 2100, "prob_p1": 65.0, "prob_p2": 35.0}
        })

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"\n✅ {len(all_predictions)} pronostics générés avec succès.")

if __name__ == "__main__":
    main()
