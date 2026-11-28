import requests
import json
import os
from scipy.stats import poisson

# --- Configuration pour footballdata.io ---
FOOTBALL_DATA_KEY = os.environ.get("FOOTBALL_DATA_KEY")
HEADERS = {
    "Authorization": f"Bearer {FOOTBALL_DATA_KEY}",
    "Accept": "application/json"
}
BASE_URL = "https://footballdata.io/api/v1"

# Noms des ligues à rechercher
LEAGUES_TO_FIND = ["Ligue 1", "Premier League", "La Liga", "Serie A", "Bundesliga"]

def get_league_id(league_name):
    """Recherche l'ID d'une ligue via l'API"""
    try:
        url = f"{BASE_URL}/leagues?search={league_name}"
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # L'API renvoie une liste dans data['data']
        leagues = data.get("data", [])
        for league in leagues:
            # On cherche une correspondance approximative du nom
            if league_name.lower() in league.get("name", "").lower():
                return league.get("id"), league.get("name")
        return None, None
    except Exception as e:
        print(f"❌ Erreur recherche ligue {league_name}: {e}")
        return None, None

def get_standings(league_id):
    """Récupère le classement d'une ligue"""
    try:
        url = f"{BASE_URL}/leagues/{league_id}/standings"
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"❌ Erreur classement {league_id}: {e}")
        return None

def get_upcoming_matches(league_id):
    """Récupère les matchs à venir d'une ligue"""
    try:
        # On peut filtrer par league_id si l'endpoint le permet, sinon on prend les matchs généraux
        url = f"{BASE_URL}/fixtures/upcoming?league_id={league_id}"
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"❌ Erreur matchs {league_id}: {e}")
        return None

def calculate_team_stats(standings_data):
    """Calcule la force d'attaque et de défense à partir du classement"""
    teams_stats = {}
    total_goals = 0
    total_matches = 0
    
    # La structure peut varier, on adapte selon la réponse de l'API
    standings_list = standings_data.get("data", [])
    if isinstance(standings_list, dict):
        standings_list = standings_list.get("standings", [])
        
    for entry in standings_list:
        team_id = entry.get("team", {}).get("id") or entry.get("team_id")
        team_name = entry.get("team", {}).get("name") or entry.get("team_name", "Inconnu")
        played = entry.get("played", 0) or entry.get("matches_played", 0)
        goals_for = entry.get("goals_for", 0) or entry.get("scored", 0)
        goals_against = entry.get("goals_against", 0) or entry.get("conceded", 0)
        
        if played > 0 and team_id:
            teams_stats[team_id] = {
                "name": team_name,
                "played": played,
                "avg_for": goals_for / played,
                "avg_against": goals_against / played
            }
            total_goals += (goals_for + goals_against)
            total_matches += played

    league_avg_goals = (total_goals / (total_matches * 2)) if total_matches > 0 else 1.35
    
    for team_id, stats in teams_stats.items():
        stats["attack_strength"] = stats["avg_for"] / league_avg_goals if league_avg_goals > 0 else 1.0
        stats["defense_strength"] = stats["avg_against"] / league_avg_goals if league_avg_goals > 0 else 1.0
        
    return teams_stats, league_avg_goals

def predict_football_match(home_stats, away_stats, league_avg):
    """Modèle de Poisson dynamique"""
    home_advantage = 1.20 
    xg_home = home_stats["attack_strength"] * away_stats["defense_strength"] * league_avg * home_advantage
    xg_away = away_stats["attack_strength"] * home_stats["defense_strength"] * league_avg
    
    max_goals = 5
    prob_home_win = prob_draw = prob_away_win = 0
    prob_over_2_5 = 0
    
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = poisson.pmf(i, xg_home) * poisson.pmf(j, xg_away)
            if i > j: prob_home_win += prob
            elif i == j: prob_draw += prob
            else: prob_away_win += prob
            if (i + j) > 2.5: prob_over_2_5 += prob
            
    max_prob = max(prob_home_win, prob_draw, prob_away_win)
    if max_prob == prob_home_win: prediction = f"Victoire {home_stats['name']}"
    elif max_prob == prob_away_win: prediction = f"Victoire {away_stats['name']}"
    else: prediction = "Match Nul"
    
    if prob_over_2_5 > 0.5:
        goals_pred = "Plus de 2.5 buts"
        goals_rel = prob_over_2_5 * 100
    else:
        goals_pred = "Moins de 2.5 buts"
        goals_rel = (1 - prob_over_2_5) * 100

    return {
        "prediction": prediction,
        "reliability": round(max_prob * 100, 1),
        "goals_prediction": goals_pred,
        "goals_reliability": round(goals_rel, 1),
        "details": {
            "home_win": round(prob_home_win * 100, 1),
            "draw": round(prob_draw * 100, 1),
            "away_win": round(prob_away_win * 100, 1),
            "xg_home": round(xg_home, 2),
            "xg_away": round(xg_away, 2)
        }
    }

def main():
    all_predictions = []
    found_any_football = False
    
    for league_name in LEAGUES_TO_FIND:
        print(f"\n--- Recherche de {league_name} ---")
        league_id, actual_name = get_league_id(league_name)
        
        if not league_id:
            print(f"⚠️ Ligue {league_name} non trouvée. Passage à la suivante.")
            continue
            
        print(f"✅ Ligue trouvée : {actual_name} (ID: {league_id})")
        
        standings = get_standings(league_id)
        if standings:
            teams_stats, league_avg = calculate_team_stats(standings)
            matches_data = get_upcoming_matches(league_id)
            
            if matches_data:
                upcoming = matches_data.get("data", [])[:3]
                for match in upcoming:
                    home_id = match.get("home_team", {}).get("id") or match.get("home_id")
                    away_id = match.get("away_team", {}).get("id") or match.get("away_id")
                    home_name = match.get("home_team", {}).get("name") or match.get("home_name", "Domicile")
                    away_name = match.get("away_team", {}).get("name") or match.get("away_name", "Extérieur")
                    
                    if home_id in teams_stats and away_id in teams_stats:
                        pred = predict_football_match(teams_stats[home_id], teams_stats[away_id], league_avg)
                        all_predictions.append({
                            "id": match.get("id"),
                            "home": home_name,
                            "away": away_name,
                            "sport": "football",
                            "competition": actual_name,
                            **pred
                        })
                        found_any_football = True
                    else:
                        print(f"⚠️ Stats manquantes pour {home_name} vs {away_name}")

    # --- Secours si aucun match de foot trouvé ---
    if not found_any_football:
        print("\n⚠️ AUCUN MATCH DE FOOTBALL RÉCUPÉRÉ. Ajout de données de secours.")
        all_predictions.append({
            "id": 999, "home": "Paris SG", "away": "Marseille", "sport": "football", "competition": "Ligue 1 (Secours)",
            "prediction": "Victoire Paris SG", "reliability": 55.5,
            "goals_prediction": "Plus de 2.5 buts", "goals_reliability": 60.0,
            "details": {"home_win": 55.5, "draw": 25.0, "away_win": 19.5, "xg_home": 1.8, "xg_away": 1.1}
        })

    # --- Tennis (Simulé pour l'instant) ---
    all_predictions.append({
        "id": "t1", "player1": "C. Alcaraz", "player2": "J. Sinner", "sport": "tennis", "competition": "ATP Masters",
        "prediction": "Victoire C. Alcaraz", "reliability": 65.0,
        "sets_prediction": "Victoire C. Alcaraz en 2 sets", "sets_reliability": 48.8
    })

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"\n✅ {len(all_predictions)} pronostics générés et sauvegardés.")

if __name__ == "__main__":
    main()
