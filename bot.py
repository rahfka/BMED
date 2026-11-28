import requests
import json
import os
from scipy.stats import poisson

# --- Configuration ---
FOOTBALL_DATA_KEY = os.environ.get("FOOTBALL_DATA_KEY")
HEADERS = {"X-Auth-Token": FOOTBALL_DATA_KEY}
BASE_URL = "https://api.football-data.org/v4"

# Championnats à analyser (Codes de l'API)
COMPETITIONS = {
    "Ligue 1": "FL1",
    "Premier League": "PL",
    "Liga": "PD"
}

def get_league_data(competition_code):
    """Récupère le classement et les matchs à venir d'un championnat"""
    try:
        # 1. Récupération du classement (pour les stats des équipes)
        standings_url = f"{BASE_URL}/competitions/{competition_code}/standings"
        response = requests.get(standings_url, headers=HEADERS, timeout=10)
        
        if response.status_code == 429:
            print("Limite API atteinte. Attends un peu.")
            return None, None
        response.raise_for_status()
        standings = response.json()
        
        # 2. Récupération des matchs à venir
        matches_url = f"{BASE_URL}/competitions/{competition_code}/matches?status=SCHEDULED"
        response_matches = requests.get(matches_url, headers=HEADERS, timeout=10)
        response_matches.raise_for_status()
        matches = response_matches.json()
        
        return standings, matches
    except Exception as e:
        print(f"Erreur API pour {competition_code}: {e}")
        return None, None

def calculate_team_stats(standings_data):
    """Calcule la force d'attaque et de défense de chaque équipe"""
    teams_stats = {}
    total_goals = 0
    total_matches = 0

    # On récupère le tableau TOTAL du classement
    for table in standings_data.get("standings", []):
        if table.get("type") == "TOTAL":
            for entry in table.get("table", []):
                team_name = entry["team"]["name"]
                played = entry["playedGames"]
                goals_for = entry["goalsFor"]
                goals_against = entry["goalsAgainst"]
                
                if played > 0:
                    teams_stats[team_name] = {
                        "played": played,
                        "goals_for": goals_for,
                        "goals_against": goals_against,
                        "avg_for": goals_for / played,
                        "avg_against": goals_against / played
                    }
                    total_goals += (goals_for + goals_against)
                    total_matches += played

    # Moyenne de buts par match dans le championnat (pour normaliser)
    league_avg_goals = (total_goals / (total_matches * 2)) if total_matches > 0 else 1.35
    
    # Calcul des forces (Attaque et Défense relatives à la moyenne du championnat)
    for team, stats in teams_stats.items():
        stats["attack_strength"] = stats["avg_for"] / league_avg_goals if league_avg_goals > 0 else 1.0
        stats["defense_strength"] = stats["avg_against"] / league_avg_goals if league_avg_goals > 0 else 1.0
        
    return teams_stats, league_avg_goals

def predict_football_match(home_team, away_team, home_stats, away_stats, league_avg):
    """Calcule les probabilités basées sur les forces réelles des équipes"""
    
    # Avantage du terrain (généralement ~20% de buts en plus pour l'équipe à domicile)
    home_advantage = 1.20 
    
    # Calcul des buts attendus (Expected Goals - xG)
    xg_home = home_stats["attack_strength"] * away_stats["defense_strength"] * league_avg * home_advantage
    xg_away = away_stats["attack_strength"] * home_stats["defense_strength"] * league_avg
    
    # Loi de Poisson pour calculer les probabilités de scores exacts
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
            
    # Détermination du pronostic
    probs = [prob_home_win, prob_draw, prob_away_win]
    max_prob = max(probs)
    
    if max_prob == prob_home_win: prediction = f"Victoire {home_team}"
    elif max_prob == prob_away_win: prediction = f"Victoire {away_team}"
    else: prediction = "Match Nul"
    
    # Pronostic Buts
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

def get_tennis_matches():
    # On garde le tennis simulé pour l'instant (Étape 2)
    return [
        {"id": "t1", "player1": "C. Alcaraz", "player2": "J. Sinner", "sport": "tennis", "competition": "ATP Masters"}
    ]

def main():
    all_predictions = []
    
    # --- ANALYSE FOOTBALL ---
    for league_name, comp_code in COMPETITIONS.items():
        print(f"Analyse de {league_name}...")
        standings, matches = get_league_data(comp_code)
        
        if standings and matches:
            teams_stats, league_avg = calculate_team_stats(standings)
            
            # On prend les 3 prochains matchs pour ne pas surcharger l'affichage
            upcoming = matches.get("matches", [])[:3] 
            
            for match in upcoming:
                home = match["homeTeam"]["name"]
                away = match["awayTeam"]["name"]
                
                # Vérification qu'on a bien les stats des deux équipes
                if home in teams_stats and away in teams_stats:
                    pred = predict_football_match(home, away, teams_stats[home], teams_stats[away], league_avg)
                    
                    all_predictions.append({
                        "id": match["id"],
                        "home": home,
                        "away": away,
                        "sport": "football",
                        "competition": league_name,
                        **pred
                    })

    # --- ANALYSE TENNIS (Simulée) ---
    for match in get_tennis_matches():
        all_predictions.append({
            **match,
            "prediction": "Victoire C. Alcaraz",
            "reliability": 65.0,
            "sets_prediction": "Victoire C. Alcaraz en 2 sets",
            "sets_reliability": 48.8
        })

    # Sauvegarde
    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"{len(all_predictions)} pronostics générés avec succès.")

if __name__ == "__main__":
    main()
