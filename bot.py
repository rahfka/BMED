import requests
import json
import os
from scipy.stats import poisson

# --- Configuration des API ---
ESPN_API_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")

def get_football_matches():
    leagues = {
        "Ligue 1": "fra.1",
        "Liga": "esp.1",
        "Bundesliga": "ger.1",
        "Premier League": "eng.1",
        "Serie A": "ita.1"
    }
    matches = []
    for league_name, league_code in leagues.items():
        try:
            url = f"{ESPN_API_BASE}/{league_code}/scoreboard"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            for event in data.get("events", []):
                # On garde les matchs en direct ou à venir
                state = event.get("status", {}).get("type", {}).get("state")
                if state in ["pre", "in"]:
                    competitions = event.get("competitions", [])
                    if not competitions: continue
                    competitors = competitions[0].get("competitors", [])
                    if len(competitors) < 2: continue

                    home_team = next((c for c in competitors if c.get("homeAway") == "home"), {}).get("team", {}).get("displayName", "Inconnu")
                    away_team = next((c for c in competitors if c.get("homeAway") == "away"), {}).get("team", {}).get("displayName", "Inconnu")
                    
                    if home_team != "Inconnu" and away_team != "Inconnu":
                        matches.append({
                            "id": event.get("id"),
                            "home": home_team,
                            "away": away_team,
                            "sport": "football",
                            "competition": league_name
                        })
        except Exception as e:
            print(f"Erreur avec {league_name}: {e}")
            
    # FALLBACK : Si aucune vraie donnée, on met du faux pour ne pas avoir un écran vide
    if not matches:
        print("Aucun match de foot trouvé via ESPN. Utilisation des données par défaut.")
        matches = [
            {"id": "f1", "home": "Paris SG", "away": "Marseille", "sport": "football", "competition": "Ligue 1"},
            {"id": "f2", "home": "Real Madrid", "away": "Barcelone", "sport": "football", "competition": "Liga"},
            {"id": "f3", "home": "Bayern Munich", "away": "Dortmund", "sport": "football", "competition": "Bundesliga"}
        ]
    return matches

def get_tennis_matches():
    # Pour tester le design, on force les données simulées pour le moment
    # (L'API Live Tennis est parfois lente ou limitée sur le plan gratuit)
    print("Utilisation des données tennis simulées pour garantir l'affichage.")
    return [
        {"id": "t1", "player1": "C. Alcaraz", "player2": "J. Sinner", "sport": "tennis", "competition": "ATP Masters"},
        {"id": "t2", "player1": "N. Djokovic", "player2": "D. Medvedev", "sport": "tennis", "competition": "ATP Masters"},
        {"id": "t3", "player1": "A. Zverev", "player2": "S. Tsitsipas", "sport": "tennis", "competition": "ATP 500"}
    ]

def predict_football(match):
    home_strength = 1.5
    away_strength = 1.0
    max_goals = 6
    home_probs = [poisson.pmf(i, home_strength) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, away_strength) for i in range(max_goals + 1)]

    prob_home_win = prob_draw = prob_away_win = 0
    prob_over_2_5 = 0
    
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = home_probs[i] * away_probs[j]
            if i > j: prob_home_win += prob
            elif i == j: prob_draw += prob
            else: prob_away_win += prob
            if (i + j) > 2.5: prob_over_2_5 += prob

    max_prob = max(prob_home_win, prob_draw, prob_away_win)
    if max_prob == prob_home_win: prediction = "Victoire " + match["home"]
    elif max_prob == prob_away_win: prediction = "Victoire " + match["away"]
    else: prediction = "Match Nul"

    if prob_over_2_5 > 0.5:
        goals_prediction = "Plus de 2.5 buts"
        goals_reliability = prob_over_2_5 * 100
    else:
        goals_prediction = "Moins de 2.5 buts"
        goals_reliability = (1 - prob_over_2_5) * 100

    return {
        "prediction": prediction,
        "reliability": round(max_prob * 100, 1),
        "goals_prediction": goals_prediction,
        "goals_reliability": round(goals_reliability, 1),
        "details": {
            "home_win": round(prob_home_win * 100, 1),
            "draw": round(prob_draw * 100, 1),
            "away_win": round(prob_away_win * 100, 1),
        }
    }

def predict_tennis(match):
    p1_strength = 0.65
    p2_strength = 0.35
    
    if p1_strength > p2_strength:
        winner, win_prob = match["player1"], p1_strength
    else:
        winner, win_prob = match["player2"], p2_strength

    prob_2_sets = win_prob * 0.75 
    prob_3_sets = win_prob * 0.25

    if prob_2_sets > prob_3_sets:
        sets_prediction = f"Victoire {winner} en 2 sets"
        sets_reliability = prob_2_sets * 100
    else:
        sets_prediction = f"Victoire {winner} en 3 sets"
        sets_reliability = prob_3_sets * 100

    return {
        "prediction": f"Victoire {winner}",
        "reliability": round(win_prob * 100, 1),
        "sets_prediction": sets_prediction,
        "sets_reliability": round(sets_reliability, 1)
    }

def main():
    all_predictions = []
    
    for match in get_football_matches():
        all_predictions.append({**match, **predict_football(match)})
        
    for match in get_tennis_matches():
        all_predictions.append({**match, **predict_tennis(match)})

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"{len(all_predictions)} pronostics générés avec succès.")

if __name__ == "__main__":
    main()
