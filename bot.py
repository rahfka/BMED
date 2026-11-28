import requests
import json
import os
from scipy.stats import poisson

def get_football_matches():
    # Données simulées (à remplacer par de vrais appels API plus tard)
    return [
        {"id": 1, "home": "PSG", "away": "Marseille", "sport": "football", "competition": "Ligue 1"},
        {"id": 2, "home": "Lyon", "away": "Monaco", "sport": "football", "competition": "Ligue 1"},
    ]

def get_tennis_matches():
    return [
        {"id": 3, "player1": "Alcaraz", "player2": "Sinner", "sport": "tennis", "competition": "ATP Masters"},
        {"id": 4, "player1": "Djokovic", "player2": "Medvedev", "sport": "tennis", "competition": "ATP Masters"},
    ]

def predict_football(match):
    home_strength = 1.8
    away_strength = 1.2
    max_goals = 6
    
    home_probs = [poisson.pmf(i, home_strength) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, away_strength) for i in range(max_goals + 1)]

    prob_home_win = prob_draw = prob_away_win = 0
    prob_over_2_5 = 0 # Probabilité qu'il y ait plus de 2.5 buts (donc 3 buts ou plus)
    
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = home_probs[i] * away_probs[j]
            if i > j: prob_home_win += prob
            elif i == j: prob_draw += prob
            else: prob_away_win += prob
            
            if (i + j) > 2.5: 
                prob_over_2_5 += prob

    # Pronostic 1X2
    max_prob = max(prob_home_win, prob_draw, prob_away_win)
    if max_prob == prob_home_win: prediction = "Victoire " + match["home"]
    elif max_prob == prob_away_win: prediction = "Victoire " + match["away"]
    else: prediction = "Match Nul"

    # Pronostic Buts (Over/Under 2.5)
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
    p1_strength = 0.7
    p2_strength = 0.3
    
    if p1_strength > p2_strength:
        winner = match["player1"]
        win_prob = p1_strength
    else:
        winner = match["player2"]
        win_prob = p2_strength

    # Simulation de la probabilité de gagner en 2 sets vs 3 sets
    # Si le joueur est très fort (ex: > 60%), il gagne souvent en 2 sets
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
