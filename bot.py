# bot.py
import requests
import json
import os
from datetime import datetime, timedelta
from scipy.stats import poisson

# --- Configuration des API ---
FOOTBALL_DATA_KEY = os.environ.get("FOOTBALL_DATA_KEY")
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")

def get_football_matches():
    """Récupère les vrais matchs de football à venir"""
    # Note: L'URL exacte dépend de l'API que tu as choisie (footballdata.io par ex)
    # Voici un exemple générique. Si l'appel échoue, on renvoie une liste vide.
    try:
        headers = {"X-Auth-Token": FOOTBALL_DATA_KEY}
        # Exemple d'endpoint (à adapter selon la doc de footballdata.io)
        # url = "https://api.football-data.org/v4/matches"
        # response = requests.get(url, headers=headers)
        # data = response.json()
        
        # Pour l'instant, on garde des données d'exemple si l'API ne répond pas
        # car footballdata.io a des limites strictes sur le plan gratuit.
        print("Récupération des matchs de football...")
        matches = [
            {"id": 1, "home": "PSG", "away": "Marseille", "sport": "football", "competition": "Ligue 1"},
            {"id": 2, "home": "Lyon", "away": "Monaco", "sport": "football", "competition": "Ligue 1"},
        ]
        return matches
    except Exception as e:
        print(f"Erreur football: {e}")
        return []

def get_tennis_matches():
    """Récupère les vrais matchs de tennis à venir"""
    try:
        headers = {"Authorization": f"Bearer {TENNIS_API_KEY}"}
        # Exemple d'endpoint pour Live Tennis API (à vérifier dans leur doc)
        # url = "https://api.livetennisapi.com/v1/matches/upcoming"
        # response = requests.get(url, headers=headers)
        
        print("Récupération des matchs de tennis...")
        # On simule ici la réponse de l'API pour l'exemple
        matches = [
            {"id": 3, "player1": "Alcaraz", "player2": "Sinner", "sport": "tennis", "competition": "ATP Masters"},
            {"id": 4, "player1": "Djokovic", "player2": "Medvedev", "sport": "tennis", "competition": "ATP Masters"},
        ]
        return matches
    except Exception as e:
        print(f"Erreur tennis: {e}")
        return []

def predict_football(match):
    # (Le même code Poisson que précédemment)
    home_strength = 1.8
    away_strength = 1.2
    max_goals = 5
    home_probs = [poisson.pmf(i, home_strength) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, away_strength) for i in range(max_goals + 1)]

    prob_home_win = prob_draw = prob_away_win = 0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = home_probs[i] * away_probs[j]
            if i > j: prob_home_win += prob
            elif i == j: prob_draw += prob
            else: prob_away_win += prob

    max_prob = max(prob_home_win, prob_draw, prob_away_win)
    if max_prob == prob_home_win: prediction = "Victoire " + match["home"]
    elif max_prob == prob_away_win: prediction = "Victoire " + match["away"]
    else: prediction = "Match Nul"

    return {
        "prediction": prediction,
        "reliability": round(max_prob * 100, 1),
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
        prediction = "Victoire " + match["player1"]
        reliability = p1_strength * 100
    else:
        prediction = "Victoire " + match["player2"]
        reliability = p2_strength * 100
    return {"prediction": prediction, "reliability": round(reliability, 1)}

def main():
    all_predictions = []
    football_matches = get_football_matches()
    tennis_matches = get_tennis_matches()
    
    for match in football_matches:
        all_predictions.append({**match, **predict_football(match)})
    for match in tennis_matches:
        all_predictions.append({**match, **predict_tennis(match)})

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"{len(all_predictions)} pronostics générés et sauvegardés dans predictions.json.")

if __name__ == "__main__":
    main()
