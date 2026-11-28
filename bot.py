# bot.py
import requests
import json
import os
from datetime import datetime, timedelta
import numpy as np
from scipy.stats import poisson

# --- Configuration des API (à stocker dans les variables d'environnement de GitHub) ---
# Pour l'exemple, on utilise SportScore (sans clé) et footballdata (clé gratuite)
FOOTBALL_DATA_KEY = os.environ.get("FOOTBALL_DATA_KEY", "TA_CLE_ICI")

def get_football_matches():
    """Récupère les matchs de football à venir sur 48h (simulation via SportScore/API publique)"""
    # Note: L'endpoint exact dépend de l'API. Ici, on simule une récupération.
    # Dans un vrai code, on appellerait : requests.get("https://api.sportscore.com/football/fixtures?date=today")
    matches = [
        {"id": 1, "home": "PSG", "away": "Marseille", "sport": "football", "competition": "Ligue 1"},
        {"id": 2, "home": "Lyon", "away": "Monaco", "sport": "football", "competition": "Ligue 1"},
    ]
    return matches

def get_tennis_matches():
    """Récupère les matchs de tennis à venir sur 48h (simulation)"""
    # Dans un vrai code : requests.get("https://api.livetennisapi.com/matches?status=upcoming", headers={"Authorization": "Bearer TA_CLE"})
    matches = [
        {"id": 3, "player1": "Alcaraz", "player2": "Sinner", "sport": "tennis", "competition": "ATP Masters"},
    ]
    return matches

def predict_football(match):
    """
    Modèle de Poisson simple pour estimer les probabilités.
    Nécessite des données de forme/force des équipes (ici, on simule avec des valeurs fixes).
    """
    # Simulation de la force des équipes (à remplacer par des données réelles)
    home_strength = 1.8  # Espérance de buts de l'équipe à domicile
    away_strength = 1.2  # Espérance de buts de l'équipe à l'extérieur

    # Calcul de la probabilité de chaque score possible (0-0 à 5-5)
    max_goals = 5
    home_probs = [poisson.pmf(i, home_strength) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, away_strength) for i in range(max_goals + 1)]

    prob_home_win = 0
    prob_draw = 0
    prob_away_win = 0

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = home_probs[i] * away_probs[j]
            if i > j:
                prob_home_win += prob
            elif i == j:
                prob_draw += prob
            else:
                prob_away_win += prob

    # Détermination du pronostic et du pourcentage de fiabilité
    max_prob = max(prob_home_win, prob_draw, prob_away_win)
    if max_prob == prob_home_win:
        prediction = "Victoire " + match["home"]
    elif max_prob == prob_away_win:
        prediction = "Victoire " + match["away"]
    else:
        prediction = "Match Nul"

    # Le pourcentage de fiabilité est simplement la probabilité maximale (en %)
    reliability = round(max_prob * 100, 1)

    return {
        "prediction": prediction,
        "reliability": reliability,
        "details": {
            "home_win": round(prob_home_win * 100, 1),
            "draw": round(prob_draw * 100, 1),
            "away_win": round(prob_away_win * 100, 1),
        }
    }

def predict_tennis(match):
    """Modèle simple pour le tennis basé sur un différentiel de classement (simulé)"""
    # Simulation de la force des joueurs
    p1_strength = 0.7  # Probabilité de victoire simulée
    p2_strength = 0.3

    if p1_strength > p2_strength:
        prediction = "Victoire " + match["player1"]
        reliability = p1_strength * 100
    else:
        prediction = "Victoire " + match["player2"]
        reliability = p2_strength * 100

    return {
        "prediction": prediction,
        "reliability": round(reliability, 1)
    }

def main():
    all_predictions = []
    
    # 1. Récupération des matchs
    football_matches = get_football_matches()
    tennis_matches = get_tennis_matches()
    
    # 2. Analyse et prédiction
    for match in football_matches:
        pred = predict_football(match)
        all_predictions.append({**match, **pred})
        
    for match in tennis_matches:
        pred = predict_tennis(match)
        all_predictions.append({**match, **pred})

    # 3. Sauvegarde dans un fichier JSON pour l'API
    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"{len(all_predictions)} pronostics générés et sauvegardés.")

if __name__ == "__main__":
    main()
