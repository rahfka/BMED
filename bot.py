import requests
import json
import os
from scipy.stats import poisson

# --- Configuration des API ---
# L'API ESPN ne nécessite pas de clé, on la laisse vide.
ESPN_API_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")

def get_football_matches():
    """Récupère les matchs à venir pour les 5 grands championnats via l'API ESPN"""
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
            print(f"Récupération des matchs pour {league_name}...")
            url = f"{ESPN_API_BASE}/{league_code}/scoreboard"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()

            for event in data.get("events", []):
                # On ne garde que les matchs qui ne sont pas encore terminés
                if event.get("status", {}).get("type", {}).get("state") == "pre":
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
            print(f"Erreur lors de la récupération des données pour {league_name}: {e}")
    print(f"{len(matches)} matchs de football trouvés.")
    return matches

def get_tennis_matches():
    """Récupère les matchs de tennis en cours ou à venir via l'API Live Tennis"""
    if not TENNIS_API_KEY:
        print("Clé API Tennis non trouvée. Utilisation de données simulées.")
        return [
            {"id": "t1", "player1": "Alcaraz", "player2": "Sinner", "sport": "tennis", "competition": "ATP Masters"},
            {"id": "t2", "player1": "Djokovic", "player2": "Medvedev", "sport": "tennis", "competition": "ATP Masters"},
        ]
    
    headers = {"Authorization": f"Bearer {TENNIS_API_KEY}"}
    # On demande les matchs en direct ET à venir
    params = {"status": "live,upcoming"} 
    try:
        # L'URL exacte peut varier, vérifie la documentation de Live Tennis API
        url = "https://api.livetennisapi.com/v1/matches"
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        matches = []
        for item in data.get("data", []):
            if item.get("status") in ["live", "upcoming"]:
                matches.append({
                    "id": item.get("id"),
                    "player1": item.get("players", {}).get("p1", {}).get("name", "Joueur 1"),
                    "player2": item.get("players", {}).get("p2", {}).get("name", "Joueur 2"),
                    "sport": "tennis",
                    "competition": item.get("tournament", "Tournoi inconnu")
                })
        print(f"{len(matches)} matchs de tennis trouvés.")
        return matches
    except Exception as e:
        print(f"Erreur lors de la récupération des données de tennis: {e}")
        return [] # En cas d'erreur, on renvoie une liste vide pour ne pas bloquer le bot

# --- Fonctions de prédiction (conservées et adaptées) ---
def predict_football(match):
    # Modèle de Poisson simplifié (nécessiterait des données réelles pour être fiable)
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
    # Modèle simplifié (nécessiterait des données de classement pour être fiable)
    p1_strength = 0.6
    p2_strength = 0.4
    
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
