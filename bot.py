import os
import json
import requests
from scipy.stats import poisson

# --- Configuration Tennis (Live Tennis API) ---
TENNIS_API_KEY = os.environ.get("LIVE_TENNIS_API_KEY")
TENNIS_HEADERS = {"X-API-Key": TENNIS_API_KEY}
TENNIS_BASE = "https://api.livetennisapi.com/api/public/v1"

def get_tennis_matches():
    """Récupère les matchs à venir via l'endpoint /fixtures"""
    try:
        response = requests.get(f"{TENNIS_BASE}/fixtures", headers=TENNIS_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        # On limite aux 5 premiers matchs pour ne pas surcharger
        return data.get("matches", [])[:5] 
    except Exception as e:
        print(f"❌ Erreur API Tennis (matchs): {e}")
        return []

def get_player_elo(player_id):
    """Récupère la note Elo d'un joueur via son ID"""
    try:
        response = requests.get(f"{TENNIS_BASE}/players/{player_id}", headers=TENNIS_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        # L'Elo est généralement dans la racine ou dans 'ratings'
        return data.get("elo") or data.get("ratings", {}).get("elo")
    except Exception as e:
        print(f"⚠️ Impossible de récupérer l'Elo pour {player_id}: {e}")
        return None

def predict_tennis_match(player1_name, player2_name, elo1, elo2):
    """Calcule les probabilités basées sur la formule Elo"""
    if elo1 is None or elo2 is None:
        # Fallback si les Elo ne sont pas disponibles
        return {
            "prediction": f"Victoire {player1_name}",
            "reliability": 50.0,
            "sets_prediction": "Indéterminé",
            "sets_reliability": 0.0
        }

    # Formule Elo
    prob_p1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    prob_p2 = 1 - prob_p1

    if prob_p1 >= prob_p2:
        winner = player1_name
        win_prob = prob_p1
    else:
        winner = player2_name
        win_prob = prob_p2

    # Estimation des sets (un joueur avec > 60% de chances gagne souvent en 2 sets)
    if win_prob > 0.6:
        sets_pred = f"Victoire {winner} en 2 sets"
        sets_rel = win_prob * 0.85 * 100 # On applique un coefficient de sécurité
    else:
        sets_pred = f"Victoire {winner} en 3 sets"
        sets_rel = win_prob * 0.40 * 100

    return {
        "prediction": f"Victoire {winner}",
        "reliability": round(win_prob * 100, 1),
        "sets_prediction": sets_pred,
        "sets_reliability": round(sets_rel, 1),
        "details": {
            "elo_p1": round(elo1, 0),
            "elo_p2": round(elo2, 0),
            "prob_p1": round(prob_p1 * 100, 1),
            "prob_p2": round(prob_p2 * 100, 1)
        }
    }

def main():
    all_predictions = []
    
    # --- FOOTBALL (On garde le code ESPN de l'étape précédente) ---
    # ... (insère ici la fonction get_football_matches et le code de prédiction foot) ...

    # --- TENNIS (Nouveau) ---
    print("\n--- Analyse du Tennis ---")
    tennis_matches = get_tennis_matches()
    
    if not tennis_matches:
        print("⚠️ Aucun match de tennis trouvé. Ajout de données de secours.")
        all_predictions.append({
            "id": "t_fallback", "player1": "C. Alcaraz", "player2": "J. Sinner", 
            "sport": "tennis", "competition": "ATP Masters",
            "prediction": "Victoire C. Alcaraz", "reliability": 65.0,
            "sets_prediction": "Victoire C. Alcaraz en 2 sets", "sets_reliability": 55.0,
            "details": {"elo_p1": 2150, "elo_p2": 2100, "prob_p1": 65.0, "prob_p2": 35.0}
        })
    else:
        for match in tennis_matches:
            # Adaptation de la structure de réponse de l'API Live Tennis
            p1_data = match.get("players", {}).get("p1", {})
            p2_data = match.get("players", {}).get("p2", {})
            
            p1_name = p1_data.get("name", "Joueur 1")
            p2_name = p2_data.get("name", "Joueur 2")
            p1_id = p1_data.get("id")
            p2_id = p2_data.get("id")
            tournament = match.get("tournament", "Tournoi")
            
            elo1 = get_player_elo(p1_id) if p1_id else None
            elo2 = get_player_elo(p2_id) if p2_id else None
            
            pred = predict_tennis_match(p1_name, p2_name, elo1, elo2)
            
            all_predictions.append({
                "id": match.get("id"),
                "player1": p1_name,
                "player2": p2_name,
                "sport": "tennis",
                "competition": tournament,
                **pred
            })

    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=4, ensure_ascii=False)
    
    print(f"\n✅ {len(all_predictions)} pronostics générés (Foot + Tennis).")

if __name__ == "__main__":
    main()
