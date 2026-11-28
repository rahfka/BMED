import os
import json
import requests
from datetime import datetime, timedelta
from scipy.stats import poisson

# --- Configuration ESPN (sans clé) ---
ESPN_SOCCER_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ESPN_STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/soccer"

LEAGUES = {
    "Ligue 1": "fra.1",
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Serie A": "ita.1",
    "Bundesliga": "ger.1"
}

def get_upcoming_matches(league_code, days_ahead=2):
    """Récupère les matchs à venir sur plusieurs jours via l'API ESPN"""
    all_matches = []
    # On vérifie aujourd'hui, demain et après-demain
    for i in range(days_ahead + 1):
        date_str = (datetime.now() + timedelta(days=i)).strftime("%Y%m%d")
        try:
            url = f"{ESPN_SOCCER_URL}/{league_code}/scoreboard?dates={date_str}"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            for event in data.get("events", []):
                # On ne garde que les matchs qui n'ont pas encore commencé (state == "pre")
                state = event.get("status", {}).get("type", {}).get("state")
                if state == "pre":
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
                            "away": away_name,
                            "date": event.get("date")
                        })
        except Exception as e:
            print(f"⚠️ Erreur pour la date {date_str} de {league_code}: {e}")
            
    # On déduplique les matchs (au cas où un match apparaît sur deux jours)
    unique_matches = {m["id"]: m for m in all_matches}.values()
    return list(unique_matches)

def get_standings(league_code):
    """Récupère le classement avec la BONNE URL (sans 'site')"""
    try:
        url = f"{ESPN_STANDINGS_URL}/{league_code}/standings"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        teams_stats = {}
        # On parcourt la structure pour trouver les équipes et leurs stats
        def parse_entries(obj):
            if isinstance(obj, dict):
                if "standings" in obj and isinstance(obj["standings"], dict):
                    entries = obj["standings"].get("entries", [])
                    for entry in entries:
                        team_name = entry.get("team", {}).get("displayName")
                        if not team_name: continue
                        
                        stats_dict = {}
                        for s in entry.get("stats", []):
                            if "name" in s and "value" in s:
                                stats_dict[s["name"]] = s["value"]
                        
                        # On cherche les stats de buts (les noms peuvent varier)
                        goals_for = stats_dict.get("pointsFor") or stats_dict.get("goalsFor") or 0
                        goals_against = stats_dict.get("pointsAgainst") or stats_dict.get("goalsAgainst") or 0
                        played = stats_dict.get("gamesPlayed") or 0
                        
                        if played > 0:
                            teams_stats[team_name] = {
                                "played": played,
                                "goals_for": goals_for,
                                "goals_against": goals_against
                            }
                for value in obj.values():
                    parse_entries(value)
            elif isinstance(obj, list):
                for item in obj:
                    parse_entries(item)
        
        parse_entries(data)
        print(f"✅ {len(teams_stats)} équipes trouvées dans le classement de {league_code}")
        return teams_stats
    except Exception as e:
        print(f"❌ Erreur classement {league_code}: {e}")
        return {}

def calculate_strengths(teams_stats):
    """Calcule les forces d'attaque et de défense"""
    if not teams_stats:
        return {}, 1.35
    
    total_goals = sum(t["goals_for"] + t["goals_against"] for t in teams_stats.values())
    total_matches = sum(t["played"] for t in teams_stats.values())
    league_avg = (total_goals / (total_matches * 2)) if total_matches > 0 else 1.35
    
    for stats in teams_stats.values():
        stats["attack_strength"] = (stats["goals_for"] / stats["played"]) / league_avg if league_avg > 0 else 1.0
        stats["defense_strength"] = (stats["goals_against"] / stats["played"]) / league_avg if league_avg > 0 else 1.0
        
    return teams_stats, league_avg

def predict_match(home_stats, away_stats, league_avg):
    """Modèle de Poisson pour calculer les probabilités"""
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
    if max_prob == prob_home: prediction = f"Victoire {home_stats.get('name', 'Domicile')}"
    elif max_prob == prob_away: prediction = f"Victoire {away_stats.get('name', 'Extérieur')}"
    else: prediction = "Match Nul"
    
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
            "xg_away": round(xg_away, 2)
        }
    }

def main():
    all_predictions = []
    found_football = False
    
    for league_name, league_code in LEAGUES.items():
        print(f"\n--- Analyse de {league_name} ---")
        
        # 1. Récupérer les matchs des 2 prochains jours
        matches = get_upcoming_matches(league_code, days_ahead=2)
        if not matches:
            print(f"⚠️ Aucun match à venir trouvé pour {league_name} (même en regardant 2 jours en avant).")
            continue
            
        print(f"✅ {len(matches)} matchs à venir trouvés.")
        
        # 2. Récupérer et calculer les forces des équipes
        standings = get_standings(league_code)
        teams_stats, league_avg = calculate_strengths(standings)
        
        # On ajoute le nom dans les stats pour l'affichage
        for team, stats in teams_stats.items():
            stats["name"] = team
            
        # 3. Générer les pronostics pour les 3 premiers matchs
        for match in matches[:3]:
            home_stats = teams_stats.get(match["home"])
            away_stats = teams_stats.get(match["away"])
            
            if not home_stats or not away_stats:
                print(f"⚠️ Stats manquantes pour {match['home']} vs {match['away']}")
                continue
                
            pred = predict_match(home_stats, away_stats, league_avg)
            all_predictions.append({
                "id": match["id"],
                "home": match["home"],
                "away": match["away"],
                "sport": "football",
                "competition": league_name,
                **pred
            })
            found_football = True

    # --- Secours si vraiment aucun match (au cas où) ---
    if not found_football:
        print("\n⚠️ AUCUN MATCH DE FOOTBALL RÉCUPÉRÉ. Ajout de données de secours.")
        all_predictions.append({
            "id": 999, "home": "Paris SG", "away": "Marseille", "sport": "football", "competition": "Ligue 1 (Secours)",
            "prediction": "Victoire Paris SG", "reliability": 55.5,
            "goals_prediction": "Plus de 2.5 buts", "goals_reliability": 60.0,
            "details": {"home_win": 55.5, "draw": 25.0, "away_win": 19.5, "xg_home": 1.8, "xg_away": 1.1}
        })

    # --- Tennis (on garde le simulé pour l'instant) ---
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
