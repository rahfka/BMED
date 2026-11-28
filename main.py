# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json

app = FastAPI(title="BMED API")

# Autoriser les requêtes depuis ton futur site (GitHub Pages, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En production, remplace "*" par l'URL de ton site
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predictions")
def get_predictions():
    """Retourne toutes les prédictions générées par le bot."""
    try:
        with open("predictions.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        return {"error": "Aucune prédiction trouvée. Le bot n'a pas encore tourné."}

@app.get("/")
def read_root():
    return {"message": "Bienvenue sur l'API de BMED. Utilise l'endpoint /predictions."}
