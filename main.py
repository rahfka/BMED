from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse # <-- Nouvel import
import json
import os

app = FastAPI(title="BMED API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predictions")
def get_predictions():
    try:
        with open("predictions.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        return {"error": "Aucune prédiction trouvée."}

# --- NOUVELLE ROUTE POUR TON SITE WEB ---
@app.get("/")
def read_root():
    # Sert le fichier index.html présent à la racine de ton projet
    return FileResponse("index.html")
