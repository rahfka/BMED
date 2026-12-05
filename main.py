import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="BMED API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predictions")
def get_predictions():
    predictions_path = BASE_DIR / "predictions.json"
    try:
        with predictions_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"error": "Aucune prédiction trouvée.", "count": 0, "predictions": []}


@app.get("/")
def read_root():
    index_path = BASE_DIR / "index.html"
    return FileResponse(index_path)
