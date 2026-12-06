import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="BMED API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sort_key_competition_then_datetime(item: dict[str, Any]) -> tuple[str, int, float, str]:
    comp = str(item.get("competition") or item.get("tournament") or "Autres").strip().lower()
    raw_dt = str(item.get("kickoff_utc") or item.get("start_time") or "").strip()
    match_name = str(item.get("match") or "").strip().lower()
    if raw_dt:
        try:
            dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return (comp, 0, dt.timestamp(), match_name)
        except ValueError:
            pass
    return (comp, 1, float("inf"), match_name)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predictions")
def get_predictions():
    predictions_path = BASE_DIR / "predictions.json"
    headers = {"Cache-Control": "no-store, no-cache, must-revalidate"}
    try:
        with predictions_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("predictions"), list):
            sorted_preds = sorted(
                [p for p in data["predictions"] if isinstance(p, dict)],
                key=_sort_key_competition_then_datetime,
            )
            data["predictions"] = sorted_preds
            data["count"] = len(sorted_preds)
        return JSONResponse(content=data, headers=headers)
    except FileNotFoundError:
        return JSONResponse(
            content={"error": "Aucune prédiction trouvée.", "count": 0, "predictions": []},
            headers=headers,
        )
    except json.JSONDecodeError:
        return JSONResponse(
            content={"error": "Fichier de prédictions invalide.", "count": 0, "predictions": []},
            headers=headers,
        )


@app.get("/")
def read_root():
    index_path = BASE_DIR / "index.html"
    return FileResponse(index_path)
