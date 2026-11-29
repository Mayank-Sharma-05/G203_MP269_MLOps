import logging
from app.json_logger import configure_logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

configure_logging()
logger = logging.getLogger("mp269_api")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="MP269 Mobile Data Usage API",
    version="1.0.0"
)


class PredictionInput(BaseModel):
    age: float
    screen_hours: float
    apps_installed: float
    plan_gb_limit: float
    video_minutes: float
    wifi_hours: float
    phone_tier: str
    circle: str


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(data: PredictionInput):
    try:
        input_df = pd.DataFrame([data.model_dump()])
        prediction = float(model.predict(input_df)[0])

        logger.info("Prediction successful")

        return {"predicted_gb_per_day": round(prediction, 4)}

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

