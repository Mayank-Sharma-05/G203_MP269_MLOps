"""Stage 4: Evaluate the current model on later-arriving data."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
    "phone_tier",
    "circle",
]

TARGET = "gb_per_day"


def main():
    model_path = Path("models/model.joblib")
    later_path = Path("data/raw/later.csv")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not later_path.exists():
        raise FileNotFoundError(f"Evaluation data not found: {later_path}")

    model = joblib.load(model_path)
    later = pd.read_csv(later_path)

    X = later[FEATURES].copy()
    y_true = later[TARGET].astype(float)

    # Handle the known invalid sensor sentinel consistently.
    X["video_minutes"] = X["video_minutes"].replace(-999, float("nan"))

    predictions = model.predict(X)

    mae = float(mean_absolute_error(y_true, predictions))
    rmse = float(mean_squared_error(y_true, predictions) ** 0.5)
    r2 = float(r2_score(y_true, predictions))

    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_df = pd.DataFrame({
        "record_id": later["record_id"],
        "actual_gb_per_day": y_true,
        "predicted_gb_per_day": predictions,
        "absolute_error": (y_true - predictions).abs(),
    })

    prediction_path = Path("predictions/later_predictions.csv")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(prediction_path, index=False)

    report = {
        "model": str(model_path),
        "evaluation_dataset": str(later_path),
        "evaluation_rows": int(len(later)),
        "metric": "MAE",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }

    report_path = output_dir / "stage4_later_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSTAGE 4 - LATER DATA EVALUATION")
    print(f"Evaluation rows: {len(later)}")
    print(f"MAE:  {mae:.4f} GB/day")
    print(f"RMSE: {rmse:.4f} GB/day")
    print(f"R2:   {r2:.4f}")
    print("Saved report:", report_path)
    print("Saved predictions:", prediction_path)


if __name__ == "__main__":
    main()
