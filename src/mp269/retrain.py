"""Stage 4: Retrain a candidate model and generate holdout predictions."""

import json
from pathlib import Path

import joblib
import pandas as pd

from mp269.cleaning import clean_training_data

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
    # Clean the original training dataset using Stage 2 logic.
    train_df, cleaning_report = clean_training_data()

    # Load later-arriving labeled data and holdout features.
    later_df = pd.read_csv("data/raw/later.csv")
    holdout_df = pd.read_csv("data/raw/holdout_features.csv")

    later_df = later_df[FEATURES + [TARGET]].copy()
    later_df["video_minutes"] = later_df["video_minutes"].replace(
        -999, float("nan")
    )

    # Retrain using all labeled data after evaluating the original model.
    combined_df = pd.concat(
        [train_df[FEATURES + [TARGET]], later_df],
        ignore_index=True,
    )

    candidate = joblib.load("models/model.joblib")
    candidate.fit(combined_df[FEATURES], combined_df[TARGET])

    model_path = Path("models/model_stage4_candidate.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, model_path)

    # Predict the unlabeled holdout dataset.
    holdout_X = holdout_df[FEATURES].copy()
    holdout_X["video_minutes"] = holdout_X["video_minutes"].replace(
        -999, float("nan")
    )
    holdout_predictions = candidate.predict(holdout_X)

    prediction_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "predicted_gb_per_day": holdout_predictions,
    })

    if "date" in holdout_df.columns:
        prediction_df.insert(1, "date", holdout_df["date"])

    prediction_path = Path("predictions/holdout_predictions.csv")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(prediction_path, index=False)

    report = {
        "training_rows_original_cleaned": int(len(train_df)),
        "later_rows_added": int(len(later_df)),
        "combined_training_rows": int(len(combined_df)),
        "holdout_rows_predicted": int(len(holdout_df)),
        "candidate_model": str(model_path),
        "holdout_predictions": str(prediction_path),
        "promotion_decision": (
            "Candidate saved separately; not promoted to champion "
            "because later-data R2 is negative and holdout labels "
            "are unavailable for independent evaluation."
        ),
        "stage2_cleaning_report": cleaning_report,
    }

    report_path = Path("reports/stage4_retraining_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nSTAGE 4 - RETRAINING AND HOLDOUT PREDICTIONS")
    print("Combined training rows:", len(combined_df))
    print("Holdout predictions:", len(prediction_df))
    print("Candidate model saved:", model_path)
    print("Predictions saved:", prediction_path)
    print("Report saved:", report_path)
    print("Champion model left unchanged.")


if __name__ == "__main__":
    main()
