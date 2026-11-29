"""Stage 4: Compare training and later data distributions using PSI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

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

NUMERIC_FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
    "gb_per_day",
]

PSI_THRESHOLD = 0.20


def calculate_psi(reference, current, numeric=False):
    """Calculate PSI between reference and current distributions."""
    reference = pd.Series(reference)
    current = pd.Series(current)

    if numeric:
        reference = pd.to_numeric(reference, errors="coerce")
        current = pd.to_numeric(current, errors="coerce")

        # Treat the known invalid sensor sentinel as missing.
        reference = reference.replace(-999, np.nan)
        current = current.replace(-999, np.nan)

        valid_reference = reference.dropna()
        if valid_reference.empty:
            return 0.0

        quantiles = valid_reference.quantile(
            np.linspace(0.1, 0.9, 9)
        ).to_numpy()

        internal_edges = np.unique(quantiles)
        edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))

        if len(edges) < 2:
            edges = np.array([-np.inf, np.inf])

        ref_counts = np.histogram(
            valid_reference, bins=edges
        )[0].astype(float)

        current_counts = np.histogram(
            current.dropna(), bins=edges
        )[0].astype(float)

        # Add a separate bucket for missing values.
        ref_counts = np.append(ref_counts, reference.isna().sum())
        current_counts = np.append(
            current_counts, current.isna().sum()
        )
    else:
        reference = reference.fillna("__MISSING__").astype(str)
        current = current.fillna("__MISSING__").astype(str)

        categories = sorted(set(reference) | set(current))
        ref_counts = reference.value_counts().reindex(
            categories, fill_value=0
        ).to_numpy(dtype=float)
        current_counts = current.value_counts().reindex(
            categories, fill_value=0
        ).to_numpy(dtype=float)

    epsilon = 1e-6
    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    current_pct = current_counts / max(current_counts.sum(), 1)

    ref_pct = np.clip(ref_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    return float(
        np.sum((current_pct - ref_pct) * np.log(current_pct / ref_pct))
    )


def main():
    with open("params.yaml", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    raw_dir = Path(params["data"]["raw_dir"])
    train = pd.read_csv(raw_dir / params["data"]["train_file"])
    later = pd.read_csv(raw_dir / params["data"]["later_file"])
    target = params["target"]["column"]

    # Use only the model input features and target.
    columns = FEATURES + [target]
    train = train[columns].copy()
    later = later[columns].copy()

    # Apply known invalid sensor handling consistently.
    for df in (train, later):
        df["video_minutes"] = df["video_minutes"].replace(-999, np.nan)

    # Correct known stuck Wi-Fi sensor readings in the training period.
    if "date" in pd.read_csv(raw_dir / params["data"]["train_file"],
                             usecols=["date"]).columns:
        dates = pd.read_csv(
            raw_dir / params["data"]["train_file"], usecols=["date"]
        )["date"].astype(str)

        stuck = (
            dates.between("2026-04-12", "2026-04-25")
            & (train["wifi_hours"] == 4.7)
        )
        train.loc[stuck, "wifi_hours"] = np.nan

    rows = []

    for feature in columns:
        is_numeric = feature in NUMERIC_FEATURES

        psi = calculate_psi(
            train[feature], later[feature], numeric=is_numeric
        )

        train_missing = float(train[feature].isna().mean() * 100)
        later_missing = float(later[feature].isna().mean() * 100)

        rows.append({
            "feature": feature,
            "type": "numeric" if is_numeric else "categorical",
            "train_missing_pct": round(train_missing, 2),
            "later_missing_pct": round(later_missing, 2),
            "missing_rate_change_pct": round(
                later_missing - train_missing, 2
            ),
            "psi": round(psi, 4),
            "drift_status": (
                "DRIFT" if psi >= PSI_THRESHOLD else "STABLE"
            ),
        })

    report = pd.DataFrame(rows)
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "stage4_drift_report.csv"
    json_path = output_dir / "stage4_drift_summary.json"

    report.to_csv(csv_path, index=False)

    summary = {
        "reference_dataset": str(raw_dir / params["data"]["train_file"]),
        "current_dataset": str(raw_dir / params["data"]["later_file"]),
        "psi_threshold": PSI_THRESHOLD,
        "features_checked": len(report),
        "drifted_features": report.loc[
            report["drift_status"] == "DRIFT", "feature"
        ].tolist(),
        "stable_features": report.loc[
            report["drift_status"] == "STABLE", "feature"
        ].tolist(),
        "overall_drift_detected": bool(
            (report["drift_status"] == "DRIFT").any()
        ),
    }

    json_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nSTAGE 4 - DATA DRIFT REPORT")
    print(report.to_string(index=False))
    print("\nOverall drift detected:", summary["overall_drift_detected"])
    print("Saved:", csv_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
