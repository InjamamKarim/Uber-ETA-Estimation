"""Launch the Shapash interactive web app for operations analysts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import xgboost as xgb

from uber_eta.config import ETAConfig
from uber_eta.features import MODEL_FEATURE_COLUMNS
from uber_eta.storytelling import build_shapash_explainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Shapash ETA Web App")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    cfg = ETAConfig()
    model_path = cfg.models_dir / "xgb_quantile_0.500.json"
    sample_path = cfg.xai_dir / "shapash_sample.parquet"

    if not model_path.exists() or not sample_path.exists():
        raise FileNotFoundError(
            "Run `python -m uber_eta.pipeline` first to generate trained models and sample data."
        )

    model = xgb.XGBRegressor()
    model.load_model(model_path)

    df = pd.read_parquet(sample_path)
    X_sample = df[MODEL_FEATURE_COLUMNS]
    y_pred = pd.Series(model.predict(X_sample), index=X_sample.index, name="pred_eta_min")

    xpl = build_shapash_explainer(model, X_sample, y_pred)
    print(f"Starting Shapash web app on http://127.0.0.1:{args.port} ...")
    xpl.run_app(title_story="Uber ETA Estimation - Operations Analyst Explorer", port=args.port)


if __name__ == "__main__":
    main()
