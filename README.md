# Uber ETA Estimation: Production-Grade Quantile Regression & Explainable Forecasts

A production-grade continuous ETA prediction system built with **Quantile XGBoost**, **H3 spatial indexing**, **Conformal & Per-Lane Residual Calibration**, **SHAP minute-level attribution**, **MLflow tracking**, and **stakeholder storytelling** (Narrashap adapter, Shapash web app, QBR scrollytelling deck, and Dstory-style city operations HTML audit).

## Architecture

- **Data & Leakage-Proof Temporal Features** (`src/uber_eta/data_generator.py`, `src/uber_eta/features.py`)
  - H3 hexagonal indexing at **Resolution 9** (~201m edge length) for local road context (`grid_disk`) and **Resolution 7** for macro supply-demand heatmaps.
  - Strictly causal trailing 28-day OD-pair median ETA, facility-hour dwell delta, and leakage-free delay-regime probability indicator.
  - Strict temporal holdout (Months 1–9 train, 10–11 validation, 12 test) and expanding rolling-origin validation (Months 4–12).
- **Quantile XGBoost Ensemble & Calibration** (`src/uber_eta/models.py`)
  - Five `reg:quantileerror` XGBoost models ($\tau \in \{0.025, 0.1, 0.5, 0.9, 0.975\}$) producing point forecasts plus 80% and 95% prediction intervals.
  - Monotonicity post-processor, Conformalized Quantile Regression (CQR), and per-lane `QuantileRegressor` residual calibration on high-volume OD pairs.
  - Full MLflow model & metric logging.
- **5-Tier Production Evaluation Hierarchy** (`src/uber_eta/evaluation.py`)
  - Tier 1 (Central): MAE, RMSE, SMAPE
  - Tier 2 (Tail): MedAE, P90 absolute error
  - Tier 3 (Uncertainty): Weighted Quantile Loss (WQL), Scaled Quantile Loss (SQL), Empirical Coverage
  - Tier 4 (Stability): Rolling-origin RMSE & MAE Coefficient of Variation (CV)
  - Tier 5 (Business Cost): Asymmetric Cost-Weighted MAE ($C_{\text{under}} = 1.5 \times C_{\text{over}}$) + optimal $\tau^*$ sweep
- **Explainability & Storytelling** (`src/uber_eta/explainability.py`, `src/uber_eta/storytelling.py`)
  - Minute-level `shap.TreeExplainer` beeswarm, high-error local waterfalls, regime-shift interaction detection, and top-10 OD lane SHAP rank-correlation stability audit.
  - Frozen set of 100 audited local explanations (`artifacts/xai/audited_local_explanations_100.json`).
  - Self-contained HTML reports (`city_ops_audit_report.html`, `qbr_scrollytelling_deck.html`) + Shapash interactive web app (`scripts/run_shapash_app.py`).
- **Monitoring Contract** (`src/uber_eta/monitoring.py`)
  - Automated alerts for rolling MAE drift (> +20%), 80% interval coverage (< 70%), and SHAP rank correlation (< 0.60).

## Quickstart

```bash
# Install package
.venv/bin/pip install --no-deps -e .

# Run test suite
.venv/bin/pytest -v

# Run full end-to-end pipeline
.venv/bin/python -m uber_eta.pipeline

# Launch interactive Shapash web app for operations analysts
.venv/bin/python scripts/run_shapash_app.py --port 8050
```
