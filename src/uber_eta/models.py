"""Quantile XGBoost Ensemble, Monotonicity Post-Processor, Conformal Calibration & Per-Lane Residual Calibrators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import QuantileRegressor

from uber_eta.config import ETAConfig
from uber_eta.features import MODEL_FEATURE_COLUMNS


def enforce_quantile_monotonicity(preds: np.ndarray) -> np.ndarray:
    """Sort predicted quantiles across columns so q_low <= q_med <= q_high holds row-wise."""
    return np.sort(preds, axis=1)


@dataclass
class ConformalCalibrator:
    """Conformalized Quantile Regression (CQR) additive margin to achieve target coverage."""

    target_coverage: float = 0.80
    margin: float = 0.0

    def fit(self, y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> "ConformalCalibrator":
        scores = np.maximum(q_low - y_true, y_true - q_high)
        n = len(scores)
        level = np.ceil((n + 1) * self.target_coverage) / n
        level = float(np.clip(level, 0.0, 1.0))
        self.margin = float(np.quantile(scores, level))
        return self

    def apply(self, q_low: np.ndarray, q_high: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.maximum(1.0, q_low - self.margin), q_high + self.margin


class PerLaneResidualCalibrator:
    """Lightweight per-lane quantile regressor on XGBoost residuals for high-volume OD pairs.

    Uses weather (precipitation_mm, wind_kmh) and facility_throughput_z to adjust
    lower/median/upper bounds on high-volume OD lanes.
    """

    RESIDUAL_FEATURES = ["precipitation_mm", "wind_kmh", "facility_throughput_z"]

    def __init__(self, min_lane_volume: int = 25, quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)):
        self.min_lane_volume = min_lane_volume
        self.quantiles = quantiles
        self.lane_models: Dict[str, Dict[float, QuantileRegressor]] = {}

    def fit(
        self,
        df: pd.DataFrame,
        y_true: np.ndarray,
        y_pred_median: np.ndarray,
    ) -> "PerLaneResidualCalibrator":
        residuals = y_true - y_pred_median
        lane_counts = df["od_lane_id"].value_counts()
        eligible_lanes = lane_counts[lane_counts >= self.min_lane_volume].index.tolist()

        for lane in eligible_lanes:
            mask = (df["od_lane_id"] == lane).to_numpy()
            X_lane = df.loc[mask, self.RESIDUAL_FEATURES].to_numpy()
            r_lane = residuals[mask]
            q_models: Dict[float, QuantileRegressor] = {}
            for q in self.quantiles:
                qr = QuantileRegressor(quantile=q, alpha=0.01, solver="highs")
                qr.fit(X_lane, r_lane)
                q_models[q] = qr
            self.lane_models[lane] = q_models
        return self

    def predict_adjustments(self, df: pd.DataFrame) -> np.ndarray:
        """Return (N, len(quantiles)) residual adjustment matrix (0 for non-eligible lanes)."""
        adj = np.zeros((len(df), len(self.quantiles)), dtype=np.float64)
        if not self.lane_models:
            return adj

        lanes = df["od_lane_id"].to_numpy()
        X_all = df[self.RESIDUAL_FEATURES].to_numpy()

        for lane, q_models in self.lane_models.items():
            idx = np.where(lanes == lane)[0]
            if len(idx) == 0:
                continue
            X_lane = X_all[idx]
            for j, q in enumerate(self.quantiles):
                # Dampen extreme residual extrapolations to +/- 8 min
                adj[idx, j] = np.clip(q_models[q].predict(X_lane), -8.0, 8.0)
        return adj


class QuantileXGBoostEnsemble:
    """Ensemble of XGBoost quantile regressors with monotonicity, CQR, and per-lane calibration."""

    def __init__(
        self,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
        safety_quantiles: Tuple[float, ...] = (0.025, 0.975),
        feature_cols: Optional[List[str]] = None,
        config: Optional[ETAConfig] = None,
    ):
        self.cfg = config or ETAConfig()
        self.quantiles = tuple(sorted(quantiles))
        self.safety_quantiles = tuple(sorted(safety_quantiles))
        self.all_quantiles = tuple(sorted(set(self.quantiles) | set(self.safety_quantiles)))
        self.feature_cols = feature_cols or MODEL_FEATURE_COLUMNS

        self.models: Dict[float, xgb.XGBRegressor] = {}
        self.cqr_80 = ConformalCalibrator(target_coverage=self.cfg.target_coverage_80)
        self.cqr_95 = ConformalCalibrator(target_coverage=self.cfg.target_coverage_95)
        self.lane_calibrator = PerLaneResidualCalibrator(
            min_lane_volume=self.cfg.min_lane_volume,
            quantiles=self.quantiles,
        )

    def _make_xgb(self, q: float) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=220,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=10,
            reg_lambda=1.5,
            random_state=self.cfg.random_seed,
            n_jobs=4,
            tree_method="hist",
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        fit_lane_calibrator: bool = True,
    ) -> "QuantileXGBoostEnsemble":
        X_train = train_df[self.feature_cols]
        y_train = train_df["actual_eta_min"].to_numpy()

        eval_set = None
        if val_df is not None and len(val_df) > 0:
            eval_set = [(val_df[self.feature_cols], val_df["actual_eta_min"].to_numpy())]

        for q in self.all_quantiles:
            model = self._make_xgb(q)
            if eval_set is not None:
                model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
            else:
                model.fit(X_train, y_train, verbose=False)
            self.models[q] = model

        # Fit per-lane residual calibrators and CQR on held-out validation slice if provided
        cal_df = val_df if (val_df is not None and len(val_df) > 0) else train_df
        X_cal = cal_df[self.feature_cols]
        y_cal = cal_df["actual_eta_min"].to_numpy()

        raw_primary = self._predict_raw_quantiles(X_cal, self.quantiles)
        med_idx = self.quantiles.index(0.5)

        if fit_lane_calibrator:
            self.lane_calibrator.fit(cal_df, y_cal, raw_primary[:, med_idx])
            adj = self.lane_calibrator.predict_adjustments(cal_df)
            cal_primary = enforce_quantile_monotonicity(
                np.column_stack(
                    [
                        raw_primary[:, 0] + adj[:, 0] * 0.25,
                        raw_primary[:, 1] + adj[:, 1] * 0.15,
                        raw_primary[:, 2] + adj[:, 2] * 0.25,
                    ]
                )
            )
        else:
            cal_primary = enforce_quantile_monotonicity(raw_primary)

        # Fit conformal calibrator for 80% interval
        self.cqr_80.fit(y_cal, cal_primary[:, 0], cal_primary[:, -1])

        # Fit conformal calibrator for 95% safety interval
        if 0.025 in self.models and 0.975 in self.models:
            raw_safety = enforce_quantile_monotonicity(
                self._predict_raw_quantiles(X_cal, self.safety_quantiles)
            )
            self.cqr_95.fit(y_cal, raw_safety[:, 0], raw_safety[:, -1])

        return self

    def _predict_raw_quantiles(self, X: pd.DataFrame, quantiles: Tuple[float, ...]) -> np.ndarray:
        cols = [self.models[q].predict(X) for q in quantiles]
        return np.column_stack(cols)

    def predict(
        self,
        df: pd.DataFrame,
        apply_cqr: bool = True,
        apply_lane_cal: bool = True,
    ) -> pd.DataFrame:
        """Predict monotonic point & interval ETAs (80% and 95% intervals)."""
        X = df[self.feature_cols]
        raw_primary = self._predict_raw_quantiles(X, self.quantiles)

        if apply_lane_cal and self.lane_calibrator.lane_models:
            adj = self.lane_calibrator.predict_adjustments(df)
            raw_primary = np.column_stack(
                [
                    raw_primary[:, 0] + adj[:, 0] * 0.25,
                    raw_primary[:, 1] + adj[:, 1] * 0.15,
                    raw_primary[:, 2] + adj[:, 2] * 0.25,
                ]
            )

        mono = enforce_quantile_monotonicity(np.maximum(1.0, raw_primary))
        q_low, q_med, q_high = mono[:, 0], mono[:, 1], mono[:, 2]

        if apply_cqr:
            q_low_cal, q_high_cal = self.cqr_80.apply(q_low, q_high)
            # Re-enforce monotonicity after conformal widening
            mono_cal = enforce_quantile_monotonicity(np.column_stack([q_low_cal, q_med, q_high_cal]))
            q_low, q_med, q_high = mono_cal[:, 0], mono_cal[:, 1], mono_cal[:, 2]

        out = pd.DataFrame(
            {
                "pred_q10": np.round(q_low, 3),
                "pred_q50": np.round(q_med, 3),
                "pred_q90": np.round(q_high, 3),
            },
            index=df.index,
        )

        if 0.025 in self.models and 0.975 in self.models:
            raw_safety = enforce_quantile_monotonicity(
                np.maximum(1.0, self._predict_raw_quantiles(X, self.safety_quantiles))
            )
            s_low, s_high = raw_safety[:, 0], raw_safety[:, 1]
            if apply_cqr:
                s_low, s_high = self.cqr_95.apply(s_low, s_high)
            s_low = np.minimum(s_low, q_low)
            s_high = np.maximum(s_high, q_high)
            out["pred_q025"] = np.round(s_low, 3)
            out["pred_q975"] = np.round(s_high, 3)

        return out

    def save_and_log_mlflow(
        self,
        models_dir: Path,
        metrics: Optional[Dict[str, float]] = None,
        experiment_name: str = "uber-eta-quantile-xgboost",
    ) -> str:
        """Save all quantile boosters + calibration metadata and log to MLflow."""
        models_dir.mkdir(parents=True, exist_ok=True)
        for q, model in self.models.items():
            model.save_model(models_dir / f"xgb_quantile_{q:.3f}.json")

        meta = {
            "quantiles": list(self.quantiles),
            "safety_quantiles": list(self.safety_quantiles),
            "feature_cols": self.feature_cols,
            "cqr_80_margin": self.cqr_80.margin,
            "cqr_95_margin": self.cqr_95.margin,
            "n_calibrated_lanes": len(self.lane_calibrator.lane_models),
        }
        meta_path = models_dir / "ensemble_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2))

        mlflow.set_tracking_uri(f"sqlite:///{self.cfg.project_root / 'mlflow.db'}")
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="quantile_xgboost_ensemble") as run:
            mlflow.log_params(
                {
                    "quantiles": str(self.quantiles),
                    "safety_quantiles": str(self.safety_quantiles),
                    "cqr_80_margin": round(self.cqr_80.margin, 4),
                    "cqr_95_margin": round(self.cqr_95.margin, 4),
                    "n_calibrated_lanes": len(self.lane_calibrator.lane_models),
                    "cost_under_weight": self.cfg.cost_under_weight,
                    "cost_over_weight": self.cfg.cost_over_weight,
                }
            )
            if metrics:
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
            for q, model in self.models.items():
                q_tag = f"xgb_q_{int(round(q * 1000)):03d}"
                mlflow.xgboost.log_model(model, name=q_tag)
            mlflow.log_artifact(str(meta_path))
            return run.info.run_id
