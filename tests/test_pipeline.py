"""Unit and integration tests for the Uber ETA Estimation pipeline."""

import numpy as np
import pandas as pd

from uber_eta.config import ETAConfig
from uber_eta.data_generator import generate_eta_dataset
from uber_eta.evaluation import (
    cost_weighted_mae,
    empirical_coverage,
    evaluate_predictions,
    weighted_quantile_loss,
)
from uber_eta.features import (
    MODEL_FEATURE_COLUMNS,
    build_feature_table,
    make_rolling_origin_splits,
    make_temporal_split,
)
from uber_eta.models import QuantileXGBoostEnsemble, enforce_quantile_monotonicity
from uber_eta.monitoring import evaluate_monitoring_contract
from uber_eta.storytelling import generate_regression_narrative


def test_causal_features_no_future_leakage():
    cfg = ETAConfig(n_trips=600, random_seed=7)
    raw = generate_eta_dataset(cfg)
    feat1 = build_feature_table(raw, config=cfg)

    # Perturb the last 100 rows' target ETA drastically; first 400 rows must be identical
    raw_perturbed = raw.copy()
    raw_perturbed.loc[raw_perturbed.index[-100:], "actual_eta_min"] = 999.0
    feat2 = build_feature_table(raw_perturbed, config=cfg)

    pd.testing.assert_series_equal(
        feat1["historical_median_eta_28d"].iloc[:400],
        feat2["historical_median_eta_28d"].iloc[:400],
    )


def test_temporal_and_rolling_splits():
    cfg = ETAConfig(n_trips=1200, random_seed=11)
    raw = generate_eta_dataset(cfg)
    feat = build_feature_table(raw, config=cfg)
    tr, va, te = make_temporal_split(feat, config=cfg)

    assert set(tr["month"].unique()).issubset(set(cfg.train_months))
    assert set(va["month"].unique()).issubset(set(cfg.val_months))
    assert set(te["month"].unique()).issubset(set(cfg.test_months))
    assert tr["timestamp"].max() <= va["timestamp"].min()
    assert va["timestamp"].max() <= te["timestamp"].min()

    folds = list(make_rolling_origin_splits(feat, min_train_months=3, max_month=6))
    assert len(folds) == 3
    for f_tr, f_te, tr_end, te_month in folds:
        assert f_tr["month"].max() <= tr_end
        assert (f_te["month"] == te_month).all()


def test_quantile_monotonicity_and_ensemble():
    crossed = np.array([[12.0, 10.0, 15.0], [8.0, 9.0, 7.0]])
    fixed = enforce_quantile_monotonicity(crossed)
    assert np.all(fixed[:, 0] <= fixed[:, 1])
    assert np.all(fixed[:, 1] <= fixed[:, 2])

    cfg = ETAConfig(n_trips=1500, random_seed=99, min_lane_volume=10)
    raw = generate_eta_dataset(cfg)
    feat = build_feature_table(raw, config=cfg)
    tr, va, te = make_temporal_split(feat, config=cfg)

    ens = QuantileXGBoostEnsemble(config=cfg)
    ens.fit(tr, val_df=va, fit_lane_calibrator=True)
    preds = ens.predict(te)

    assert (preds["pred_q025"] <= preds["pred_q10"]).all()
    assert (preds["pred_q10"] <= preds["pred_q50"]).all()
    assert (preds["pred_q50"] <= preds["pred_q90"]).all()
    assert (preds["pred_q90"] <= preds["pred_q975"]).all()

    metrics = evaluate_predictions(te, preds, config=cfg)
    assert metrics["mae"] > 0
    assert 0.5 <= metrics["coverage_80"] <= 1.0


def test_asymmetric_cost_and_wql():
    y_true = np.array([10.0, 20.0])
    # 2 min under-prediction vs 2 min over-prediction
    y_under = np.array([8.0, 18.0])
    y_over = np.array([12.0, 22.0])

    c_under = cost_weighted_mae(y_true, y_under, c_under=1.5, c_over=1.0)
    c_over = cost_weighted_mae(y_true, y_over, c_under=1.5, c_over=1.0)
    assert c_under == 3.0
    assert c_over == 2.0
    assert c_under > c_over

    wql = weighted_quantile_loss(y_true, {0.5: y_true})
    assert wql == 0.0
    assert empirical_coverage(y_true, np.array([9.0, 19.0]), np.array([11.0, 21.0])) == 1.0


def test_narrative_and_monitoring_contract():
    shap_row = np.zeros(len(MODEL_FEATURE_COLUMNS))
    shap_row[0] = 4.2
    shap_row[9] = 3.1
    shap_row[13] = -0.8
    out = generate_regression_narrative(
        pred_q50=18.0,
        pred_q10=14.5,
        pred_q90=22.0,
        shap_row=shap_row,
        feature_cols=MODEL_FEATURE_COLUMNS,
        reference_etas=np.linspace(5.0, 25.0, 100),
    )
    assert "18.0 minutes" in out["narrative"]
    assert out["fidelity_score"] > 0.9

    healthy = evaluate_monitoring_contract(
        baseline_mae=2.0,
        current_rolling_mae=2.1,
        current_coverage_80=0.80,
        min_shap_rank_corr=0.78,
        mean_shap_rank_corr=0.85,
    )
    assert healthy["overall_status"] == "HEALTHY"

    alert = evaluate_monitoring_contract(
        baseline_mae=2.0,
        current_rolling_mae=2.6,  # +30% > 20%
        current_coverage_80=0.65,  # < 70%
        min_shap_rank_corr=0.52,   # < 0.60
        mean_shap_rank_corr=0.62,
    )
    assert alert["overall_status"] == "ALERT"
    assert all(c["status"] == "ALERT" for c in alert["checks"])
