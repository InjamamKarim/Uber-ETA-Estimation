"""Production Evaluation Hierarchy: Central Accuracy, Tail Behavior, Uncertainty Quality, Temporal Stability, and Asymmetric Business Cost."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uber_eta.config import ETAConfig
from uber_eta.features import make_rolling_origin_splits
from uber_eta.models import QuantileXGBoostEnsemble


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-8, denom)
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denom))


def medae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.median(np.abs(y_true - y_pred)))


def p90_abs_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.quantile(np.abs(y_true - y_pred), 0.90))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def weighted_quantile_loss(y_true: np.ndarray, q_preds: Dict[float, np.ndarray]) -> float:
    """Standard probabilistic WQL across quantiles: 2 * sum_q sum_i L_q(y_i, yhat_i,q) / sum_i |y_i|."""
    total_abs_y = float(np.sum(np.abs(y_true)))
    if total_abs_y == 0:
        return 0.0
    total_pinball = 0.0
    for q, yhat in q_preds.items():
        diff = y_true - yhat
        total_pinball += float(np.sum(np.maximum(q * diff, (q - 1.0) * diff)))
    return float((2.0 * total_pinball) / (len(q_preds) * total_abs_y))


def scaled_quantile_loss(y_true: np.ndarray, q_preds: Dict[float, np.ndarray]) -> float:
    """Scaled Quantile Loss (SQL): average pinball loss normalized by mean |y|."""
    mean_abs_y = float(np.mean(np.abs(y_true)))
    if mean_abs_y == 0:
        return 0.0
    avg_pinball = float(np.mean([pinball_loss(y_true, yhat, q) for q, yhat in q_preds.items()]))
    return float(avg_pinball / mean_abs_y)


def empirical_coverage(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    return float(np.mean((y_true >= q_low) & (y_true <= q_high)))


def cost_weighted_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_under: float = 1.5,
    c_over: float = 1.0,
) -> float:
    """Asymmetric business-cost-weighted MAE.

    Under-prediction (y_true > y_pred): rider waits longer than promised -> penalty c_under.
    Over-prediction  (y_pred >= y_true): rider abandonment risk -> penalty c_over.
    """
    err = y_true - y_pred
    weights = np.where(err > 0, c_under, c_over)
    return float(np.mean(weights * np.abs(err)))


def evaluate_predictions(
    df: pd.DataFrame,
    preds_df: pd.DataFrame,
    config: ETAConfig | None = None,
) -> Dict[str, float]:
    """Compute all 5 tiers of the production evaluation hierarchy."""
    cfg = config or ETAConfig()
    y_true = df["actual_eta_min"].to_numpy()
    y_med = preds_df["pred_q50"].to_numpy()
    q10 = preds_df["pred_q10"].to_numpy()
    q90 = preds_df["pred_q90"].to_numpy()

    q_dict = {0.1: q10, 0.5: y_med, 0.9: q90}

    metrics = {
        "mae": mae(y_true, y_med),
        "rmse": rmse(y_true, y_med),
        "smape": smape(y_true, y_med),
        "medae": medae(y_true, y_med),
        "p90_abs_error": p90_abs_error(y_true, y_med),
        "wql": weighted_quantile_loss(y_true, q_dict),
        "sql": scaled_quantile_loss(y_true, q_dict),
        "coverage_80": empirical_coverage(y_true, q10, q90),
        "mean_width_80": float(np.mean(q90 - q10)),
        "cost_weighted_mae": cost_weighted_mae(
            y_true, y_med, c_under=cfg.cost_under_weight, c_over=cfg.cost_over_weight
        ),
    }

    if "pred_q025" in preds_df.columns and "pred_q975" in preds_df.columns:
        metrics["coverage_95"] = empirical_coverage(
            y_true, preds_df["pred_q025"].to_numpy(), preds_df["pred_q975"].to_numpy()
        )
        metrics["mean_width_95"] = float(
            np.mean(preds_df["pred_q975"].to_numpy() - preds_df["pred_q025"].to_numpy())
        )

    return {k: round(v, 4) for k, v in metrics.items()}


def evaluate_by_city(
    df: pd.DataFrame,
    preds_df: pd.DataFrame,
    config: ETAConfig | None = None,
) -> pd.DataFrame:
    """Compute full production metrics broken down by city."""
    rows: List[Dict[str, object]] = []
    for city, grp in df.groupby("city"):
        m = evaluate_predictions(grp, preds_df.loc[grp.index], config=config)
        m["city"] = city
        m["n_trips"] = len(grp)
        rows.append(m)
    return pd.DataFrame(rows).set_index("city").reset_index()


def compute_quantile_cost_curve(
    y_true: np.ndarray,
    preds_df: pd.DataFrame,
    c_under: float = 1.5,
    c_over: float = 1.0,
) -> Tuple[pd.DataFrame, float]:
    """Sweep effective quantile tau in [0.10, 0.90] to minimize asymmetric cost-weighted MAE."""
    taus = np.linspace(0.10, 0.90, 33)
    q10 = preds_df["pred_q10"].to_numpy()
    q50 = preds_df["pred_q50"].to_numpy()
    q90 = preds_df["pred_q90"].to_numpy()

    rows = []
    for tau in taus:
        if tau <= 0.5:
            alpha = (tau - 0.1) / 0.4
            y_hat = (1.0 - alpha) * q10 + alpha * q50
        else:
            alpha = (tau - 0.5) / 0.4
            y_hat = (1.0 - alpha) * q50 + alpha * q90
        c_mae = cost_weighted_mae(y_true, y_hat, c_under=c_under, c_over=c_over)
        raw_mae = mae(y_true, y_hat)
        rows.append({"tau": round(float(tau), 3), "cost_weighted_mae": round(c_mae, 4), "mae": round(raw_mae, 4)})

    curve_df = pd.DataFrame(rows)
    best_tau = float(curve_df.loc[curve_df["cost_weighted_mae"].idxmin(), "tau"])
    return curve_df, best_tau


def run_rolling_origin_evaluation(
    df: pd.DataFrame,
    config: ETAConfig | None = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run expanding rolling-origin validation: train 1..k, test k+1 (months 4..12)."""
    cfg = config or ETAConfig()
    fold_rows: List[Dict[str, object]] = []

    for train_df, test_df, train_end, test_month in make_rolling_origin_splits(
        df, min_train_months=cfg.rolling_min_train_months, max_month=cfg.n_months
    ):
        # Use last training month as calibration slice when >= 4 train months exist
        if train_end >= 4:
            cal_mask = train_df["month"] == train_end
            tr_sub = train_df[~cal_mask]
            val_sub = train_df[cal_mask]
        else:
            tr_sub = train_df
            val_sub = None

        ens = QuantileXGBoostEnsemble(
            quantiles=cfg.primary_quantiles,
            safety_quantiles=(),
            config=cfg,
        )
        ens.fit(tr_sub, val_df=val_sub, fit_lane_calibrator=True)
        preds = ens.predict(test_df)
        metrics = evaluate_predictions(test_df, preds, config=cfg)
        metrics["train_window"] = f"1-{train_end}"
        metrics["test_month"] = int(test_month)
        metrics["n_test"] = len(test_df)
        fold_rows.append(metrics)

    rolling_df = pd.DataFrame(fold_rows)
    rmse_mean = float(rolling_df["rmse"].mean())
    rmse_std = float(rolling_df["rmse"].std(ddof=1)) if len(rolling_df) > 1 else 0.0
    mae_mean = float(rolling_df["mae"].mean())
    mae_std = float(rolling_df["mae"].std(ddof=1)) if len(rolling_df) > 1 else 0.0

    stability_summary = {
        "rolling_rmse_mean": round(rmse_mean, 4),
        "rolling_rmse_cv": round(rmse_std / rmse_mean if rmse_mean > 0 else 0.0, 4),
        "rolling_mae_mean": round(mae_mean, 4),
        "rolling_mae_cv": round(mae_std / mae_mean if mae_mean > 0 else 0.0, 4),
        "rolling_min_coverage_80": round(float(rolling_df["coverage_80"].min()), 4),
    }
    return rolling_df, stability_summary


def save_evaluation_plots(
    rolling_df: pd.DataFrame,
    city_df: pd.DataFrame,
    cost_curve_df: pd.DataFrame,
    best_tau: float,
    figures_dir: Path,
) -> Dict[str, Path]:
    """Save production evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Rolling-origin stability plot
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(rolling_df["test_month"], rolling_df["mae"], marker="o", label="MAE (min)", color="#1f77b4", lw=2)
    ax1.plot(rolling_df["test_month"], rolling_df["rmse"], marker="s", label="RMSE (min)", color="#ff7f0e", lw=2)
    ax1.set_xlabel("Test Month")
    ax1.set_ylabel("Error (minutes)")
    ax1.set_title("Rolling-Origin Temporal Stability (Train 1..k -> Test k+1)")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(rolling_df["test_month"], rolling_df["coverage_80"] * 100, marker="^", ls="--", color="#2ca02c", label="80% Coverage (%)")
    ax2.axhline(70.0, color="#d62728", ls=":", lw=1.5, label="Min Coverage Contract (70%)")
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_ylim(50, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)
    p1 = figures_dir / "rolling_stability.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["rolling_stability"] = p1

    # 2. Cost-weighted MAE curve across quantile choices
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(cost_curve_df["tau"], cost_curve_df["cost_weighted_mae"], lw=2.2, color="#d62728", label="Cost-Weighted MAE (1.5x Under)")
    ax.plot(cost_curve_df["tau"], cost_curve_df["mae"], lw=1.8, ls="--", color="#1f77b4", label="Unweighted MAE")
    ax.axvline(best_tau, color="#2ca02c", ls=":", lw=1.8, label=f"Optimal tau* = {best_tau:.3f}")
    ax.set_xlabel("Effective Quantile Level (tau)")
    ax.set_ylabel("Loss (minutes-equivalent)")
    ax.set_title("Asymmetric Business Cost Optimization Across Quantile Levels")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p2 = figures_dir / "cost_weighted_mae_curve.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths["cost_curve"] = p2

    # 3. City-level MAE & 80% coverage
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(len(city_df))
    w = 0.35
    ax.bar(x - w / 2, city_df["mae"], width=w, label="MAE (min)", color="#1f77b4")
    ax.bar(x + w / 2, city_df["p90_abs_error"], width=w, label="P90 Abs Error (min)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(city_df["city"])
    ax.set_ylabel("Minutes")
    ax.set_title("Test Month 12 Accuracy & Tail Error by City")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    p3 = figures_dir / "city_accuracy_breakdown.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["city_breakdown"] = p3

    return paths
