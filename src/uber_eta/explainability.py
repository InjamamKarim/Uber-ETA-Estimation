"""Explainable AI for Regression: Minute-Level SHAP Attribution, Interactions, Stability Audit, and Compliance Artifacts."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from uber_eta.config import ETAConfig
from uber_eta.features import MODEL_FEATURE_COLUMNS


def compute_shap_bundle(
    median_model: Any,
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    xai_dir: Path,
    figures_dir: Path,
    feature_cols: List[str] | None = None,
    config: ETAConfig | None = None,
) -> Dict[str, Any]:
    """Run full XAI protocol on the median (tau=0.5) XGBoost model."""
    cfg = config or ETAConfig()
    cols = feature_cols or MODEL_FEATURE_COLUMNS
    xai_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_test = test_df[cols]
    explainer = shap.TreeExplainer(median_model)
    with open(xai_dir / "shap_explainer.pkl", "wb") as f:
        pickle.dump(explainer, f)

    shap_exp = explainer(X_test)
    shap_values = shap_exp.values
    base_value = float(np.mean(shap_exp.base_values))

    # 1. Global attribution sanity check (beeswarm + top features)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1]
    global_importance = [
        {"feature": cols[i], "mean_abs_shap_min": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    plt.figure(figsize=(9, 5.5))
    shap.plots.beeswarm(shap_exp, max_display=12, show=False)
    plt.title("Global Minute-Level Attribution (SHAP Beeswarm on Test Month 12)")
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Local waterfall for top 5% high-error predictions + frozen 100 audited explanations
    abs_err = np.abs(test_df["actual_eta_min"].to_numpy() - preds_df["pred_q50"].to_numpy())
    p95_thresh = float(np.quantile(abs_err, 0.95))
    high_err_pos = np.where(abs_err >= p95_thresh)[0]
    high_err_sorted = high_err_pos[np.argsort(abs_err[high_err_pos])[::-1]]

    for rank, pos in enumerate(high_err_sorted[:3]):
        plt.figure(figsize=(8.5, 4.8))
        shap.plots.waterfall(shap_exp[pos], max_display=10, show=False)
        trip_id = test_df.iloc[pos]["trip_id"]
        actual_v = test_df.iloc[pos]["actual_eta_min"]
        pred_v = preds_df.iloc[pos]["pred_q50"]
        plt.title(f"High-Error Trip {trip_id}: Actual={actual_v:.1f}m, Pred={pred_v:.1f}m")
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_waterfall_top_{rank + 1}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Freeze 100 audited local explanations (50 high-error + 50 representative)
    rng = np.random.default_rng(cfg.random_seed)
    n_high = min(50, len(high_err_sorted))
    high_sample = high_err_sorted[:n_high]
    remaining = np.setdiff1d(np.arange(len(test_df)), high_sample)
    rep_sample = rng.choice(remaining, size=min(100 - n_high, len(remaining)), replace=False)
    audit_positions = np.concatenate([high_sample, rep_sample])

    audited_records: List[Dict[str, Any]] = []
    for pos in audit_positions:
        row = test_df.iloc[pos]
        p_row = preds_df.iloc[pos]
        sv = shap_values[pos]
        top_drivers = sorted(
            [
                {"feature": cols[j], "value": float(X_test.iloc[pos, j]), "shap_min": round(float(sv[j]), 4)}
                for j in range(len(cols))
            ],
            key=lambda d: abs(d["shap_min"]),
            reverse=True,
        )[:6]
        audited_records.append(
            {
                "trip_id": str(row["trip_id"]),
                "city": str(row["city"]),
                "od_lane_id": str(row["od_lane_id"]),
                "actual_eta_min": float(row["actual_eta_min"]),
                "pred_q10": float(p_row["pred_q10"]),
                "pred_q50": float(p_row["pred_q50"]),
                "pred_q90": float(p_row["pred_q90"]),
                "abs_error_min": round(float(abs_err[pos]), 3),
                "baseline_eta_min": round(base_value, 3),
                "top_drivers": top_drivers,
            }
        )

    audit_path = xai_dir / "audited_local_explanations_100.json"
    audit_path.write_text(json.dumps(audited_records, indent=2))

    # 3. Interaction detection for regime shifts
    inter_n = min(300, len(X_test))
    inter_idx = rng.choice(len(X_test), size=inter_n, replace=False)
    inter_vals = explainer.shap_interaction_values(X_test.iloc[inter_idx])
    mean_abs_inter = np.mean(np.abs(inter_vals), axis=0)

    def _pair_inter(f1: str, f2: str) -> float:
        i1, i2 = cols.index(f1), cols.index(f2)
        return round(float(mean_abs_inter[i1, i2] + mean_abs_inter[i2, i1]), 4)

    regime_interactions = {
        "rain_x_rush_hour": _pair_inter("precipitation_mm", "is_rush_hour"),
        "airport_x_dwell_delta": _pair_inter("is_airport_pickup", "facility_hour_dwell_delta"),
        "distance_x_traffic": _pair_inter("distance_km", "h3_res9_traffic_index"),
    }

    # Plot top interaction strengths
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = list(regime_interactions.keys())
    vals = list(regime_interactions.values())
    ax.barh(names, vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.set_xlabel("Mean |SHAP Interaction| (minutes)")
    ax.set_title("Regime-Shift Feature Interactions Detected by TreeExplainer")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_interactions.png", dpi=150)
    plt.close(fig)

    # 4. Explanation stability audit across consecutive time windows for top-10 OD pairs
    stability_df, mean_rank_corr, min_rank_corr = compute_shap_stability_audit(
        test_df=test_df,
        shap_values=shap_values,
        feature_cols=cols,
        figures_dir=figures_dir,
    )

    return {
        "base_value_min": round(base_value, 4),
        "global_importance": global_importance,
        "regime_interactions": regime_interactions,
        "shap_stability_mean_corr": round(mean_rank_corr, 4),
        "shap_stability_min_corr": round(min_rank_corr, 4),
        "stability_df": stability_df,
        "audited_records": audited_records,
        "shap_values": shap_values,
        "shap_exp": shap_exp,
    }


def compute_shap_stability_audit(
    test_df: pd.DataFrame,
    shap_values: np.ndarray,
    feature_cols: List[str],
    figures_dir: Path | None = None,
    top_k_lanes: int = 10,
) -> Tuple[pd.DataFrame, float, float]:
    """Compute Spearman rank correlation of SHAP attributions across consecutive time windows for top-10 OD pairs."""
    top_lanes = test_df["od_lane_id"].value_counts().head(top_k_lanes).index.tolist()
    # Split test month into 4 consecutive weekly windows
    ts = test_df["timestamp"]
    week_bin = pd.qcut(ts.rank(method="first"), q=4, labels=["W1", "W2", "W3", "W4"])

    records = []
    for lane in top_lanes:
        lane_mask = (test_df["od_lane_id"] == lane).to_numpy()
        w_corrs = []
        prev_vec = None
        for w in ["W1", "W2", "W3", "W4"]:
            m = lane_mask & (week_bin == w).to_numpy()
            if m.sum() < 2:
                continue
            vec = np.mean(np.abs(shap_values[m]), axis=0)
            if prev_vec is not None:
                corr, _ = spearmanr(prev_vec, vec)
                if np.isfinite(corr):
                    w_corrs.append(float(corr))
            prev_vec = vec

        records.append(
            {
                "od_lane_id": lane,
                "n_trips": int(lane_mask.sum()),
                "mean_shap_rank_corr": round(float(np.mean(w_corrs)) if w_corrs else 1.0, 4),
                "min_shap_rank_corr": round(float(np.min(w_corrs)) if w_corrs else 1.0, 4),
            }
        )

    stability_df = pd.DataFrame(records)
    mean_corr = float(stability_df["mean_shap_rank_corr"].mean()) if len(stability_df) else 1.0
    min_corr = float(stability_df["min_shap_rank_corr"].min()) if len(stability_df) else 1.0

    if figures_dir is not None and len(stability_df) > 0:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        y_pos = np.arange(len(stability_df))
        ax.barh(y_pos, stability_df["mean_shap_rank_corr"], color="#1f77b4", alpha=0.85, label="Mean Rank Corr")
        ax.axvline(0.60, color="#d62728", ls="--", lw=1.8, label="Monitoring Threshold (0.60)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"Lane {i+1}: {lid[:15]}..." for i, lid in enumerate(stability_df["od_lane_id"])], fontsize=8)
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Spearman Rank Correlation Across Consecutive Windows")
        ax.set_title("SHAP Explanation Stability Audit (Top-10 High-Volume OD Lanes)")
        ax.legend(loc="lower right")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "shap_stability_heatmap.png", dpi=150)
        plt.close(fig)

    return stability_df, mean_corr, min_corr
