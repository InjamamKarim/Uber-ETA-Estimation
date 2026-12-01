"""End-to-end training, evaluation, XAI, storytelling, and monitoring pipeline."""

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np

from uber_eta.config import ETAConfig
from uber_eta.data_generator import generate_eta_dataset
from uber_eta.evaluation import (
    compute_quantile_cost_curve,
    evaluate_by_city,
    evaluate_predictions,
    run_rolling_origin_evaluation,
    save_evaluation_plots,
)
from uber_eta.explainability import compute_shap_bundle
from uber_eta.features import MODEL_FEATURE_COLUMNS, build_feature_table, make_temporal_split
from uber_eta.models import QuantileXGBoostEnsemble
from uber_eta.monitoring import evaluate_monitoring_contract, save_monitoring_report
from uber_eta.storytelling import (
    generate_city_ops_audit_report,
    generate_qbr_scrollytelling_deck,
    generate_regression_narrative,
)


def run_pipeline(config: ETAConfig | None = None) -> Dict[str, Any]:
    cfg = config or ETAConfig()
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.xai_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Generating 12-month multi-city trip dataset...")
    raw_df = generate_eta_dataset(cfg)

    print("[2/6] Building leakage-proof H3 & causal temporal features...")
    feat_df = build_feature_table(raw_df, config=cfg)
    train_df, val_df, test_df = make_temporal_split(feat_df, config=cfg)

    print(
        f"      Split sizes -> Train (M1-9): {len(train_df):,}, "
        f"Val (M10-11): {len(val_df):,}, Test (M12): {len(test_df):,}"
    )

    print("[3/6] Training Quantile XGBoost Ensemble + CQR + Per-Lane Calibrators...")
    ensemble = QuantileXGBoostEnsemble(
        quantiles=cfg.primary_quantiles,
        safety_quantiles=cfg.safety_quantiles,
        config=cfg,
    )
    ensemble.fit(train_df, val_df=val_df, fit_lane_calibrator=True)
    val_preds = ensemble.predict(val_df)
    test_preds = ensemble.predict(test_df)

    val_metrics = evaluate_predictions(val_df, val_preds, config=cfg)
    test_metrics = evaluate_predictions(test_df, test_preds, config=cfg)
    city_df = evaluate_by_city(test_df, test_preds, config=cfg)

    cost_curve_df, best_tau = compute_quantile_cost_curve(
        test_df["actual_eta_min"].to_numpy(),
        test_preds,
        c_under=cfg.cost_under_weight,
        c_over=cfg.cost_over_weight,
    )

    mlflow_run_id = ensemble.save_and_log_mlflow(
        models_dir=cfg.models_dir,
        metrics={**{f"val_{k}": v for k, v in val_metrics.items()}, **{f"test_{k}": v for k, v in test_metrics.items()}},
    )

    print("[4/6] Running expanding rolling-origin validation (Months 4-12)...")
    rolling_df, stability_summary = run_rolling_origin_evaluation(feat_df, config=cfg)
    save_evaluation_plots(
        rolling_df=rolling_df,
        city_df=city_df,
        cost_curve_df=cost_curve_df,
        best_tau=best_tau,
        figures_dir=cfg.figures_dir,
    )

    print("[5/6] Computing SHAP minute-level attribution, interactions & stability audit...")
    xai_bundle = compute_shap_bundle(
        median_model=ensemble.models[0.5],
        test_df=test_df,
        preds_df=test_preds,
        xai_dir=cfg.xai_dir,
        figures_dir=cfg.figures_dir,
        feature_cols=MODEL_FEATURE_COLUMNS,
        config=cfg,
    )

    # Save sample for Shapash interactive app
    test_df.head(500).to_parquet(cfg.xai_dir / "shapash_sample.parquet", index=False)
    xai_bundle["stability_df"].to_csv(cfg.xai_dir / "shap_stability_top10_lanes.csv", index=False)

    # Generate Narrashap executive narratives for top-3 high-error trips
    abs_err = np.abs(test_df["actual_eta_min"].to_numpy() - test_preds["pred_q50"].to_numpy())
    top_err_pos = np.argsort(abs_err)[::-1][:5]
    ref_etas = test_df["actual_eta_min"].to_numpy()
    narratives = []
    for pos in top_err_pos:
        p_row = test_preds.iloc[pos]
        narratives.append(
            generate_regression_narrative(
                pred_q50=float(p_row["pred_q50"]),
                pred_q10=float(p_row["pred_q10"]),
                pred_q90=float(p_row["pred_q90"]),
                shap_row=xai_bundle["shap_values"][pos],
                feature_cols=MODEL_FEATURE_COLUMNS,
                reference_etas=ref_etas,
                audience="executive",
            )
        )

    print("[6/6] Evaluating monitoring contract & generating HTML storytelling reports...")
    monitoring_report = evaluate_monitoring_contract(
        baseline_mae=val_metrics["mae"],
        current_rolling_mae=test_metrics["mae"],
        current_coverage_80=test_metrics["coverage_80"],
        min_shap_rank_corr=xai_bundle["shap_stability_min_corr"],
        mean_shap_rank_corr=xai_bundle["shap_stability_mean_corr"],
        config=cfg,
    )
    save_monitoring_report(monitoring_report, cfg.reports_dir / "monitoring_contract_report.json")

    city_df.to_csv(cfg.reports_dir / "city_breakdown.csv", index=False)
    rolling_df.to_csv(cfg.reports_dir / "rolling_origin_metrics.csv", index=False)
    cost_curve_df.to_csv(cfg.reports_dir / "quantile_cost_curve.csv", index=False)

    summary = {
        "mlflow_run_id": mlflow_run_id,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_cost_tau": best_tau,
        "stability_summary": stability_summary,
        "xai_top_features": xai_bundle["global_importance"][:6],
        "regime_interactions": xai_bundle["regime_interactions"],
        "shap_stability_mean_corr": xai_bundle["shap_stability_mean_corr"],
        "shap_stability_min_corr": xai_bundle["shap_stability_min_corr"],
        "monitoring_status": monitoring_report["overall_status"],
        "sample_narratives": narratives[:3],
    }
    (cfg.reports_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))

    generate_city_ops_audit_report(
        overall_metrics=test_metrics,
        city_df=city_df,
        rolling_df=rolling_df,
        xai_bundle=xai_bundle,
        narratives=narratives,
        monitoring_report=monitoring_report,
        figures_dir=cfg.figures_dir,
        output_path=cfg.reports_dir / "city_ops_audit_report.html",
    )
    generate_qbr_scrollytelling_deck(
        overall_metrics=test_metrics,
        stability_summary=stability_summary,
        best_tau=best_tau,
        narratives=narratives,
        figures_dir=cfg.figures_dir,
        output_path=cfg.reports_dir / "qbr_scrollytelling_deck.html",
        config=cfg,
    )

    print(f"Pipeline complete! Monitoring status: {monitoring_report['overall_status']}")
    return summary


if __name__ == "__main__":
    run_pipeline()
