"""Production Monitoring Contract for ETA Forecasting.

Automated checks:
(a) Rolling MAE exceeding +20% relative threshold vs baseline
(b) Empirical 80% interval coverage dropping below 70%
(c) SHAP rank correlation falling below 0.60 for top-10 OD pairs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from uber_eta.config import ETAConfig


def evaluate_monitoring_contract(
    baseline_mae: float,
    current_rolling_mae: float,
    current_coverage_80: float,
    min_shap_rank_corr: float,
    mean_shap_rank_corr: float,
    config: ETAConfig | None = None,
) -> Dict[str, Any]:
    """Evaluate all three production monitoring contract rules."""
    cfg = config or ETAConfig()
    mae_rel_increase = (
        (current_rolling_mae - baseline_mae) / baseline_mae if baseline_mae > 0 else 0.0
    )

    alerts: List[Dict[str, Any]] = []

    mae_breach = mae_rel_increase > cfg.max_rolling_mae_increase_pct
    alerts.append(
        {
            "rule": "rolling_mae_drift",
            "threshold": f"<= +{cfg.max_rolling_mae_increase_pct * 100:.0f}% vs baseline",
            "baseline_mae": round(baseline_mae, 4),
            "observed_mae": round(current_rolling_mae, 4),
            "relative_change_pct": round(mae_rel_increase * 100, 2),
            "status": "ALERT" if mae_breach else "OK",
        }
    )

    cov_breach = current_coverage_80 < cfg.min_interval_coverage
    alerts.append(
        {
            "rule": "interval_coverage_floor",
            "threshold": f">= {cfg.min_interval_coverage * 100:.0f}%",
            "observed_coverage_80_pct": round(current_coverage_80 * 100, 2),
            "status": "ALERT" if cov_breach else "OK",
        }
    )

    shap_breach = min_shap_rank_corr < cfg.min_shap_rank_corr
    alerts.append(
        {
            "rule": "shap_explanation_stability",
            "threshold": f">= {cfg.min_shap_rank_corr:.2f} rank corr (top-10 OD pairs)",
            "observed_min_rank_corr": round(min_shap_rank_corr, 4),
            "observed_mean_rank_corr": round(mean_shap_rank_corr, 4),
            "status": "ALERT" if shap_breach else "OK",
        }
    )

    overall = "ALERT" if any(a["status"] == "ALERT" for a in alerts) else "HEALTHY"
    return {
        "overall_status": overall,
        "checks": alerts,
    }


def save_monitoring_report(report: Dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    return output_path
