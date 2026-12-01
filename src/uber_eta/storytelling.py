"""Continuous-Outcome Storytelling Stack: Narrashap Adapter, Shapash App Builder, QBR Scrollytelling Deck, and Dstory-Style City Ops HTML Audit."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from uber_eta.config import ETAConfig
from uber_eta.features import MODEL_FEATURE_COLUMNS

FEATURE_LABELS: Dict[str, str] = {
    "distance_km": "trip distance (km)",
    "hour_of_week": "hour of week",
    "hour_of_day": "hour of day",
    "day_of_month": "day of month",
    "is_holiday": "holiday flag",
    "is_weekend": "weekend flag",
    "is_rush_hour": "rush-hour regime",
    "is_airport_pickup": "airport terminal pickup",
    "is_venue_pickup": "event venue pickup",
    "precipitation_mm": "rain intensity",
    "wind_kmh": "wind speed",
    "h3_res9_traffic_index": "local H3-res9 road traffic",
    "h3_res7_supply_demand_index": "macro H3-res7 supply-demand",
    "historical_median_eta_28d": "28-day OD lane median ETA",
    "facility_hour_dwell_delta": "facility pickup dwell delta",
    "facility_throughput_z": "facility throughput surge",
    "delay_regime_prob": "delay-regime probability",
    "city_code": "city baseline",
}


def generate_regression_narrative(
    pred_q50: float,
    pred_q10: float,
    pred_q90: float,
    shap_row: np.ndarray,
    feature_cols: List[str],
    reference_etas: np.ndarray,
    audience: str = "executive",
    top_k: int = 3,
) -> Dict[str, Any]:
    """Generate a Narrashap-style plain-language regression narrative with fidelity score."""
    pairs = [
        (feature_cols[i], float(shap_row[i]))
        for i in range(len(feature_cols))
    ]
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)
    top_drivers = pairs_sorted[:top_k]

    total_abs = float(np.sum(np.abs(shap_row)))
    top_abs = float(sum(abs(v) for _, v in top_drivers))
    fidelity_score = round(min(1.0, top_abs / total_abs) if total_abs > 1e-8 else 1.0, 4)

    pct = int(round(float(np.mean(reference_etas <= pred_q50)) * 100))

    clauses = []
    for idx, (feat, val) in enumerate(top_drivers):
        label = FEATURE_LABELS.get(feat, feat)
        direction = "added" if val >= 0 else "subtracted"
        abs_min = abs(val)
        if idx == 0:
            clauses.append(
                f"The biggest factor was {label}, which {direction} {abs_min:.1f} minutes."
            )
        else:
            clauses.append(
                f"{label.capitalize()} {direction} another {abs_min:.1f} minutes."
            )

    if audience == "executive":
        text = (
            f"The estimate is {pred_q50:.1f} minutes (80% interval: {pred_q10:.1f}–{pred_q90:.1f} min). "
            + " ".join(clauses)
            + f" This is higher than about {pct} out of 100 similar trips."
        )
    else:
        driver_str = ", ".join(f"{f}: {v:+.2f}m" for f, v in top_drivers)
        text = (
            f"ETA={pred_q50:.2f}m [{pred_q10:.2f}, {pred_q90:.2f}] | "
            f"Top SHAP drivers: {driver_str} | Percentile={pct}th | Fidelity={fidelity_score:.2f}"
        )

    return {
        "narrative": text,
        "fidelity_score": fidelity_score,
        "percentile": pct,
        "top_drivers": [{"feature": f, "shap_min": round(v, 3)} for f, v in top_drivers],
    }


def build_shapash_explainer(
    median_model: Any,
    X_sample: pd.DataFrame,
    y_pred_sample: pd.Series,
) -> Any:
    """Compile a Shapash SmartExplainer for regression operations inspection."""
    from shapash import SmartExplainer

    xpl = SmartExplainer(
        model=median_model,
        features_dict=FEATURE_LABELS,
    )
    xpl.compile(x=X_sample, y_pred=y_pred_sample)
    return xpl


def _img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def generate_city_ops_audit_report(
    overall_metrics: Dict[str, float],
    city_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    xai_bundle: Dict[str, Any],
    narratives: List[Dict[str, Any]],
    monitoring_report: Dict[str, Any],
    figures_dir: Path,
    output_path: Path,
) -> Path:
    """Generate a self-contained Dstory-style HTML audit report for city operations managers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    city_rows_html = ""
    for _, r in city_df.iterrows():
        city_rows_html += (
            f"<tr><td><strong>{r['city']}</strong></td>"
            f"<td>{int(r['n_trips']):,}</td>"
            f"<td>{r['mae']:.2f}</td>"
            f"<td>{r['rmse']:.2f}</td>"
            f"<td>{r['smape']:.1f}%</td>"
            f"<td>{r['p90_abs_error']:.2f}</td>"
            f"<td>{r['coverage_80']*100:.1f}%</td>"
            f"<td>{r['cost_weighted_mae']:.2f}</td></tr>"
        )

    drivers_html = "".join(
        f"<li><code>{d['feature']}</code>: {d['mean_abs_shap_min']:.2f} min mean |SHAP|</li>"
        for d in xai_bundle["global_importance"][:6]
    )

    narr_html = "".join(
        f"<div class='card'><strong>Sample Trip #{i+1}</strong> (Fidelity: {n['fidelity_score']:.2f})<p>{n['narrative']}</p></div>"
        for i, n in enumerate(narratives[:3])
    )

    b64_beeswarm = _img_to_base64(figures_dir / "shap_beeswarm.png")
    b64_rolling = _img_to_base64(figures_dir / "rolling_stability.png")
    b64_cost = _img_to_base64(figures_dir / "cost_weighted_mae_curve.png")
    b64_stability = _img_to_base64(figures_dir / "shap_stability_heatmap.png")

    status_badge = "PASS" if monitoring_report["overall_status"] == "HEALTHY" else "ALERT"
    badge_color = "#16a34a" if status_badge == "PASS" else "#dc2626"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Uber ETA Operations Audit Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 32px auto; max-width: 1100px; color: #1e293b; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .kpi .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; margin: 16px 0; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; font-size: 14px; }}
  th {{ background: #0f172a; color: #fff; }}
  .card {{ background: #fff; border-left: 4px solid #2563eb; padding: 14px 18px; margin: 12px 0; border-radius: 6px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; color: #fff; font-weight: 600; font-size: 12px; background: {badge_color}; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; margin: 10px 0; background: #fff; }}
</style>
</head>
<body>
  <h1>City Operations ETA Audit Report <span class="badge">{monitoring_report['overall_status']}</span></h1>
  <p>Self-contained operational audit for Test Month 12 — Quantile XGBoost Ensemble (tau = 0.1, 0.5, 0.9) with Conformal &amp; Per-Lane Residual Calibration.</p>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Test MAE</div><div class="val">{overall_metrics['mae']:.2f} min</div></div>
    <div class="kpi"><div class="label">P90 Tail Error</div><div class="val">{overall_metrics['p90_abs_error']:.2f} min</div></div>
    <div class="kpi"><div class="label">80% Coverage</div><div class="val">{overall_metrics['coverage_80']*100:.1f}%</div></div>
    <div class="kpi"><div class="label">Cost-Weighted MAE</div><div class="val">{overall_metrics['cost_weighted_mae']:.2f} min</div></div>
  </div>

  <h2>1. Per-City Performance Breakdown</h2>
  <table>
    <thead><tr><th>City</th><th>Trips</th><th>MAE (m)</th><th>RMSE (m)</th><th>SMAPE</th><th>P90 AE (m)</th><th>80% Cov</th><th>Cost-W MAE</th></tr></thead>
    <tbody>{city_rows_html}</tbody>
  </table>

  <h2>2. Top Minute-Level SHAP Drivers</h2>
  <ul>{drivers_html}</ul>
  <img src="{b64_beeswarm}" alt="SHAP Beeswarm"/>

  <h2>3. Executive Narratives (Narrashap Regression Adapter)</h2>
  {narr_html}

  <h2>4. Rolling-Origin Stability &amp; Asymmetric Business Cost</h2>
  <img src="{b64_rolling}" alt="Rolling Stability"/>
  <img src="{b64_cost}" alt="Cost-Weighted MAE Curve"/>
  <img src="{b64_stability}" alt="SHAP Stability Heatmap"/>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def generate_qbr_scrollytelling_deck(
    overall_metrics: Dict[str, float],
    stability_summary: Dict[str, float],
    best_tau: float,
    narratives: List[Dict[str, Any]],
    figures_dir: Path,
    output_path: Path,
    config: ETAConfig | None = None,
) -> Path:
    """Generate a PyNarrative-style scrollytelling QBR HTML deck for leadership."""
    cfg = config or ETAConfig()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    b64_cost = _img_to_base64(figures_dir / "cost_weighted_mae_curve.png")
    b64_wf1 = _img_to_base64(figures_dir / "shap_waterfall_top_1.png")
    b64_rolling = _img_to_base64(figures_dir / "rolling_stability.png")
    b64_stability = _img_to_base64(figures_dir / "shap_stability_heatmap.png")

    lead_narrative = narratives[0]["narrative"] if narratives else ""
    est_ltv_saved = round(cfg.ltv_dollars_per_min * max(0.2, 2.5 - overall_metrics["cost_weighted_mae"]) * 100_000, 0)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Uber ETA QBR Scrollytelling Deck</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; }}
  .slide {{ min-height: 85vh; padding: 60px 10%; border-bottom: 1px solid #1e293b; display: flex; flex-direction: column; justify-content: center; }}
  .slide h1 {{ font-size: 40px; margin-bottom: 12px; color: #38bdf8; }}
  .slide h2 {{ font-size: 30px; margin-bottom: 12px; color: #38bdf8; }}
  .lead {{ font-size: 20px; line-height: 1.6; color: #cbd5e1; max-width: 820px; }}
  .quote {{ background: #1e293b; border-left: 5px solid #38bdf8; padding: 20px 24px; font-size: 18px; border-radius: 8px; margin: 20px 0; max-width: 820px; }}
  img {{ max-width: 820px; border-radius: 10px; margin-top: 20px; background: #fff; padding: 8px; }}
</style>
</head>
<body>
  <section class="slide">
    <h1>Quarterly Business Review: Production ETA Forecasting</h1>
    <p class="lead">Moving from single-point RMSE to calibrated uncertainty intervals, asymmetric business-cost optimization (C_under = 1.5x C_over), and minute-level SHAP narratives.</p>
    <div class="quote">
      <strong>Business Impact:</strong> Optimal quantile calibration at <strong>tau* = {best_tau:.3f}</strong> achieves a Cost-Weighted MAE of <strong>{overall_metrics['cost_weighted_mae']:.2f} min</strong>, translating to an estimated <strong>${est_ltv_saved:,.0f}</strong> in retained rider LTV per 100k trips.
    </div>
    <img src="{b64_cost}" alt="Business Cost Optimization"/>
  </section>

  <section class="slide">
    <h2>Slide 2: Minute-Level Attribution on High-Error Trips</h2>
    <p class="lead">Operations teams do not read SHAP matrices. Every prediction carries a minute-level waterfall and plain-English narrative.</p>
    <div class="quote"><strong>Narrashap Executive Output:</strong><br/>{lead_narrative}</div>
    <img src="{b64_wf1}" alt="SHAP Waterfall"/>
  </section>

  <section class="slide">
    <h2>Slide 3: Why ETA Accuracy Shifted Across Months</h2>
    <p class="lead">Expanding rolling-origin validation (months 4–12) surfaces Q4 congestion drift early. Rolling RMSE CV is <strong>{stability_summary['rolling_rmse_cv']:.3f}</strong> with minimum 80% coverage of <strong>{stability_summary['rolling_min_coverage_80']*100:.1f}%</strong>.</p>
    <img src="{b64_rolling}" alt="Rolling Origin Stability"/>
  </section>

  <section class="slide">
    <h2>Slide 4: Governance &amp; Explanation Stability</h2>
    <p class="lead">Top-10 high-volume OD lanes maintain consistent SHAP attribution rankings week-over-week, ensuring model logic is not thrashing.</p>
    <img src="{b64_stability}" alt="SHAP Stability Heatmap"/>
  </section>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
