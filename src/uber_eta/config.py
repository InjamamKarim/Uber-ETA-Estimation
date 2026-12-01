"""Central configuration for the Uber ETA Estimation pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CitySpec:
    name: str
    center_lat: float
    center_lon: float
    airport_lat: float
    airport_lon: float
    venue_lat: float
    venue_lon: float
    base_speed_kmh: float
    congestion_factor: float


CITIES: Dict[str, CitySpec] = {
    "San Francisco": CitySpec(
        name="San Francisco",
        center_lat=37.7749,
        center_lon=-122.4194,
        airport_lat=37.6213,
        airport_lon=-122.3790,
        venue_lat=37.7680,
        venue_lon=-122.3877,
        base_speed_kmh=28.0,
        congestion_factor=1.15,
    ),
    "New York": CitySpec(
        name="New York",
        center_lat=40.7580,
        center_lon=-73.9855,
        airport_lat=40.6413,
        airport_lon=-73.7781,
        venue_lat=40.7505,
        venue_lon=-73.9934,
        base_speed_kmh=22.0,
        congestion_factor=1.35,
    ),
    "Chicago": CitySpec(
        name="Chicago",
        center_lat=41.8781,
        center_lon=-87.6298,
        airport_lat=41.9742,
        airport_lon=-87.9073,
        venue_lat=41.8807,
        venue_lon=-87.6742,
        base_speed_kmh=30.0,
        congestion_factor=1.05,
    ),
}


@dataclass
class ETAConfig:
    random_seed: int = 42
    n_trips: int = 36_000
    start_date: str = "2025-01-01"
    n_months: int = 12

    # H3 spatial indexing resolutions
    h3_res_local: int = 9      # ~201m edge length for local road context
    h3_res_macro: int = 7      # ~1.22km edge length for supply-demand heatmaps

    # Temporal split boundaries (month indices 1..12)
    train_months: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
    val_months: Tuple[int, ...] = (10, 11)
    test_months: Tuple[int, ...] = (12,)
    rolling_min_train_months: int = 3

    # Quantile levels
    primary_quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    safety_quantiles: Tuple[float, ...] = (0.025, 0.975)
    target_coverage_80: float = 0.80
    target_coverage_95: float = 0.95

    # Per-lane residual calibration
    min_lane_volume: int = 25

    # Asymmetric business cost: 1 min under-prediction costs 1.5x over-prediction
    cost_under_weight: float = 1.5
    cost_over_weight: float = 1.0
    ltv_dollars_per_min: float = 0.42

    # Monitoring contract thresholds
    max_rolling_mae_increase_pct: float = 0.20
    min_interval_coverage: float = 0.70
    min_shap_rank_corr: float = 0.60

    # Output paths
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.artifacts_dir / "figures"

    @property
    def xai_dir(self) -> Path:
        return self.artifacts_dir / "xai"
