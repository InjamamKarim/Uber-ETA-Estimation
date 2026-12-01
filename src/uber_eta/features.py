"""Leakage-proof spatial (H3) and temporal feature engineering for ETA estimation."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, Iterator, List, Tuple

import h3
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from uber_eta.config import ETAConfig

MODEL_FEATURE_COLUMNS: List[str] = [
    "distance_km",
    "hour_of_week",
    "hour_of_day",
    "day_of_month",
    "is_holiday",
    "is_weekend",
    "is_rush_hour",
    "is_airport_pickup",
    "is_venue_pickup",
    "precipitation_mm",
    "wind_kmh",
    "h3_res9_traffic_index",
    "h3_res7_supply_demand_index",
    "historical_median_eta_28d",
    "facility_hour_dwell_delta",
    "facility_throughput_z",
    "delay_regime_prob",
    "city_code",
]


def _latlng_to_cell(lat: float, lon: float, res: int) -> str:
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, res)
    return h3.geo_to_h3(lat, lon, res)


def _grid_disk(cell: str, k: int = 1) -> List[str]:
    if hasattr(h3, "grid_disk"):
        return list(h3.grid_disk(cell, k))
    return list(h3.k_ring(cell, k))


def add_h3_indices(df: pd.DataFrame, config: ETAConfig | None = None) -> pd.DataFrame:
    """Assign H3 resolution 9 (local road) and resolution 7 (macro supply-demand) cells."""
    cfg = config or ETAConfig()
    out = df.copy()
    res9 = cfg.h3_res_local
    res7 = cfg.h3_res_macro

    out["pickup_h3_res9"] = [
        _latlng_to_cell(lat, lon, res9)
        for lat, lon in zip(out["pickup_lat"], out["pickup_lon"])
    ]
    out["dropoff_h3_res9"] = [
        _latlng_to_cell(lat, lon, res9)
        for lat, lon in zip(out["dropoff_lat"], out["dropoff_lon"])
    ]
    out["pickup_h3_res7"] = [
        _latlng_to_cell(lat, lon, res7)
        for lat, lon in zip(out["pickup_lat"], out["pickup_lon"])
    ]
    out["dropoff_h3_res7"] = [
        _latlng_to_cell(lat, lon, res7)
        for lat, lon in zip(out["dropoff_lat"], out["dropoff_lon"])
    ]
    out["od_lane_id"] = out["pickup_h3_res7"] + "->" + out["dropoff_h3_res7"]
    return out


def compute_causal_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal trailing 28-day OD median ETA, H3 disk aggregates, and dwell deltas.

    Assumes `df` is sorted chronologically by `timestamp` (enforced internally).
    No future trip information is ever used for row `i`.
    """
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    ts_sec = out["timestamp"].astype("int64").to_numpy() // 10**9
    window_28d_sec = 28 * 24 * 3600
    window_1h_sec = 3600

    # Trailing 28-day OD-pair ETA & city fallback
    od_queues: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    city_queues: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    facility_dwell_queues: Dict[Tuple[str, int, int], Deque[Tuple[int, float]]] = defaultdict(deque)

    # Trailing 1-hour H3 grid_disk caches
    res9_traffic_q: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    res7_sd_q: Dict[str, Deque[Tuple[int, float]]] = defaultdict(deque)
    disk9_cache: Dict[str, List[str]] = {}
    disk7_cache: Dict[str, List[str]] = {}

    hist_med_eta = np.zeros(len(out), dtype=np.float64)
    dwell_delta = np.zeros(len(out), dtype=np.float64)
    h3_res9_traffic = np.zeros(len(out), dtype=np.float64)
    h3_res7_sd = np.zeros(len(out), dtype=np.float64)

    od_lanes = out["od_lane_id"].to_numpy()
    cities = out["city"].to_numpy()
    etas = out["actual_eta_min"].to_numpy()
    airports = out["is_airport_pickup"].to_numpy()
    venues = out["is_venue_pickup"].to_numpy()
    dwells = out["facility_dwell_min"].to_numpy()
    p_res9 = out["pickup_h3_res9"].to_numpy()
    p_res7 = out["pickup_h3_res7"].to_numpy()
    raw_traffic = out["local_traffic_index"].to_numpy()
    raw_sd = out["supply_demand_ratio"].to_numpy()

    global_running_etas: Deque[float] = deque(maxlen=500)

    for i in range(len(out)):
        t = int(ts_sec[i])
        cutoff_28d = t - window_28d_sec
        cutoff_1h = t - window_1h_sec
        od = od_lanes[i]
        city = cities[i]

        # 1. Trailing 28-day OD median ETA
        oq = od_queues[od]
        while oq and oq[0][0] < cutoff_28d:
            oq.popleft()
        cq = city_queues[city]
        while cq and cq[0][0] < cutoff_28d:
            cq.popleft()

        if len(oq) >= 3:
            hist_med_eta[i] = float(np.median([v for _, v in oq]))
        elif len(cq) >= 3:
            hist_med_eta[i] = float(np.median([v for _, v in cq]))
        elif len(global_running_etas) > 0:
            hist_med_eta[i] = float(np.median(global_running_etas))
        else:
            hist_med_eta[i] = 15.0

        # 2. Facility-hour dwell delta (actual minus trailing 28-day median for that facility type)
        fkey = (city, int(airports[i]), int(venues[i]))
        fq = facility_dwell_queues[fkey]
        while fq and fq[0][0] < cutoff_28d:
            fq.popleft()
        if len(fq) >= 3:
            med_dwell = float(np.median([v for _, v in fq]))
        else:
            med_dwell = float(dwells[i])
        dwell_delta[i] = float(dwells[i]) - med_dwell

        # 3. H3 res 9 grid_disk(1) trailing 1h traffic index
        c9 = p_res9[i]
        if c9 not in disk9_cache:
            disk9_cache[c9] = _grid_disk(c9, 1)
        t_vals: List[float] = []
        for nbr in disk9_cache[c9]:
            nq = res9_traffic_q[nbr]
            while nq and nq[0][0] < cutoff_1h:
                nq.popleft()
            if nq:
                t_vals.extend(v for _, v in nq)
        h3_res9_traffic[i] = float(np.mean(t_vals)) if t_vals else float(raw_traffic[i])

        # 4. H3 res 7 grid_disk(1) trailing 1h supply-demand index
        c7 = p_res7[i]
        if c7 not in disk7_cache:
            disk7_cache[c7] = _grid_disk(c7, 1)
        sd_vals: List[float] = []
        for nbr in disk7_cache[c7]:
            sq = res7_sd_q[nbr]
            while sq and sq[0][0] < cutoff_1h:
                sq.popleft()
            if sq:
                sd_vals.extend(v for _, v in sq)
        h3_res7_sd[i] = float(np.mean(sd_vals)) if sd_vals else float(raw_sd[i])

        # Push current row AFTER reading historical state (strictly causal)
        oq.append((t, float(etas[i])))
        cq.append((t, float(etas[i])))
        fq.append((t, float(dwells[i])))
        global_running_etas.append(float(etas[i]))
        res9_traffic_q[c9].append((t, float(raw_traffic[i])))
        res7_sd_q[c7].append((t, float(raw_sd[i])))

    out["hour_of_day"] = out["timestamp"].dt.hour.astype(np.int16)
    out["hour_of_week"] = (out["timestamp"].dt.dayofweek * 24 + out["hour_of_day"]).astype(np.int16)
    out["day_of_month"] = out["timestamp"].dt.day.astype(np.int16)
    out["historical_median_eta_28d"] = np.round(hist_med_eta, 3)
    out["facility_hour_dwell_delta"] = np.round(dwell_delta, 3)
    out["h3_res9_traffic_index"] = np.round(h3_res9_traffic, 4)
    out["h3_res7_supply_demand_index"] = np.round(h3_res7_sd, 4)

    city_map = {"San Francisco": 0, "New York": 1, "Chicago": 2}
    out["city_code"] = out["city"].map(city_map).fillna(0).astype(np.int8)
    return out


def fit_delay_regime_indicator(
    train_df: pd.DataFrame,
    other_dfs: List[pd.DataFrame],
) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    """Train a leakage-free delay-regime probability indicator on train_df only."""
    regime_cols = [
        "is_rush_hour",
        "precipitation_mm",
        "wind_kmh",
        "is_venue_pickup",
        "is_airport_pickup",
        "h3_res9_traffic_index",
        "facility_throughput_z",
    ]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[regime_cols])
    y_tr = train_df["delay_regime"].to_numpy()

    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(X_tr, y_tr)

    train_out = train_df.copy()
    train_out["delay_regime_prob"] = np.round(clf.predict_proba(X_tr)[:, 1], 4)

    others_out = []
    for df in other_dfs:
        d_out = df.copy()
        if len(d_out) > 0:
            X_o = scaler.transform(d_out[regime_cols])
            d_out["delay_regime_prob"] = np.round(clf.predict_proba(X_o)[:, 1], 4)
        else:
            d_out["delay_regime_prob"] = np.array([], dtype=np.float64)
        others_out.append(d_out)

    return train_out, others_out


def build_feature_table(raw_df: pd.DataFrame, config: ETAConfig | None = None) -> pd.DataFrame:
    """Run full H3 + causal temporal feature engineering."""
    df_h3 = add_h3_indices(raw_df, config=config)
    return compute_causal_historical_features(df_h3)


def make_temporal_split(
    df: pd.DataFrame,
    config: ETAConfig | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict temporal split: months 1-9 train, 10-11 val, 12 test (never random)."""
    cfg = config or ETAConfig()
    train_df = df[df["month"].isin(cfg.train_months)].copy()
    val_df = df[df["month"].isin(cfg.val_months)].copy()
    test_df = df[df["month"].isin(cfg.test_months)].copy()

    train_df, [val_df, test_df] = fit_delay_regime_indicator(train_df, [val_df, test_df])
    return train_df, val_df, test_df


def make_rolling_origin_splits(
    df: pd.DataFrame,
    min_train_months: int = 3,
    max_month: int = 12,
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame, int, int]]:
    """Yield expanding rolling-origin splits: train 1..k, test k+1."""
    for test_month in range(min_train_months + 1, max_month + 1):
        train_df = df[df["month"] < test_month].copy()
        test_df = df[df["month"] == test_month].copy()
        train_df, [test_df] = fit_delay_regime_indicator(train_df, [test_df])
        yield train_df, test_df, test_month - 1, test_month
