"""Synthetic 12-month multi-city ride-hailing dataset generator for ETA estimation.

Generates realistic trip records with spatial clustering around CBDs, airports,
and event venues, regime-dependent interactions (rain x rush hour, airport x dwell),
heavy right-tail delay regimes, and mild non-stationary operational drift in Q4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from uber_eta.config import CITIES, ETAConfig

# Major US holidays in 2025 (month, day)
US_HOLIDAYS = {
    (1, 1), (1, 20), (2, 17), (5, 26), (6, 19),
    (7, 4), (9, 1), (10, 13), (11, 11), (11, 27), (12, 25),
}


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_eta_dataset(config: ETAConfig | None = None) -> pd.DataFrame:
    """Generate a chronologically ordered 12-month multi-city trip dataset."""
    cfg = config or ETAConfig()
    rng = np.random.default_rng(cfg.random_seed)
    n = cfg.n_trips

    # Chronological timestamps across 365 days of 2025
    start_ts = pd.Timestamp(cfg.start_date)
    seconds_in_year = 365 * 24 * 3600
    raw_seconds = np.sort(rng.uniform(0, seconds_in_year, size=n))
    timestamps = start_ts + pd.to_timedelta(raw_seconds, unit="s")

    hours = timestamps.hour.to_numpy()
    dows = timestamps.dayofweek.to_numpy()
    months = timestamps.month.to_numpy()
    days = timestamps.day.to_numpy()

    is_holiday = np.array(
        [1 if (m, d) in US_HOLIDAYS else 0 for m, d in zip(months, days)],
        dtype=np.int8,
    )
    is_weekend = (dows >= 5).astype(np.int8)
    is_rush_hour = (
        ((hours >= 7) & (hours <= 9) | (hours >= 16) & (hours <= 19)) & (is_weekend == 0)
    ).astype(np.int8)

    # City assignment
    city_names = list(CITIES.keys())
    city_probs = [0.35, 0.40, 0.25]
    city_choices = rng.choice(city_names, size=n, p=city_probs)

    # Trip archetype: 0=urban, 1=airport_pickup, 2=venue_pickup
    archetype = rng.choice([0, 1, 2], size=n, p=[0.74, 0.16, 0.10])
    is_airport_pickup = (archetype == 1).astype(np.int8)
    is_venue_pickup = (archetype == 2).astype(np.int8)

    pickup_lat = np.zeros(n)
    pickup_lon = np.zeros(n)
    dropoff_lat = np.zeros(n)
    dropoff_lon = np.zeros(n)
    base_speeds = np.zeros(n)
    city_congestion = np.zeros(n)

    for city_name, spec in CITIES.items():
        mask = city_choices == city_name
        k = mask.sum()
        if k == 0:
            continue
        base_speeds[mask] = spec.base_speed_kmh
        city_congestion[mask] = spec.congestion_factor

        # Cluster urban pickups/dropoffs around discrete neighborhood hubs so OD lanes repeat
        n_hubs = 8
        hub_lats = spec.center_lat + rng.normal(0, 0.03, size=n_hubs)
        hub_lons = spec.center_lon + rng.normal(0, 0.03, size=n_hubs)

        p_hub = rng.integers(0, n_hubs, size=k)
        d_hub = rng.integers(0, n_hubs, size=k)

        p_lat = hub_lats[p_hub] + rng.normal(0, 0.004, size=k)
        p_lon = hub_lons[p_hub] + rng.normal(0, 0.004, size=k)
        d_lat = hub_lats[d_hub] + rng.normal(0, 0.004, size=k)
        d_lon = hub_lons[d_hub] + rng.normal(0, 0.004, size=k)

        # Override airport pickups
        air_m = is_airport_pickup[mask] == 1
        p_lat[air_m] = spec.airport_lat + rng.normal(0, 0.0015, size=air_m.sum())
        p_lon[air_m] = spec.airport_lon + rng.normal(0, 0.0015, size=air_m.sum())

        # Override venue pickups
        ven_m = is_venue_pickup[mask] == 1
        p_lat[ven_m] = spec.venue_lat + rng.normal(0, 0.0015, size=ven_m.sum())
        p_lon[ven_m] = spec.venue_lon + rng.normal(0, 0.0015, size=ven_m.sum())

        pickup_lat[mask] = p_lat
        pickup_lon[mask] = p_lon
        dropoff_lat[mask] = d_lat
        dropoff_lon[mask] = d_lon

    straight_km = haversine_km(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    # Enforce realistic minimum trip length and urban road detour factor
    detour_factor = rng.uniform(1.22, 1.42, size=n)
    distance_km = np.clip(straight_km * detour_factor, 0.8, 45.0)

    # Weather signals (seasonal rain + wind)
    winter_factor = np.where(np.isin(months, [1, 2, 11, 12]), 1.5, 1.0)
    is_raining = rng.random(n) < (0.18 * winter_factor)
    precipitation_mm = np.where(
        is_raining, rng.exponential(scale=4.5, size=n), 0.0
    )
    precipitation_mm = np.clip(precipitation_mm, 0.0, 30.0)
    wind_kmh = np.clip(rng.gamma(shape=3.0, scale=4.5, size=n) * winter_factor, 2.0, 65.0)

    # Local traffic & supply-demand signals
    diurnal = 0.5 + 0.5 * np.sin((hours - 7) * np.pi / 12.0)
    # Mild covariate shift in months 10-12 (Q4 congestion increase)
    q4_drift = np.where(months >= 10, 0.14, 0.0)
    local_traffic_index = np.clip(
        0.35 + 0.35 * is_rush_hour + 0.15 * diurnal + 0.02 * precipitation_mm
        + q4_drift + rng.normal(0, 0.08, size=n),
        0.1,
        1.5,
    )
    supply_demand_ratio = np.clip(
        1.15 - 0.35 * is_rush_hour - 0.015 * precipitation_mm
        - 0.15 * is_venue_pickup + rng.normal(0, 0.12, size=n),
        0.3,
        2.0,
    )

    # Facility throughput z-score and dwell time (relevant for airport & venue)
    facility_throughput_z = rng.normal(0.0, 1.0, size=n) + 0.5 * is_rush_hour + 0.4 * (months >= 11)
    base_dwell = np.where(
        is_airport_pickup == 1, 5.5, np.where(is_venue_pickup == 1, 4.0, 0.8)
    )
    facility_dwell_min = np.clip(
        base_dwell + np.where(
            (is_airport_pickup == 1) | (is_venue_pickup == 1),
            1.6 * np.maximum(facility_throughput_z, -1.5) + rng.normal(0, 1.0, size=n),
            rng.normal(0, 0.25, size=n),
        ),
        0.2,
        22.0,
    )

    # Heavy right-tail delay regime (accidents, severe weather, stadium egress)
    delay_prob = np.clip(
        0.03 + 0.03 * is_rush_hour + 0.008 * precipitation_mm + 0.04 * is_venue_pickup,
        0.01,
        0.35,
    )
    delay_regime = (rng.random(n) < delay_prob).astype(np.int8)
    delay_spike_min = np.where(
        delay_regime == 1,
        rng.lognormal(mean=1.6, sigma=0.55, size=n),
        0.0,
    )

    # Ground-truth ETA generation (in minutes)
    effective_speed = base_speeds / (city_congestion * (0.75 + 0.65 * local_traffic_index))
    effective_speed = np.clip(effective_speed, 8.0, 65.0)
    drive_min = (distance_km / effective_speed) * 60.0

    # Interaction: rain matters strongly at rush hour, weakly at 3 AM
    rain_effect_min = precipitation_mm * np.where(is_rush_hour == 1, 0.48, 0.09)
    # Surge/dispatch friction when supply-demand ratio is low
    dispatch_friction_min = np.maximum(0.0, 1.2 - supply_demand_ratio) * 3.5
    # Terminal/venue pickup dwell only matters for terminal/venue pickups
    pickup_dwell_min = np.where(
        (is_airport_pickup == 1) | (is_venue_pickup == 1),
        facility_dwell_min,
        0.5,
    )

    noise = rng.normal(0.0, 1.1 + 0.05 * drive_min, size=n)
    actual_eta_min = np.clip(
        drive_min
        + rain_effect_min
        + dispatch_friction_min
        + pickup_dwell_min
        + 0.03 * wind_kmh
        + delay_spike_min
        + noise,
        2.0,
        120.0,
    )

    df = pd.DataFrame(
        {
            "trip_id": [f"trip_{i:06d}" for i in range(n)],
            "timestamp": timestamps,
            "month": months,
            "city": city_choices,
            "pickup_lat": np.round(pickup_lat, 6),
            "pickup_lon": np.round(pickup_lon, 6),
            "dropoff_lat": np.round(dropoff_lat, 6),
            "dropoff_lon": np.round(dropoff_lon, 6),
            "distance_km": np.round(distance_km, 3),
            "is_holiday": is_holiday,
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "is_airport_pickup": is_airport_pickup,
            "is_venue_pickup": is_venue_pickup,
            "precipitation_mm": np.round(precipitation_mm, 2),
            "wind_kmh": np.round(wind_kmh, 2),
            "local_traffic_index": np.round(local_traffic_index, 3),
            "supply_demand_ratio": np.round(supply_demand_ratio, 3),
            "facility_throughput_z": np.round(facility_throughput_z, 3),
            "facility_dwell_min": np.round(facility_dwell_min, 2),
            "delay_regime": delay_regime,
            "actual_eta_min": np.round(actual_eta_min, 2),
        }
    )
    return df
