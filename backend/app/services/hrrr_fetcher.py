"""HRRR GRIB2 data fetcher using Herbie.

Downloads soaring-relevant fields from the NOAA HRRR model via the AWS Open
Data bucket (s3://noaa-hrrr-bdp-pds). Herbie reads the .grib2.idx sidecar
files and issues byte-range HTTP requests for only the needed GRIB messages,
reducing download from ~380 MB to ~15 MB per forecast hour.

Performance optimizations:
- Combined regex downloads all surface fields in a single HTTP request
- FastHerbie parallelizes downloads across forecast hours
- Filesystem cache avoids redundant fetches

HRRR run schedule:
- Every hour: 18-hour forecasts
- 00z, 06z, 12z, 18z: extended 48-hour forecasts
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from herbie import Herbie

logger = logging.getLogger(__name__)

# New England bounding box for spatial subsetting
NE_BOUNDS = {
    "lat_min": 41.0,
    "lat_max": 45.0,
    "lon_min": -74.0,  # West (stored as negative in HRRR)
    "lon_max": -69.0,  # East
}

# Cache directory for processed data
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"

# HRRR fields needed for soaring forecast, grouped by product type.
# Each entry: (search_string, short_name)
# The search string is a regex matched against the GRIB2 index.
SURFACE_FIELDS: list[tuple[str, str]] = [
    (":HPBL:surface:", "hpbl"),          # Planetary boundary layer height (m AGL)
    (":CAPE:surface:", "cape"),           # Convective available potential energy (J/kg)
    (":CIN:surface:", "cin"),            # Convective inhibition (J/kg)
    (":SHTFL:surface:", "shtfl"),         # Sensible heat flux (W/m²)
    (":LHTFL:surface:", "lhtfl"),         # Latent heat flux (W/m²)
    (":DSWRF:surface:", "dswrf"),         # Downward shortwave radiation flux (W/m²)
    (":TMP:2 m above ground:", "t2m"),    # 2m temperature (K)
    (":DPT:2 m above ground:", "d2m"),    # 2m dewpoint (K)
    (":UGRD:10 m above ground:", "u10"),  # 10m U-wind (m/s)
    (":VGRD:10 m above ground:", "v10"),  # 10m V-wind (m/s)
    (":HGT:surface:", "orog"),           # Model terrain elevation (m MSL)
]

# Split surface fields by GRIB stepType to avoid cfgrib hypercube conflicts.
# SHTFL/LHTFL/DSWRF are stepType "avg"; the rest are "instant".
_AVG_FIELDS = {"shtfl", "lhtfl", "dswrf"}
SURFACE_SEARCH_INSTANT = "|".join(
    pattern for pattern, name in SURFACE_FIELDS if name not in _AVG_FIELDS
)
SURFACE_SEARCH_AVG = "|".join(
    pattern for pattern, name in SURFACE_FIELDS if name in _AVG_FIELDS
)

# Pressure-level fields — winds, temperature, RH, geopotential height
# at 850, 700, and 500 mb for lapse rate, working-altitude wind, and Cu prediction
PRESSURE_LEVELS = [850, 700, 500]

PRESSURE_FIELDS: list[tuple[str, str]] = [
    (":TMP:{level} mb:", "tmp"),     # Temperature (K)
    (":UGRD:{level} mb:", "ugrd"),   # U-wind component (m/s)
    (":VGRD:{level} mb:", "vgrd"),   # V-wind component (m/s)
    (":RH:{level} mb:", "rh"),       # Relative humidity (%)
    (":HGT:{level} mb:", "hgt"),     # Geopotential height (m)
]

# Max parallel forecast-hour downloads
MAX_WORKERS = 4


def _cache_key(date: datetime, model_run: int, fxx: int, product: str) -> str:
    """Generate a deterministic cache key for a specific HRRR fetch."""
    raw = f"{date:%Y%m%d}_{model_run:02d}z_f{fxx:02d}_{product}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _crop_to_ne(ds: xr.Dataset) -> xr.Dataset:
    """Crop an HRRR dataset to the New England bounding box.

    HRRR uses a Lambert Conformal grid, so lat/lon are 2D fields.
    We create a boolean mask and crop to the bounding box of matching cells.
    """
    if "latitude" in ds.coords and "longitude" in ds.coords:
        lat = ds["latitude"]
        lon = ds["longitude"]
    elif "lat" in ds.coords and "lon" in ds.coords:
        lat = ds["lat"]
        lon = ds["lon"]
    else:
        logger.warning("No lat/lon coords found, returning uncropped dataset")
        return ds

    # HRRR longitude may be 0-360 or -180 to 180
    if float(lon.max()) > 180:
        lon = lon - 360

    mask = (
        (lat >= NE_BOUNDS["lat_min"])
        & (lat <= NE_BOUNDS["lat_max"])
        & (lon >= NE_BOUNDS["lon_min"])
        & (lon <= NE_BOUNDS["lon_max"])
    )

    # Find the bounding indices of the mask
    y_indices, x_indices = np.where(mask.values)
    if len(y_indices) == 0:
        logger.warning("No grid points found in NE bounding box")
        return ds

    y_slice = slice(y_indices.min(), y_indices.max() + 1)
    x_slice = slice(x_indices.min(), x_indices.max() + 1)

    # Determine the grid dimension names
    dims = list(ds.dims)
    y_dim = [d for d in dims if d.startswith("y") or d == "y"][0] if any(
        d.startswith("y") or d == "y" for d in dims
    ) else dims[-2]
    x_dim = [d for d in dims if d.startswith("x") or d == "x"][0] if any(
        d.startswith("x") or d == "x" for d in dims
    ) else dims[-1]

    return ds.isel({y_dim: y_slice, x_dim: x_slice})


def fetch_surface_fields(
    date: datetime,
    model_run: int,
    fxx: int,
    cache_dir: Path | None = None,
) -> xr.Dataset:
    """Fetch surface-level HRRR fields for a single forecast hour.

    Uses a combined regex to download all surface fields in a single
    HTTP byte-range request instead of 8 separate requests.

    Args:
        date: Model run date.
        model_run: Model run hour (0, 6, 12, 18 for extended; any hour for standard).
        fxx: Forecast hour (0-18 for standard runs, 0-48 for extended).
        cache_dir: Optional cache directory. Defaults to CACHE_DIR.

    Returns:
        xarray Dataset cropped to New England with all surface fields.
    """
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"sfc_{_cache_key(date, model_run, fxx, 'sfc')}.nc"

    if cache_file.exists():
        logger.info(f"Loading cached surface data: {cache_file}")
        return xr.open_dataset(cache_file)

    logger.info(f"Fetching HRRR surface fields: {date:%Y-%m-%d} {model_run:02d}z f{fxx:02d}")

    h = Herbie(
        date.strftime("%Y-%m-%d"),
        model="hrrr",
        product="sfc",
        fxx=fxx,
        run=f"{model_run:02d}",
        priority=["aws"],
    )

    # Two requests: instant fields + averaged DSWRF (different GRIB stepType)
    datasets = []

    try:
        ds_instant = h.xarray(SURFACE_SEARCH_INSTANT)
        # h.xarray may return a list if cfgrib finds multiple groups
        if isinstance(ds_instant, list):
            ds_instant = xr.merge(ds_instant, compat="override")
        datasets.append(ds_instant)
    except Exception as e:
        logger.error(f"Instant surface fetch failed: {e}")

    try:
        ds_avg = h.xarray(SURFACE_SEARCH_AVG)
        if isinstance(ds_avg, list):
            ds_avg = xr.merge(ds_avg, compat="override")
        datasets.append(ds_avg)
    except Exception as e:
        logger.warning(f"DSWRF fetch failed (will use fallback): {e}")

    if not datasets:
        raise RuntimeError(f"No surface fields for {date} {model_run}z f{fxx}")

    merged = xr.merge(datasets, compat="override")

    logger.info(f"Surface variables: {list(merged.data_vars)}")
    cropped = _crop_to_ne(merged)

    cropped.to_netcdf(cache_file)
    logger.info(f"Cached surface data: {cache_file}")
    return cropped


def fetch_pressure_fields(
    date: datetime,
    model_run: int,
    fxx: int,
    levels: list[int] | None = None,
    cache_dir: Path | None = None,
) -> xr.Dataset:
    """Fetch pressure-level HRRR fields for a single forecast hour.

    Uses a combined regex to download all pressure fields across all
    levels in a single HTTP request.

    Args:
        date: Model run date.
        model_run: Model run hour.
        fxx: Forecast hour.
        levels: Pressure levels in mb. Defaults to [850, 700, 500].
        cache_dir: Optional cache directory.

    Returns:
        xarray Dataset cropped to New England with pressure-level fields.
    """
    levels = levels or PRESSURE_LEVELS
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"prs_{_cache_key(date, model_run, fxx, 'prs')}.nc"

    if cache_file.exists():
        logger.info(f"Loading cached pressure data: {cache_file}")
        return xr.open_dataset(cache_file)

    logger.info(f"Fetching HRRR pressure fields: {date:%Y-%m-%d} {model_run:02d}z f{fxx:02d}")

    h = Herbie(
        date.strftime("%Y-%m-%d"),
        model="hrrr",
        product="prs",
        fxx=fxx,
        run=f"{model_run:02d}",
        priority=["aws"],
    )

    # Fetch each field individually per level to avoid cfgrib hypercube splits.
    # Rename variables to include level suffix (e.g., t → t_850).
    datasets = []
    for level in levels:
        for search_template, name in PRESSURE_FIELDS:
            search_str = search_template.format(level=level)
            try:
                ds = h.xarray(search_str)
                if isinstance(ds, list):
                    ds = xr.merge(ds, compat="override")
                for var in list(ds.data_vars):
                    ds = ds.rename({var: f"{var}_{level}"})
                datasets.append(ds)
            except Exception as e:
                logger.warning(f"Failed to fetch {name} at {level}mb: {e}")

    if not datasets:
        raise RuntimeError(f"No pressure fields for {date} {model_run}z f{fxx}")

    merged = xr.merge(datasets, compat="override")
    cropped = _crop_to_ne(merged)

    cropped.to_netcdf(cache_file)
    logger.info(f"Cached pressure data: {cache_file}")
    return cropped


def _fetch_hour(
    date: datetime,
    model_run: int,
    fxx: int,
    cache_dir: Path | None,
) -> tuple[int, dict[str, xr.Dataset]]:
    """Fetch surface + pressure data for a single forecast hour. Thread target."""
    sfc = fetch_surface_fields(date, model_run, fxx, cache_dir)
    prs = fetch_pressure_fields(date, model_run, fxx, cache_dir=cache_dir)
    return fxx, {"sfc": sfc, "prs": prs}


def fetch_soaring_data(
    date: datetime,
    model_run: int = 12,
    forecast_hours: list[int] | None = None,
    cache_dir: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[int, dict[str, xr.Dataset]]:
    """Fetch all soaring-relevant HRRR data for multiple forecast hours.

    Downloads forecast hours in parallel using a thread pool.

    Args:
        date: Model run date.
        model_run: Model run hour (default 12z — morning forecast for the day).
        forecast_hours: List of forecast hours. Defaults to 3-18 (covering
            ~15z-06z next day from 12z run, i.e., the full soaring window).
        cache_dir: Optional cache directory.
        on_progress: Called with (completed_count, total_count) after each hour.

    Returns:
        Dict mapping forecast hour → {"sfc": Dataset, "prs": Dataset}.
    """
    if forecast_hours is None:
        # Compute fxx range to cover the NE soaring window (13z–23z / 9am–7pm EDT).
        # For evening/night runs (18z+), target the next day's window.
        target_start_utc = 13  # 9am EDT
        target_end_utc = 23    # 7pm EDT

        if model_run >= 18:
            # Evening run → next day's soaring window
            fxx_start = target_start_utc + 24 - model_run
            fxx_end = target_end_utc + 24 - model_run
        else:
            fxx_start = max(1, target_start_utc - model_run)
            fxx_end = target_end_utc - model_run

        # Clamp to max 48h for extended runs
        fxx_end = min(fxx_end, 48)
        forecast_hours = list(range(fxx_start, fxx_end + 1))

    result: dict[int, dict[str, xr.Dataset]] = {}

    # Parallel download across forecast hours
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(_fetch_hour, date, model_run, fxx, cache_dir): fxx
            for fxx in forecast_hours
        }

        completed = 0
        total = len(forecast_hours)
        for future in as_completed(futures):
            fxx = futures[future]
            try:
                hour, data = future.result()
                result[hour] = data
                completed += 1
                logger.info(f"Completed f{hour:02d} ({completed}/{total})")
                if on_progress:
                    on_progress(completed, total)
            except Exception as e:
                completed += 1
                logger.error(f"Failed to fetch f{fxx:02d}: {e}")
                if on_progress:
                    on_progress(completed, total)

    if not result:
        raise RuntimeError(
            f"No forecast hours successfully fetched for {date} {model_run}z"
        )

    return result


def latest_available_run(date: datetime | None = None) -> tuple[datetime, int]:
    """Determine the latest HRRR extended run likely to be fully available.

    Only extended runs (00z, 06z, 12z, 18z) produce 48-hour forecasts,
    which are needed to reliably cover the full soaring window.
    Standard hourly runs only go to 18 hours and may not reach the
    next afternoon.

    HRRR data typically appears on AWS ~2 hours after the model run time.

    Returns:
        Tuple of (date, run_hour) for the latest available extended run.
    """
    now = datetime.utcnow() if date is None else date
    # Assume data available ~2 hours after run time to be safe
    available_time = now - timedelta(hours=2)
    # Round down to nearest extended run cycle (00z, 06z, 12z, 18z)
    run_hour = (available_time.hour // 6) * 6
    run_date = available_time.replace(hour=0, minute=0, second=0, microsecond=0)
    return run_date, run_hour
