"""Soaring forecast engine — converts HRRR fields to thermal predictions.

Uses the Deardorff convective velocity scale (W*) to estimate thermal
strength, following the same approach as DrJack's RASP/BLIPMAP system.

Key physics:
- W* = (g/T₀ · Q_h · z_i)^(1/3)  — convective velocity scale
- Q_h derived from DSWRF via energy balance with Bowen ratio partitioning
- Thermal quality scored from BL height, lapse rate, CAPE, cloud cover
- Cu prediction from RH at BL top

References:
- Deardorff, J.W. (1970) "Convective Velocity and Temperature Scales..."
- DrJack RASP parameters: http://www.drjack.info/rasp/info/parameters.html
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

# Physical constants
G = 9.81          # gravitational acceleration (m/s²)
RHO = 1.225       # air density at sea level (kg/m³)
CP = 1005.0       # specific heat of air at constant pressure (J/(kg·K))

# Thermal quality thresholds
MIN_WSTAR_USABLE = 1.5     # m/s — minimum W* for ASG-29 to make progress
RH_CU_THRESHOLD = 70.0     # % — RH at BL top above this → Cu likely
CAPE_OD_THRESHOLD = 1500.0  # J/kg — CAPE above this with low CIN → OD risk
CIN_LOW_THRESHOLD = 25.0    # J/kg — CIN below this considered "low"

# Thermal climb rate conversion from W*
WSTAR_TO_CLIMB_FACTOR = 1.0   # W* is already well-calibrated per RASP/DrJack
                                # methodology — no additional scaling needed

# Unit conversions
MS_TO_KT = 1.94384
M_TO_FT = 3.28084


@dataclass
class ForecastCell:
    """Soaring forecast for a single grid point at a single hour."""
    lat: float
    lon: float
    wstar: float               # W* in m/s
    climb_rate: float          # usable climb rate in m/s
    bl_top_m: float            # BL top in meters MSL
    wind_speed: float          # working-altitude wind speed in m/s
    wind_dir: float            # working-altitude wind direction in degrees
    cu_flag: bool              # cumulus likely
    od_risk: bool              # overdevelopment risk
    quality_score: float       # composite 0–10 score
    terrain_m: float = 0.0    # model terrain elevation in meters MSL
    cape: float = 0.0         # raw CAPE for reference
    cin: float = 0.0          # raw CIN for reference
    shtfl: float = 0.0        # sensible heat flux W/m²
    t2m: float = 0.0          # 2m temperature K


@dataclass
class SoaringForecast:
    """Complete soaring forecast for a model run and forecast hour."""
    date: str
    model_run: int
    valid_hour_utc: int
    cells: list[ForecastCell] = field(default_factory=list)
    soaring_window_start: int | None = None
    soaring_window_end: int | None = None


def compute_wstar(
    shtfl: np.ndarray,
    zi: np.ndarray,
    t_surface: np.ndarray,
) -> np.ndarray:
    """Compute Deardorff convective velocity scale W*.

    W* = (g/T₀ · (Q_h/(ρ·cp)) · z_i)^(1/3)

    Uses SHTFL (sensible heat flux) directly from HRRR rather than
    deriving it from DSWRF, since DSWRF has GRIB accumulation issues
    that cause it to be zero in early forecast hours.

    HRRR SHTFL sign convention: positive = upward (surface heating air).

    Args:
        shtfl: Surface sensible heat flux in W/m² (positive = upward).
        zi: Boundary layer height in meters.
        t_surface: Surface temperature in Kelvin.

    Returns:
        W* in m/s. Zero where BL height or heat flux is non-positive.
    """
    # Only use positive (upward) heat flux — negative means surface cooling
    q_h = np.maximum(shtfl, 0.0)

    # Convert Q_h to kinematic form (K·m/s)
    q_kinematic = q_h / (RHO * CP)

    # Avoid division by zero
    t_safe = np.maximum(t_surface, 200.0)
    zi_safe = np.maximum(zi, 0.0)

    product = (G / t_safe) * q_kinematic * zi_safe
    # Only compute cube root where product is positive
    wstar = np.where(product > 0, np.cbrt(product), 0.0)
    return wstar


def _find_field_name(ds: xr.Dataset, names: list[str]) -> str | None:
    """Find which variable name exists in the dataset."""
    for name in names:
        if name in ds:
            return name
    return None


SHTFL_NAMES = ["ishf", "shtfl", "SHTFL"]
LHTFL_NAMES = ["ie", "lhtfl", "LHTFL"]
DSWRF_NAMES = ["ssrd", "dswrf", "DSWRF"]

# All period-averaged surface fields that need de-accumulation
_AVG_FIELD_GROUPS: list[tuple[str, list[str]]] = [
    ("SHTFL", SHTFL_NAMES),
    ("LHTFL", LHTFL_NAMES),
    ("DSWRF", DSWRF_NAMES),
]


def _deaccumulate_field(
    raw_data: dict[int, dict[str, xr.Dataset]],
    field_label: str,
    var_names: list[str],
) -> None:
    """De-accumulate a single period-averaged field from HRRR, in-place.

    HRRR encodes certain surface fields (SHTFL, LHTFL, DSWRF) as period-averages
    from model init to forecast hour. This recovers hourly rates:
        hourly[fxx] = avg[fxx] * fxx - avg[fxx-1] * (fxx-1)

    Uses a monotonicity heuristic to detect period-averaged data, since cfgrib
    sometimes misreports stepType as "instant".
    """
    sorted_fxx = sorted(raw_data.keys())
    if len(sorted_fxx) < 2:
        return

    first_sfc = raw_data[sorted_fxx[0]]["sfc"]
    var_name = _find_field_name(first_sfc, var_names)
    if var_name is None:
        return  # Field not present in this dataset — skip silently

    # Detect period-average by checking if grid-wide max increases monotonically
    if len(sorted_fxx) >= 4:
        maxes = []
        for fxx in sorted_fxx:
            sfc = raw_data[fxx]["sfc"]
            name = _find_field_name(sfc, var_names)
            if name is not None:
                maxes.append(float(np.max(sfc[name].values)))
        is_monotonic = len(maxes) >= 4 and all(
            maxes[i] <= maxes[i + 1] + 5.0 for i in range(len(maxes) - 1)
        )
        if not is_monotonic:
            logger.info(f"{field_label} already instantaneous — skipping de-accumulation")
            return
        logger.info(f"{field_label} detected as period-average — de-accumulating")
    else:
        step_type = (
            first_sfc[var_name].attrs.get("GRIB_stepType", "")
            or first_sfc[var_name].attrs.get("stepType", "")
        )
        if step_type not in ("avg", "accum", ""):
            return

    # Read all values first, then de-accumulate
    avg_values = {}
    for fxx in sorted_fxx:
        sfc = raw_data[fxx]["sfc"]
        name = _find_field_name(sfc, var_names)
        if name is not None:
            avg_values[fxx] = sfc[name].values.copy()

    for i in range(len(sorted_fxx) - 1, 0, -1):
        fxx = sorted_fxx[i]
        fxx_prev = sorted_fxx[i - 1]
        if fxx not in avg_values or fxx_prev not in avg_values:
            continue
        hourly = avg_values[fxx] * fxx - avg_values[fxx_prev] * fxx_prev
        hourly = np.maximum(hourly, 0.0)
        sfc = raw_data[fxx]["sfc"]
        name = _find_field_name(sfc, var_names)
        sfc[name].values[:] = hourly


def deaccumulate_shtfl(
    raw_data: dict[int, dict[str, xr.Dataset]],
) -> None:
    """De-accumulate all period-averaged HRRR surface fields in-place.

    Handles SHTFL, LHTFL, and DSWRF — all use the same period-average encoding.
    """
    for label, names in _AVG_FIELD_GROUPS:
        _deaccumulate_field(raw_data, label, names)


def compute_lapse_rate(
    t_850: np.ndarray,
    t_700: np.ndarray,
    hgt_850: np.ndarray,
    hgt_700: np.ndarray,
) -> np.ndarray:
    """Compute environmental lapse rate between 850 and 700 mb.

    Returns lapse rate in °C/km (positive = temperature decreasing with height).
    Dry adiabatic lapse rate is ~9.8 °C/km; steeper = more unstable.
    """
    dz = hgt_700 - hgt_850  # meters
    dt = t_850 - t_700      # Kelvin (positive if T decreases with height)
    dz_safe = np.maximum(dz, 100.0)  # avoid division by zero
    return (dt / dz_safe) * 1000.0   # °C/km


def compute_wind_at_working_altitude(
    u_850: np.ndarray,
    v_850: np.ndarray,
    u_700: np.ndarray,
    v_700: np.ndarray,
    hgt_850: np.ndarray,
    hgt_700: np.ndarray,
    bl_top: np.ndarray,
    surface_elevation: float = 200.0,  # rough NE average
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate wind to the middle third of the boundary layer.

    The "working altitude" is where pilots cruise between thermals, roughly
    the middle third of the BL height (between 1/3 and 2/3 of BL top).

    We interpolate between 850 mb and 700 mb winds based on altitude.

    Returns:
        Tuple of (wind_speed_ms, wind_direction_deg).
    """
    # Target altitude: middle of the BL
    target_alt = surface_elevation + bl_top * 0.5

    # Linear interpolation weight between 850 mb and 700 mb
    hgt_range = hgt_700 - hgt_850
    hgt_range_safe = np.maximum(hgt_range, 100.0)
    weight = np.clip((target_alt - hgt_850) / hgt_range_safe, 0.0, 1.0)

    u = u_850 * (1.0 - weight) + u_700 * weight
    v = v_850 * (1.0 - weight) + v_700 * weight

    speed = np.sqrt(u**2 + v**2)
    direction = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0

    return speed, direction


def compute_quality_score(
    wstar: np.ndarray,
    bl_top: np.ndarray,
    lapse_rate: np.ndarray,
    cape: np.ndarray,
    rh_bl_top: np.ndarray,
) -> np.ndarray:
    """Compute composite thermal quality score (0–10 scale).

    Factors:
    - W* magnitude (primary driver, 0–4 points)
    - BL height (0–2 points, higher = better)
    - Lapse rate steepness (0–2 points)
    - Cu probability bonus (0–1 point)
    - CAPE bonus (0–1 point, moderate CAPE helps)
    """
    score = np.zeros_like(wstar)

    # W* contribution (0–4 points): linear from 0 at W*=0 to 4 at W*=4 m/s
    score += np.clip(wstar, 0.0, 4.0)

    # BL height contribution (0–2 points): linear from 0 at 500m to 2 at 2500m
    score += np.clip((bl_top - 500.0) / 1000.0, 0.0, 2.0)

    # Lapse rate contribution (0–2 points): 0 at 6°C/km, 2 at 9.8°C/km
    score += np.clip((lapse_rate - 6.0) / 1.9, 0.0, 2.0)

    # Cu bonus (0–1 point): if RH at BL top > threshold, Cu likely
    score += np.where(rh_bl_top > RH_CU_THRESHOLD, 1.0, 0.0)

    # CAPE bonus (0–1 point): moderate CAPE helps, excessive hurts (handled by OD flag)
    score += np.clip(cape / 1500.0, 0.0, 1.0)

    return np.clip(score, 0.0, 10.0)


def process_forecast_hour(
    sfc: xr.Dataset,
    prs: xr.Dataset,
    date_str: str,
    model_run: int,
    valid_hour: int,
) -> SoaringForecast:
    """Process HRRR data for a single forecast hour into soaring predictions.

    Args:
        sfc: Surface-level xarray Dataset from HRRR.
        prs: Pressure-level xarray Dataset from HRRR.
        date_str: Date string for metadata.
        model_run: Model run hour for metadata.
        valid_hour: Valid UTC hour for this forecast.

    Returns:
        SoaringForecast with predictions at each grid cell.
    """
    # Extract fields — variable names depend on cfgrib decoding
    # Surface fields
    hpbl = _extract_field(sfc, ["hpbl", "HPBL", "blh"])
    cape = _extract_field(sfc, ["cape", "CAPE"])
    cin = _extract_field(sfc, ["cin", "CIN"])
    shtfl = _extract_field(sfc, ["ishf", "shtfl", "SHTFL"])
    t2m = _extract_field(sfc, ["t2m", "TMP", "t"])
    d2m = _extract_field(sfc, ["d2m", "DPT", "d2m"])

    # Model terrain elevation — convert HPBL from AGL to MSL for pilot display
    try:
        orog = _extract_field(sfc, ["orog", "h", "HGT", "gph"])
    except KeyError:
        orog = np.zeros_like(hpbl)
        logger.debug("No terrain elevation in surface data — BL top will be AGL")

    # Pressure-level fields
    t_850 = _extract_field(prs, ["t_850", "TMP_850", "tmp_850"])
    t_700 = _extract_field(prs, ["t_700", "TMP_700", "tmp_700"])
    u_850 = _extract_field(prs, ["u_850", "UGRD_850", "ugrd_850"])
    v_850 = _extract_field(prs, ["v_850", "VGRD_850", "vgrd_850"])
    u_700 = _extract_field(prs, ["u_700", "UGRD_700", "ugrd_700"])
    v_700 = _extract_field(prs, ["v_700", "VGRD_700", "vgrd_700"])
    hgt_850 = _extract_field(prs, ["gh_850", "HGT_850", "hgt_850"])
    hgt_700 = _extract_field(prs, ["gh_700", "HGT_700", "hgt_700"])
    rh_700 = _extract_field(prs, ["r_700", "RH_700", "rh_700"])

    # Compute derived fields — use SHTFL directly from HRRR
    wstar = compute_wstar(shtfl, hpbl, t2m)
    climb_rate = wstar * WSTAR_TO_CLIMB_FACTOR
    lapse_rate = compute_lapse_rate(t_850, t_700, hgt_850, hgt_700)

    # Use RH at 700 mb as proxy for RH at BL top (rough but reasonable for NE)
    cu_flag = rh_700 > RH_CU_THRESHOLD
    od_risk = (cape > CAPE_OD_THRESHOLD) & (np.abs(cin) < CIN_LOW_THRESHOLD)

    wind_speed, wind_dir = compute_wind_at_working_altitude(
        u_850, v_850, u_700, v_700, hgt_850, hgt_700, hpbl
    )

    quality = compute_quality_score(wstar, hpbl, lapse_rate, cape, rh_700)

    # Extract lat/lon arrays
    lat, lon = _get_latlon(sfc)

    # Convert BL height from AGL to MSL by adding terrain elevation
    bl_top_msl = hpbl + orog

    # Build cell list
    cells = []
    ny, nx = wstar.shape
    for j in range(ny):
        for i in range(nx):
            cells.append(ForecastCell(
                lat=float(lat[j, i]),
                lon=float(lon[j, i]),
                wstar=float(wstar[j, i]),
                climb_rate=float(climb_rate[j, i]),
                bl_top_m=float(bl_top_msl[j, i]),
                terrain_m=float(orog[j, i]),
                wind_speed=float(wind_speed[j, i]),
                wind_dir=float(wind_dir[j, i]),
                cu_flag=bool(cu_flag[j, i]),
                od_risk=bool(od_risk[j, i]),
                quality_score=float(quality[j, i]),
                cape=float(cape[j, i]),
                cin=float(cin[j, i]),
                shtfl=float(shtfl[j, i]),
                t2m=float(t2m[j, i]),
            ))

    return SoaringForecast(
        date=date_str,
        model_run=model_run,
        valid_hour_utc=valid_hour,
        cells=cells,
    )


def estimate_soaring_window(
    forecasts: dict[int, SoaringForecast],
) -> tuple[int | None, int | None]:
    """Estimate the soaring window from a series of hourly forecasts.

    The soaring window is the range of UTC hours where the 75th-percentile
    W* among convective cells exceeds the minimum usable threshold,
    constrained to daylight hours. Uses percentile of positive-W* cells
    only (excluding ocean/non-convective areas which have W*=0).

    Returns:
        Tuple of (start_hour_utc, end_hour_utc) or (None, None) if no
        usable thermals.
    """
    # Daylight convective window for New England (UTC hours)
    DAYLIGHT_START_UTC = 13  # 9am EDT
    DAYLIGHT_END_UTC = 23    # 7pm EDT

    start = None
    end = None

    for hour in sorted(forecasts.keys()):
        if hour < DAYLIGHT_START_UTC or hour > DAYLIGHT_END_UTC:
            continue
        fc = forecasts[hour]
        if not fc.cells:
            continue
        # Only consider cells with positive W* (land areas with convection)
        positive_wstar = [c.wstar for c in fc.cells if c.wstar > 0]
        if not positive_wstar:
            continue
        # Use 75th percentile — soarable if a good fraction of land has thermals
        p75 = float(np.percentile(positive_wstar, 75))
        if p75 >= MIN_WSTAR_USABLE:
            if start is None:
                start = fc.valid_hour_utc
            end = fc.valid_hour_utc

    # Add 1-hour buffer to the end — thermals weaken gradually and
    # tasks can complete via final glide after peak convection fades
    if end is not None:
        end = min(end + 1, DAYLIGHT_END_UTC)

    return start, end


def _extract_field(ds: xr.Dataset, names: list[str]) -> np.ndarray:
    """Extract a field from a dataset, trying multiple possible variable names."""
    for name in names:
        if name in ds:
            return ds[name].values
    available = list(ds.data_vars)
    raise KeyError(f"None of {names} found in dataset. Available: {available}")


def _get_latlon(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2D lat/lon arrays from a dataset."""
    for lat_name in ["latitude", "lat"]:
        if lat_name in ds.coords:
            lat = ds[lat_name].values
            break
    else:
        raise KeyError("No latitude coordinate found")

    for lon_name in ["longitude", "lon"]:
        if lon_name in ds.coords:
            lon = ds[lon_name].values
            break
    else:
        raise KeyError("No longitude coordinate found")

    # Ensure lon is in -180 to 180 range
    if lon.max() > 180:
        lon = lon - 360

    return lat, lon
