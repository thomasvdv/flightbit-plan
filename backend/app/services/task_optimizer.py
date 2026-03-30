"""Task optimizer — finds the best cross-country soaring task.

Given a thermal forecast grid and turnpoint database, finds the triangle
task that maximizes expected cross-country speed using MacCready theory.

Algorithm:
1. Pre-filter ~474 turnpoints to ~50-80 viable candidates based on forecast
2. Exhaustive triangle search over C(N,3) combinations
3. For each triangle, simulate the flight leg-by-leg with time-varying thermals
4. Sweep start times in 15-min increments
5. Enforce final glide and airspace constraints
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from app.services.airspace import leg_airspace_check
from app.services.glider_performance import (
    FlapSetting,
    KMH_TO_MS,
    M_TO_FT,
    MS_TO_KMH,
    MS_TO_KT,
    best_ld,
    final_glide_altitude,
    mccready_speed,
    safe_glide_range_m,
)
from app.services.soaring_forecast import ForecastCell, SoaringForecast
from app.services.turnpoints import STERLING_LAT, STERLING_LON, Turnpoint, get_landable_fields

logger = logging.getLogger(__name__)

# Optimizer parameters
# OLC triangle scoring multipliers
OLC_FAI_MULTIPLIER = 1.4    # FAI triangle (each leg >= 28% of total)
OLC_FLAT_MULTIPLIER = 1.2   # Flat (non-FAI) triangle

MIN_THERMAL_STRENGTH = 0.8  # m/s — minimum avg climb rate for a leg to be viable
MIN_CLIMB_FLOOR = 0.3      # m/s — absolute floor at any point (dead air = land out)
MAX_DISTANCE_NM = 200       # nm — max distance from home to consider
MIN_LEG_KM = 20.0           # km — minimum leg length
MIN_HOME_LEG_KM = 15.0     # km — minimum distance from home to any turnpoint
MIN_LEG_RATIO = 0.15       # minimum leg as fraction of triangle perimeter (reject elongated)
SOARING_WINDOW_MARGIN_HR = 0.5  # 30 min buffer before soaring window end
SEGMENT_LENGTH_KM = 10.0    # km — discretization for leg scoring
START_TIME_STEP_MIN = 15    # minutes — start time sweep resolution

# Sterling airport
STERLING_ELEVATION_M = 140.0  # meters MSL (459 ft)

NM_TO_KM = 1.852
KM_TO_M = 1000.0
DEG_TO_RAD = math.pi / 180.0


class ForecastGrid:
    """Spatial index for fast nearest-cell lookups backed by scipy cKDTree."""

    def __init__(self, forecast: SoaringForecast):
        cells = forecast.cells
        self.lats = np.array([c.lat for c in cells])
        self.lons = np.array([c.lon for c in cells])
        self.climb = np.array([c.climb_rate for c in cells])
        self.wind_speed = np.array([c.wind_speed for c in cells])
        self.wind_dir = np.array([c.wind_dir for c in cells])
        self.od_risk = np.array([c.od_risk for c in cells])
        self.bl_top = np.array([c.bl_top_m for c in cells])
        self.terrain = np.array([c.terrain_m for c in cells])
        self.quality = np.array([c.quality_score for c in cells])
        # cKDTree for O(log N) nearest-neighbor lookups
        self._tree = cKDTree(np.column_stack((self.lats, self.lons)))

    def nearest_idx(self, lat: float, lon: float) -> int:
        _, idx = self._tree.query([lat, lon])
        return int(idx)

    def sample_along_leg(
        self, lat1: float, lon1: float, lat2: float, lon2: float, n_segments: int = 5,
    ) -> tuple[float, float, float]:
        """Sample conditions along a leg. Returns (avg_climb, avg_wind_speed, avg_wind_dir)."""
        # Vectorized: generate all sample points and query the tree in one batch
        t = np.linspace(0.0, 1.0, n_segments + 1)
        pts = np.column_stack((
            lat1 + t * (lat2 - lat1),
            lon1 + t * (lon2 - lon1),
        ))
        _, indices = self._tree.query(pts)
        avg_climb = float(np.mean(self.climb[indices]))
        avg_ws = float(np.mean(self.wind_speed[indices]))
        wd_rad = np.deg2rad(self.wind_dir[indices])
        avg_dir = float(np.degrees(np.arctan2(np.mean(np.sin(wd_rad)), np.mean(np.cos(wd_rad)))) % 360)
        return avg_climb, avg_ws, avg_dir


@dataclass
class TaskLeg:
    """One leg of a soaring task."""
    from_name: str
    from_lat: float
    from_lon: float
    to_name: str
    to_lat: float
    to_lon: float
    distance_km: float
    bearing_deg: float
    expected_time_min: float
    avg_thermal_kt: float
    headwind_kt: float
    mc_setting_kt: float
    xc_speed_kmh: float


@dataclass
class TaskResult:
    """A complete task recommendation."""
    rank: int = 0
    task_type: str = "triangle"
    turnpoints: list[str] = field(default_factory=list)
    turnpoint_objects: list[Turnpoint] = field(default_factory=list)
    total_distance_km: float = 0.0
    expected_speed_kmh: float = 0.0
    expected_duration_min: float = 0.0
    start_time_utc: float = 0.0  # decimal hours UTC
    legs: list[TaskLeg] = field(default_factory=list)
    is_fai: bool = False
    olc_points: float = 0.0  # distance_km × OLC multiplier


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in km."""
    R = 6371.0
    dlat = DEG_TO_RAD * (lat2 - lat1)
    dlon = DEG_TO_RAD * (lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(DEG_TO_RAD * lat1)
        * math.cos(DEG_TO_RAD * lat2)
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2 in degrees."""
    dlon = DEG_TO_RAD * (lon2 - lon1)
    y = math.sin(dlon) * math.cos(DEG_TO_RAD * lat2)
    x = (
        math.cos(DEG_TO_RAD * lat1) * math.sin(DEG_TO_RAD * lat2)
        - math.sin(DEG_TO_RAD * lat1) * math.cos(DEG_TO_RAD * lat2) * math.cos(dlon)
    )
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def is_fai_triangle(d1: float, d2: float, d3: float) -> bool:
    """Check if a triangle meets FAI rules (each leg >= 28% of total)."""
    total = d1 + d2 + d3
    if total == 0:
        return False
    return all(d / total >= 0.28 for d in [d1, d2, d3])


def _headwind_component(
    wind_speed: float,
    wind_dir: float,
    leg_bearing: float,
) -> float:
    """Compute headwind component along a leg bearing.

    Positive = headwind, negative = tailwind.
    Wind direction is where wind comes FROM (meteorological convention).
    """
    # Wind vector points in the direction the wind is going TO
    wind_to_dir = (wind_dir + 180) % 360
    angle_diff = DEG_TO_RAD * (leg_bearing - wind_to_dir)
    # Headwind is negative of wind component along leg direction
    return -wind_speed * math.cos(angle_diff)


def prefilter_turnpoints(
    turnpoints: list[Turnpoint],
    forecasts: dict[int, SoaringForecast],
    max_distance_nm: float = MAX_DISTANCE_NM,
    min_thermal: float = MIN_THERMAL_STRENGTH,
    home_lat: float = STERLING_LAT,
    home_lon: float = STERLING_LON,
) -> list[Turnpoint]:
    """Filter turnpoints to viable candidates based on forecast conditions.

    Removes:
    - Turnpoints beyond max distance from home
    - Turnpoints where average thermal strength is below threshold
    - Turnpoints in areas flagged for overdevelopment
    """
    if not forecasts:
        return [
            tp for tp in turnpoints
            if haversine_km(home_lat, home_lon, tp.lat, tp.lon) / NM_TO_KM <= max_distance_nm
        ]

    # Use the peak forecast hour (highest mean climb over convective cells)
    def _mean_positive_climb(h: int) -> float:
        vals = [c.climb_rate for c in forecasts[h].cells if c.climb_rate > 0]
        return float(np.mean(vals)) if vals else 0.0

    peak_hour = max(forecasts.keys(), key=_mean_positive_climb)
    grid = ForecastGrid(forecasts[peak_hour])

    viable = []
    for tp in turnpoints:
        dist_km = haversine_km(home_lat, home_lon, tp.lat, tp.lon)
        if dist_km < MIN_HOME_LEG_KM:
            continue  # Too close to home — degenerate triangle vertex
        dist_nm = dist_km / NM_TO_KM
        if dist_nm > max_distance_nm:
            continue
        idx = grid.nearest_idx(tp.lat, tp.lon)
        if grid.climb[idx] >= min_thermal and not grid.od_risk[idx]:
            viable.append(tp)

    logger.info(
        f"Pre-filtered {len(turnpoints)} → {len(viable)} viable turnpoints"
    )
    return viable


def _build_grid_cache(forecasts: dict[int, SoaringForecast]) -> dict[int, ForecastGrid]:
    """Pre-build ForecastGrid for each hour to avoid repeated construction."""
    return {h: ForecastGrid(fc) for h, fc in forecasts.items()}


def _get_grid_for_time(
    grid_cache: dict[int, ForecastGrid],
    time_utc: float,
) -> ForecastGrid:
    """Get the ForecastGrid closest to a given time (decimal hours UTC)."""
    target_hour = round(time_utc) % 24  # wrap around midnight
    available = sorted(grid_cache.keys())
    if not available:
        raise ValueError("No forecast hours available")
    best = min(available, key=lambda h: abs(h - target_hour))
    return grid_cache[best]


def score_triangle(
    tp1: Turnpoint,
    tp2: Turnpoint,
    tp3: Turnpoint,
    forecasts: dict[int, SoaringForecast],
    start_time_utc: float,
    wing_loading_kg: float = 500.0,
    grid_cache: dict[int, ForecastGrid] | None = None,
    soaring_window_end_utc: float = 21.0,
    home_lat: float = STERLING_LAT,
    home_lon: float = STERLING_LON,
    home_elevation_m: float = STERLING_ELEVATION_M,
    home_name: str = "Home",
    landable_tree: cKDTree | None = None,
    landable_lats: np.ndarray | None = None,
    landable_lons: np.ndarray | None = None,
    landable_elev_m: np.ndarray | None = None,
) -> TaskResult | None:
    """Score a single triangle task.

    Route: Home → TP1 → TP2 → TP3 → Home

    Returns TaskResult or None if the task is infeasible.
    """
    # Define the 4 legs: home→tp1, tp1→tp2, tp2→tp3, tp3→home
    waypoints = [
        (home_name, home_lat, home_lon),
        (tp1.name, tp1.lat, tp1.lon),
        (tp2.name, tp2.lat, tp2.lon),
        (tp3.name, tp3.lat, tp3.lon),
        (home_name, home_lat, home_lon),
    ]

    total_time_min = 0.0
    total_distance_km = 0.0
    legs: list[TaskLeg] = []
    current_time_utc = start_time_utc

    for i in range(len(waypoints) - 1):
        name1, lat1, lon1 = waypoints[i]
        name2, lat2, lon2 = waypoints[i + 1]

        dist_km = haversine_km(lat1, lon1, lat2, lon2)
        if dist_km < MIN_LEG_KM and i > 0 and i < len(waypoints) - 2:
            return None  # Leg too short (skip home legs from this check)

        brg = bearing_deg(lat1, lon1, lat2, lon2)

        # Time-aware sampling: estimate passage time at each sample point
        # and query the forecast grid valid for that time. This catches
        # legs that fly into areas where lift has died by arrival time.
        n_seg = max(2, int(dist_km / SEGMENT_LENGTH_KM))
        # Estimate rough leg duration for time interpolation (assume ~100 km/h)
        est_leg_hr = dist_km / 100.0

        climb_vals = []
        ws_vals = []
        wd_sin_vals = []
        wd_cos_vals = []
        for s in range(n_seg + 1):
            frac = s / n_seg
            pt_lat = lat1 + frac * (lat2 - lat1)
            pt_lon = lon1 + frac * (lon2 - lon1)
            pt_time = current_time_utc + frac * est_leg_hr

            if grid_cache:
                grid = _get_grid_for_time(grid_cache, pt_time)
            else:
                fc = forecasts[min(forecasts.keys(), key=lambda h: abs(h - round(pt_time)))]
                grid = ForecastGrid(fc)

            idx = grid.nearest_idx(pt_lat, pt_lon)
            c = grid.climb[idx]

            # Reject if any point is truly dead air (land-out territory)
            if c < MIN_CLIMB_FLOOR:
                return None

            # Check that at least one landable field is within safe glide range
            if landable_tree is not None:
                bl_top_m = grid.bl_top[idx]
                wind_spd = grid.wind_speed[idx]
                wind_d = grid.wind_dir[idx]
                _, nearby = landable_tree.query([pt_lat, pt_lon], k=3)
                reachable = False
                for li in (nearby if isinstance(nearby, np.ndarray) else [nearby]):
                    dist_to_field = haversine_km(
                        pt_lat, pt_lon, landable_lats[li], landable_lons[li],
                    ) * KM_TO_M
                    alt_agl = bl_top_m - landable_elev_m[li]
                    brg_to_field = bearing_deg(
                        pt_lat, pt_lon, landable_lats[li], landable_lons[li],
                    )
                    hw = _headwind_component(wind_spd, wind_d, brg_to_field)
                    if dist_to_field <= safe_glide_range_m(alt_agl, hw, wing_loading_kg):
                        reachable = True
                        break
                if not reachable:
                    return None

            climb_vals.append(c)
            ws_vals.append(grid.wind_speed[idx])
            wd_rad = DEG_TO_RAD * grid.wind_dir[idx]
            wd_sin_vals.append(math.sin(wd_rad))
            wd_cos_vals.append(math.cos(wd_rad))

        n_pts = n_seg + 1
        avg_climb = sum(climb_vals) / n_pts

        # Reject if the leg average is too weak to make useful progress
        if avg_climb < MIN_THERMAL_STRENGTH:
            return None

        avg_wind_speed = sum(ws_vals) / n_pts
        avg_wind_dir = math.degrees(math.atan2(
            sum(wd_sin_vals) / n_pts, sum(wd_cos_vals) / n_pts,
        )) % 360

        # Compute headwind component
        headwind = _headwind_component(avg_wind_speed, avg_wind_dir, brg)

        # MacCready speed-to-fly
        mc_setting = avg_climb  # use local thermal strength as MC
        v_opt, xc_speed = mccready_speed(
            mc_ms=mc_setting,
            headwind_ms=headwind,
            wing_loading_kg=wing_loading_kg,
        )

        if xc_speed <= 0:
            return None  # Can't make progress

        # Leg time
        leg_time_hr = (dist_km * KM_TO_M) / (xc_speed * 3600)
        leg_time_min = leg_time_hr * 60.0

        legs.append(TaskLeg(
            from_name=name1,
            from_lat=lat1,
            from_lon=lon1,
            to_name=name2,
            to_lat=lat2,
            to_lon=lon2,
            distance_km=dist_km,
            bearing_deg=brg,
            expected_time_min=leg_time_min,
            avg_thermal_kt=avg_climb * MS_TO_KT,
            headwind_kt=headwind * MS_TO_KT,
            mc_setting_kt=mc_setting * MS_TO_KT,
            xc_speed_kmh=xc_speed * MS_TO_KMH,
        ))

        total_distance_km += dist_km
        total_time_min += leg_time_min
        current_time_utc += leg_time_hr

        # Reject task if it runs past the soaring window (with safety margin)
        if current_time_utc > soaring_window_end_utc - SOARING_WINDOW_MARGIN_HR:
            return None

    # Triangle distances (excluding home legs for FAI check)
    d1 = haversine_km(tp1.lat, tp1.lon, tp2.lat, tp2.lon)
    d2 = haversine_km(tp2.lat, tp2.lon, tp3.lat, tp3.lon)
    d3 = haversine_km(tp3.lat, tp3.lon, tp1.lat, tp1.lon)
    triangle_km = d1 + d2 + d3

    # Reject overly elongated triangles — impractical to fly
    if triangle_km > 0:
        min_leg = min(d1, d2, d3)
        if min_leg / triangle_km < MIN_LEG_RATIO:
            return None

    # Final glide check from last TP (tp3) to home
    dist_home_m = haversine_km(tp3.lat, tp3.lon, home_lat, home_lon) * KM_TO_M
    last_leg = legs[-1] if legs else None
    headwind_home = last_leg.headwind_kt / MS_TO_KT if last_leg else 0.0

    alt_needed = final_glide_altitude(
        distance_m=dist_home_m,
        headwind_ms=headwind_home,
        wing_loading_kg=wing_loading_kg,
    )

    # Check if BL top at last TP is sufficient for final glide
    if grid_cache:
        last_grid = _get_grid_for_time(grid_cache, current_time_utc)
        idx = last_grid.nearest_idx(tp3.lat, tp3.lon)
        available_alt = last_grid.bl_top[idx]
        if available_alt < alt_needed - home_elevation_m:
            return None  # Can't make final glide

    if total_time_min <= 0:
        return None

    fai = is_fai_triangle(d1, d2, d3)
    multiplier = OLC_FAI_MULTIPLIER if fai else OLC_FLAT_MULTIPLIER

    return TaskResult(
        task_type="triangle",
        turnpoints=[tp1.name, tp2.name, tp3.name],
        turnpoint_objects=[tp1, tp2, tp3],
        total_distance_km=total_distance_km,
        expected_speed_kmh=(total_distance_km / total_time_min) * 60.0,
        expected_duration_min=total_time_min,
        start_time_utc=start_time_utc,
        legs=legs,
        is_fai=fai,
        olc_points=triangle_km * multiplier,
    )


def optimize_task(
    turnpoints: list[Turnpoint],
    forecasts: dict[int, SoaringForecast],
    soaring_window_start_utc: float = 15.0,  # 15z = 11am EDT
    soaring_window_end_utc: float = 21.0,    # 21z = 5pm EDT
    wing_loading_kg: float = 500.0,
    task_type: str = "triangle",
    top_n: int = 5,
    check_airspace: bool = True,
    on_progress: Callable[[dict], None] | None = None,
    home_lat: float = STERLING_LAT,
    home_lon: float = STERLING_LON,
    home_elevation_m: float = STERLING_ELEVATION_M,
    home_name: str = "Home",
) -> list[TaskResult]:
    """Find the optimal soaring task.

    Args:
        turnpoints: Pre-filtered list of viable turnpoints.
        forecasts: Dict mapping forecast hour → SoaringForecast.
        soaring_window_start_utc: Earliest start time (decimal hours UTC).
        soaring_window_end_utc: Latest reasonable start time.
        wing_loading_kg: Glider all-up mass.
        task_type: "triangle", "fai_triangle", or "out_and_return".
        top_n: Number of top tasks to return.
        check_airspace: Whether to check for airspace violations.

    Returns:
        Ranked list of TaskResult objects.
    """
    # Sort turnpoints by proximity to home so nearby combinations are
    # evaluated first — intermediate "best so far" results are immediately
    # relevant and the optimizer converges on good local tasks early.
    turnpoints = sorted(
        turnpoints,
        key=lambda tp: haversine_km(home_lat, home_lon, tp.lat, tp.lon),
    )

    n = len(turnpoints)
    total_combos = _comb(n, 3)
    logger.info(f"Optimizing over {n} turnpoints → {total_combos:,} triangles")

    # Pre-build grid cache for fast lookups during scoring
    grid_cache = _build_grid_cache(forecasts)

    # Build spatial index of landable fields for glide-range safety check
    landables = get_landable_fields()
    l_lats = np.array([f.lat for f in landables])
    l_lons = np.array([f.lon for f in landables])
    l_elev = np.array([f.elevation_ft / M_TO_FT for f in landables])
    landable_tree = cKDTree(np.column_stack((l_lats, l_lons)))
    logger.info(f"Landable field index: {len(landables)} fields")

    # Generate start times to sweep
    start_times = []
    t = soaring_window_start_utc
    while t <= soaring_window_end_utc - 1.0:  # need at least 1 hour for a task
        start_times.append(t)
        t += START_TIME_STEP_MIN / 60.0

    # Pre-compute pairwise distance matrix (avoids redundant haversine calls)
    tp_lats = np.array([tp.lat for tp in turnpoints])
    tp_lons = np.array([tp.lon for tp in turnpoints])
    pair_dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(tp_lats[i], tp_lons[i], tp_lats[j], tp_lons[j])
            pair_dist[i][j] = d
            pair_dist[j][i] = d

    # Pre-compute home-to-turnpoint distances
    home_dist_nm = np.array([
        haversine_km(home_lat, home_lon, tp.lat, tp.lon) / NM_TO_KM
        for tp in turnpoints
    ])

    # Pre-compute and cache airspace checks per turnpoint pair
    airspace_cache: dict[tuple[int, int], bool] = {}
    def _leg_has_class_b(i: int, j: int) -> bool:
        key = (min(i, j), max(i, j))
        if key not in airspace_cache:
            violations = leg_airspace_check(
                tp_lats[i], tp_lons[i], tp_lats[j], tp_lons[j],
                cruise_altitude_ft=5000.0, n_samples=5,
            )
            airspace_cache[key] = any(v.airspace_class == "B" for v in violations)
        return airspace_cache[key]

    best_results: list[TaskResult] = []
    evaluated = 0
    skipped_distance = 0
    skipped_olc = 0
    skipped_airspace = 0
    feasible = 0
    log_interval = max(1, total_combos // 100)  # log ~100 times

    # Send initial progress event
    if on_progress:
        on_progress({
            "type": "progress",
            "pct": 0,
            "evaluated": 0,
            "total": total_combos,
            "feasible": 0,
            "best_olc_points": 0,
        })

    for i, j, k in itertools.combinations(range(n), 3):
        evaluated += 1

        if evaluated % log_interval == 0:
            pct = (evaluated / total_combos) * 100
            best_olc = best_results[0].olc_points if best_results else 0
            logger.info(
                f"  {pct:.0f}% ({evaluated:,}/{total_combos:,}) — "
                f"{feasible} feasible, best {best_olc:.0f} OLC pts"
            )
            if on_progress:
                on_progress({
                    "type": "progress",
                    "pct": round(pct, 1),
                    "evaluated": evaluated,
                    "total": total_combos,
                    "feasible": feasible,
                    "best_olc_points": round(best_olc, 1),
                })

        # Quick distance check — skip tiny or huge triangles
        d_home_total = home_dist_nm[i] + home_dist_nm[j] + home_dist_nm[k]
        if d_home_total < 60 or d_home_total > 600:
            skipped_distance += 1
            continue

        # OLC upper-bound pruning — triangle perimeter from precomputed matrix
        triangle_km = pair_dist[i][j] + pair_dist[j][k] + pair_dist[k][i]
        max_olc = triangle_km * OLC_FAI_MULTIPLIER  # best-case multiplier
        if len(best_results) >= top_n and max_olc <= best_results[-1].olc_points:
            skipped_olc += 1
            continue

        # Airspace check on the 3 turnpoint legs (cached per pair)
        if check_airspace:
            if _leg_has_class_b(i, j) or _leg_has_class_b(j, k) or _leg_has_class_b(k, i):
                skipped_airspace += 1
                continue

        tp1, tp2, tp3 = turnpoints[i], turnpoints[j], turnpoints[k]

        # Sweep start times and both route directions (clockwise / counter-clockwise).
        # The order of turnpoints affects leg timing and final glide feasibility.
        best_for_combo: TaskResult | None = None
        for t1, t2, t3 in [(tp1, tp2, tp3), (tp1, tp3, tp2)]:
            for start_time in start_times:
                result = score_triangle(
                    t1, t2, t3, forecasts, start_time, wing_loading_kg,
                    grid_cache=grid_cache,
                    soaring_window_end_utc=soaring_window_end_utc,
                    home_lat=home_lat, home_lon=home_lon,
                    home_elevation_m=home_elevation_m, home_name=home_name,
                    landable_tree=landable_tree,
                    landable_lats=l_lats, landable_lons=l_lons,
                    landable_elev_m=l_elev,
                )
                if result is None:
                    continue

                if task_type == "fai_triangle" and not result.is_fai:
                    continue

                if (
                    best_for_combo is None
                    or result.olc_points > best_for_combo.olc_points
                ):
                    best_for_combo = result

        if best_for_combo is not None:
            feasible += 1
            prev_best_olc = best_results[0].olc_points if best_results else 0
            _insert_ranked(best_results, best_for_combo, top_n)
            # Notify if the #1 task changed
            new_best_olc = best_results[0].olc_points
            if on_progress and new_best_olc > prev_best_olc:
                on_progress({
                    "type": "new_best",
                    "task": best_results[0],
                })

    # Assign ranks
    for i, r in enumerate(best_results):
        r.rank = i + 1

    logger.info(
        f"Optimizer complete: {evaluated:,} evaluated, {skipped_distance:,} skipped (distance), "
        f"{skipped_olc:,} skipped (OLC pruning), "
        f"{skipped_airspace:,} skipped (airspace), {feasible} feasible tasks"
    )
    if best_results:
        r = best_results[0]
        logger.info(
            f"Best task: {' → '.join(r.turnpoints)} — "
            f"{r.total_distance_km:.0f} km, {r.olc_points:.0f} OLC pts "
            f"({'FAI' if r.is_fai else 'flat'} ×{'1.4' if r.is_fai else '1.2'})"
        )

    return best_results


def _insert_ranked(
    results: list[TaskResult],
    new: TaskResult,
    max_size: int,
) -> None:
    """Insert a result into a sorted list (by OLC points), maintaining top_n size."""
    # Find insertion point
    idx = 0
    for idx, existing in enumerate(results):
        if new.olc_points > existing.olc_points:
            break
    else:
        idx = len(results)

    results.insert(idx, new)
    if len(results) > max_size:
        results.pop()


def _comb(n: int, k: int) -> int:
    """Compute n choose k."""
    if k > n or k < 0:
        return 0
    return math.comb(n, k)
