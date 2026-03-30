"""Task and turnpoint API endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

import numpy as np

from app.routers.forecast import _fetch_and_process, _processed_forecasts_cache, _resolve_run
from app.services.soaring_forecast import estimate_soaring_window
from scipy.spatial import cKDTree

from app.services.glider_performance import M_TO_FT, safe_glide_range_m
from app.services.task_optimizer import (
    ForecastGrid,
    TaskResult,
    bearing_deg,
    haversine_km,
    optimize_task,
    prefilter_turnpoints,
    _headwind_component,
)
from app.services.turnpoints import get_landable_fields, get_turnpoints

STERLING_LAT = 42.4262
STERLING_LON = -71.7938

logger = logging.getLogger(__name__)
router = APIRouter(tags=["task"])


def _task_to_dict(r: TaskResult) -> dict:
    """Serialize a TaskResult to a JSON-compatible dict."""
    return {
        "rank": r.rank,
        "task_type": r.task_type,
        "is_fai": r.is_fai,
        "turnpoints": r.turnpoints,
        "total_distance_km": round(r.total_distance_km, 1),
        "expected_speed_kmh": round(r.expected_speed_kmh, 1),
        "expected_duration_min": round(r.expected_duration_min),
        "olc_points": round(r.olc_points, 1),
        "start_time_utc": f"{int(r.start_time_utc):02d}:{int((r.start_time_utc % 1) * 60):02d}z",
        "legs": [
            {
                "from": leg.from_name,
                "to": leg.to_name,
                "distance_km": round(leg.distance_km, 1),
                "bearing_deg": round(leg.bearing_deg),
                "time_min": round(leg.expected_time_min),
                "thermal_kt": round(leg.avg_thermal_kt, 1),
                "headwind_kt": round(leg.headwind_kt, 1),
                "mc_kt": round(leg.mc_setting_kt, 1),
                "xc_speed_kmh": round(leg.xc_speed_kmh, 1),
            }
            for leg in r.legs
        ],
    }


@router.get("/task")
async def get_task(
    date: str | None = Query(None, description="Date YYYY-MM-DD"),
    home_field: str = Query("3B3", description="Home airfield ICAO"),
    task_type: str = Query("triangle", description="triangle, fai_triangle"),
    wing_loading: float = Query(500.0, description="All-up mass in kg"),
    model_run: str = Query("12z", description="Model run, e.g., 12z"),
    home_lat: float = Query(STERLING_LAT, description="Home latitude"),
    home_lon: float = Query(STERLING_LON, description="Home longitude"),
    home_name: str = Query("Sterling", description="Home field name"),
):
    """Return optimized task recommendations.

    Reuses forecast data from /api/forecast if already cached.
    Otherwise fetches and processes HRRR data.
    """
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"

    # Try to reuse cached processed forecasts
    forecasts = _processed_forecasts_cache.get(cache_key)

    if forecasts is None:
        logger.info(f"No cached forecast for {cache_key}, fetching...")
        try:
            _, forecasts = await asyncio.to_thread(
                _fetch_and_process, run_date, run_hour
            )
            _processed_forecasts_cache[cache_key] = forecasts
        except Exception as e:
            logger.error(f"HRRR fetch failed: {e}")
            raise HTTPException(status_code=502, detail=str(e))

    # Load and filter turnpoints
    all_tps = get_turnpoints()
    viable_tps = prefilter_turnpoints(all_tps, forecasts, home_lat=home_lat, home_lon=home_lon)

    if len(viable_tps) < 3:
        return {
            "date": f"{run_date:%Y-%m-%d}",
            "model_run": f"{run_hour:02d}z",
            "home_field": home_field,
            "task_type": task_type,
            "turnpoints_evaluated": len(viable_tps),
            "status": "insufficient_turnpoints",
            "message": f"Only {len(viable_tps)} viable turnpoints — need at least 3",
            "tasks": [],
        }

    # Use actual soaring window from forecast
    sw_start, sw_end = estimate_soaring_window(forecasts)
    sw_start_f = float(sw_start) if sw_start is not None else 15.0
    sw_end_f = float(sw_end) if sw_end is not None else 21.0

    # Run optimizer in thread (CPU-intensive)
    results = await asyncio.to_thread(
        optimize_task,
        viable_tps,
        forecasts,
        soaring_window_start_utc=sw_start_f,
        soaring_window_end_utc=sw_end_f,
        wing_loading_kg=wing_loading,
        task_type=task_type,
        top_n=5,
        home_lat=home_lat,
        home_lon=home_lon,
        home_name=home_name,
    )

    return {
        "date": f"{run_date:%Y-%m-%d}",
        "model_run": f"{run_hour:02d}z",
        "home_field": home_field,
        "task_type": task_type,
        "turnpoints_evaluated": len(viable_tps),
        "tasks": [_task_to_dict(r) for r in results],
    }


@router.get("/task/stream")
async def stream_task(
    date: str | None = Query(None),
    home_field: str = Query("3B3"),
    task_type: str = Query("triangle"),
    wing_loading: float = Query(500.0),
    model_run: str = Query("12z"),
    home_lat: float = Query(STERLING_LAT),
    home_lon: float = Query(STERLING_LON),
    home_name: str = Query("Sterling"),
):
    """Stream task optimization via Server-Sent Events.

    Events:
      - progress: {pct, evaluated, total, feasible, best_speed_kmh}
      - task: full task dict (new best #1 found)
      - done: {tasks: [...final top 5...]}
    """
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"

    forecasts = _processed_forecasts_cache.get(cache_key)
    if forecasts is None:
        try:
            _, forecasts = await asyncio.to_thread(
                _fetch_and_process, run_date, run_hour
            )
            _processed_forecasts_cache[cache_key] = forecasts
        except Exception as e:
            async def error_stream():
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            return StreamingResponse(error_stream(), media_type="text/event-stream")

    all_tps = get_turnpoints()
    viable_tps = prefilter_turnpoints(all_tps, forecasts, home_lat=home_lat, home_lon=home_lon)

    if len(viable_tps) < 3:
        async def empty_stream():
            yield f"event: done\ndata: {json.dumps({'tasks': []})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    # Use actual soaring window from forecast
    sw_start, sw_end = estimate_soaring_window(forecasts)
    sw_start_f = float(sw_start) if sw_start is not None else 15.0
    sw_end_f = float(sw_end) if sw_end is not None else 21.0

    # Thread-safe queue for optimizer → SSE stream communication
    q: queue.Queue[dict | None] = queue.Queue()

    def on_progress(msg: dict):
        if msg["type"] == "new_best":
            msg = {"type": "new_best", "task": _task_to_dict(msg["task"])}
        q.put(msg)

    def run_optimizer():
        results = optimize_task(
            viable_tps, forecasts,
            soaring_window_start_utc=sw_start_f,
            soaring_window_end_utc=sw_end_f,
            wing_loading_kg=wing_loading, task_type=task_type,
            top_n=5, on_progress=on_progress,
            home_lat=home_lat, home_lon=home_lon,
            home_name=home_name,
        )
        q.put({"type": "done", "tasks": [_task_to_dict(r) for r in results]})
        q.put(None)  # sentinel

    async def event_stream():
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, run_optimizer)

        while True:
            # Poll the queue without blocking the event loop
            try:
                msg = await asyncio.to_thread(q.get, timeout=0.5)
            except Exception:
                continue

            if msg is None:
                break

            event_type = msg.pop("type", "progress")
            yield f"event: {event_type}\ndata: {json.dumps(msg)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/turnpoints")
async def get_turnpoints_api(
    bbox: str | None = Query(None, description="Bounding box: lat1,lon1,lat2,lon2"),
):
    """Return the turnpoint database with metadata."""
    tps = get_turnpoints()

    if bbox:
        try:
            parts = [float(x) for x in bbox.split(",")]
            lat1, lon1, lat2, lon2 = parts
            tps = [
                tp for tp in tps
                if lat1 <= tp.lat <= lat2 and lon1 <= tp.lon <= lon2
            ]
        except (ValueError, IndexError):
            raise HTTPException(status_code=400, detail="Invalid bbox format")

    return {
        "count": len(tps),
        "turnpoints": [
            {
                "name": tp.name,
                "code": tp.code,
                "lat": tp.lat,
                "lon": tp.lon,
                "elevation_ft": tp.elevation_ft,
                "distance_nm": round(tp.distance_nm, 1),
                "bearing_deg": round(tp.bearing_deg),
                "is_control_point": tp.is_control_point,
                "control_number": tp.control_number,
                "runway_dir": tp.runway_dir,
                "runway_length_ft": tp.runway_length_ft,
                "landability": tp.landability,
                "frequency": tp.frequency,
            }
            for tp in tps
        ],
    }


@router.get("/task/profile")
async def get_route_profile(
    turnpoints_param: str = Query(..., alias="turnpoints", description="Comma-separated turnpoint route: TP1,TP2,TP3"),
    model_run: str = Query("12z"),
    date: str | None = Query(None),
    n_samples: int = Query(30, ge=10, le=100),
    home_lat: float = Query(STERLING_LAT),
    home_lon: float = Query(STERLING_LON),
    home_name: str = Query("Home"),
):
    """Return forecast profile along a task route for the timeline chart.

    Samples conditions at points along Home → TP1 → TP2 → TP3 → Home
    for each available forecast hour.
    """
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"
    forecasts = _processed_forecasts_cache.get(cache_key)
    if forecasts is None:
        raise HTTPException(status_code=404, detail="No forecast cached. Load forecast first.")

    # Resolve turnpoint names to coordinates
    all_tps = {tp.name: tp for tp in get_turnpoints()}
    tp_names = [n.strip() for n in turnpoints_param.split(",")]

    waypoints = [(home_lat, home_lon, home_name)]
    for name in tp_names:
        tp = all_tps.get(name)
        if tp is None:
            raise HTTPException(status_code=400, detail=f"Turnpoint '{name}' not found")
        waypoints.append((tp.lat, tp.lon, name))
    waypoints.append((home_lat, home_lon, home_name))

    # Compute cumulative distances along the route
    sample_points: list[dict] = []
    cum_dist = 0.0
    turnpoint_distances = [0.0]

    for i in range(len(waypoints) - 1):
        lat1, lon1, _ = waypoints[i]
        lat2, lon2, name2 = waypoints[i + 1]
        leg_dist = haversine_km(lat1, lon1, lat2, lon2)
        leg_samples = max(2, int(n_samples * leg_dist / max(sum(
            haversine_km(waypoints[j][0], waypoints[j][1], waypoints[j + 1][0], waypoints[j + 1][1])
            for j in range(len(waypoints) - 1)
        ), 1)))

        for s in range(leg_samples):
            t = s / leg_samples
            lat = lat1 + t * (lat2 - lat1)
            lon = lon1 + t * (lon2 - lon1)
            d = cum_dist + t * leg_dist
            sample_points.append({"lat": lat, "lon": lon, "dist_km": d})

        cum_dist += leg_dist
        turnpoint_distances.append(cum_dist)

    # Add final point
    sample_points.append({
        "lat": waypoints[-1][0],
        "lon": waypoints[-1][1],
        "dist_km": cum_dist,
    })

    # Build landable field spatial index for glide range info
    landables = get_landable_fields()
    l_lats = np.array([f.lat for f in landables])
    l_lons = np.array([f.lon for f in landables])
    l_elev_m = np.array([f.elevation_ft / M_TO_FT for f in landables])
    l_names = [f.name for f in landables]
    l_tree = cKDTree(np.column_stack((l_lats, l_lons)))

    # Sample forecast data at each point for each hour
    daylight_hours = sorted(h for h in forecasts.keys() if 13 <= h <= 23)
    hours_data = []

    for hour in daylight_hours:
        grid = ForecastGrid(forecasts[hour])
        points = []
        for sp in sample_points:
            idx = grid.nearest_idx(sp["lat"], sp["lon"])
            bl_top_m = float(grid.bl_top[idx])
            wind_spd = float(grid.wind_speed[idx])
            wind_d = float(grid.wind_dir[idx])

            # Find reachable landable fields from this point
            _, nearby = l_tree.query([sp["lat"], sp["lon"]], k=5)
            reachable = []
            for li in nearby:
                dist_m = haversine_km(sp["lat"], sp["lon"], l_lats[li], l_lons[li]) * 1000
                alt_agl = bl_top_m - l_elev_m[li]
                brg = bearing_deg(sp["lat"], sp["lon"], l_lats[li], l_lons[li])
                hw = _headwind_component(wind_spd, wind_d, brg)
                if dist_m <= safe_glide_range_m(alt_agl, hw):
                    reachable.append({
                        "name": l_names[li],
                        "lat": round(float(l_lats[li]), 4),
                        "lon": round(float(l_lons[li]), 4),
                        "dist_km": round(dist_m / 1000, 1),
                    })

            points.append({
                "dist_km": round(sp["dist_km"], 1),
                "lat": round(sp["lat"], 4),
                "lon": round(sp["lon"], 4),
                "climb_kt": round(float(grid.climb[idx]) * 1.94384, 1),
                "bl_top_ft": round(bl_top_m * 3.28084),
                "terrain_ft": round(float(grid.terrain[idx]) * 3.28084),
                "wind_speed_kt": round(wind_spd * 1.94384, 1),
                "quality": round(float(grid.quality[idx]), 1),
                "landables": reachable,
            })
        hours_data.append({
            "hour_utc": hour,
            "points": points,
        })

    return {
        "total_distance_km": round(cum_dist, 1),
        "turnpoint_distances_km": [round(d, 1) for d in turnpoint_distances],
        "turnpoint_names": [home_name] + tp_names + [home_name],
        "hours": hours_data,
    }
