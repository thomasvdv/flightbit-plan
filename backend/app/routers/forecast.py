"""Forecast and airspace API endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
from datetime import datetime

import numpy as np

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.services.airspace import get_airspace_geojson
from app.services.hrrr_fetcher import fetch_soaring_data, latest_available_run
from app.services.soaring_forecast import (
    SoaringForecast,
    deaccumulate_shtfl,
    estimate_soaring_window,
    process_forecast_hour,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["forecast"])

# Shared cache: processed forecasts keyed by "YYYYMMDD_HHz"
_forecast_cache: dict[str, dict] = {}
_processed_forecasts_cache: dict[str, dict[int, SoaringForecast]] = {}


@router.delete("/forecast/cache")
async def clear_cache():
    """Clear all in-memory forecast caches."""
    _forecast_cache.clear()
    _processed_forecasts_cache.clear()
    return {"status": "cleared"}


def _fetch_and_process(
    run_date: datetime,
    run_hour: int,
    on_fetch_progress: callable | None = None,
) -> tuple[dict, dict[int, SoaringForecast]]:
    """Blocking function: fetch HRRR data + process into soaring forecasts.

    Returns (api_response_dict, processed_forecasts_by_hour).
    """
    raw_data = fetch_soaring_data(run_date, run_hour, on_progress=on_fetch_progress)

    # De-accumulate SHTFL from period-average to hourly values
    deaccumulate_shtfl(raw_data)

    forecasts: dict[int, SoaringForecast] = {}
    for fxx, datasets in raw_data.items():
        valid_hour = (run_hour + fxx) % 24
        try:
            fc = process_forecast_hour(
                datasets["sfc"],
                datasets["prs"],
                date_str=f"{run_date:%Y-%m-%d}",
                model_run=run_hour,
                valid_hour=valid_hour,
            )
            forecasts[valid_hour] = fc
            if fc.cells:
                wstars = [c.wstar for c in fc.cells]
                shtfls = [c.shtfl for c in fc.cells]
                logger.info(
                    f"Hour {valid_hour:02d}z: mean_wstar={np.mean(wstars):.2f} m/s, "
                    f"max_wstar={np.max(wstars):.2f} m/s, "
                    f"mean_shtfl={np.mean(shtfls):.0f} W/m²"
                )
        except Exception as e:
            logger.warning(f"Failed to process f{fxx:02d}: {e}")

    if not forecasts:
        raise RuntimeError("No forecast hours processed")

    # Find peak hour using W*-weighted centroid over daylight hours.
    # Using max or mean of W* biases late because the area of positive
    # cells expands through the afternoon (especially with period-average
    # SHTFL data). The centroid — sum(hour × p90_wstar) / sum(p90_wstar) —
    # naturally gives the "center of mass" of the soaring day, typically
    # mid-afternoon when thermal strength and coverage are both good.
    daylight_hours = sorted(h for h in forecasts.keys() if 13 <= h <= 23)
    if not daylight_hours:
        daylight_hours = sorted(forecasts.keys())

    weighted_sum = 0.0
    weight_total = 0.0
    for h in daylight_hours:
        vals = [c.wstar for c in forecasts[h].cells if c.wstar > 0]
        if vals:
            p90 = float(np.percentile(vals, 90))
            weighted_sum += h * p90
            weight_total += p90

    if weight_total > 0:
        centroid = weighted_sum / weight_total
        peak_hour = min(daylight_hours, key=lambda h: abs(h - centroid))
    else:
        peak_hour = daylight_hours[len(daylight_hours) // 2]

    start, end = estimate_soaring_window(forecasts)
    peak_fc = forecasts[peak_hour]

    api_result = {
        "date": f"{run_date:%Y-%m-%d}",
        "model_run": f"{run_hour:02d}z",
        "peak_hour_utc": peak_hour,
        "soaring_window_start_utc": start,
        "soaring_window_end_utc": end,
        "grid_cells": len(peak_fc.cells),
        "cells": [
            {
                "lat": c.lat,
                "lon": c.lon,
                "wstar_ms": round(c.wstar, 2),
                "climb_rate_kt": round(c.climb_rate * 1.94384, 1),
                "bl_top_ft": round(c.bl_top_m * 3.28084),
                "wind_speed_kt": round(c.wind_speed * 1.94384, 1),
                "wind_dir_deg": round(c.wind_dir),
                "cu_flag": c.cu_flag,
                "od_risk": c.od_risk,
                "quality_score": round(c.quality_score, 1),
            }
            for c in peak_fc.cells
        ],
    }

    return api_result, forecasts


def _resolve_run(date: str | None, model_run: str) -> tuple[datetime, int]:
    """Parse date/model_run params into (run_date, run_hour)."""
    run_hour = int(model_run.replace("z", ""))
    if date is None:
        return latest_available_run()
    return datetime.strptime(date, "%Y-%m-%d"), run_hour


@router.get("/forecast/stream")
async def stream_forecast(
    date: str | None = Query(None),
    model_run: str = Query("12z"),
):
    """Stream forecast fetch + processing progress via SSE.

    Events:
      - progress: {completed, total, phase}
      - done: {<full forecast response>}
      - error: {error: string}
    """
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"

    if cache_key in _forecast_cache:
        async def cached_stream():
            yield f"event: done\ndata: {json.dumps({'data': _forecast_cache[cache_key]})}\n\n"
        return StreamingResponse(cached_stream(), media_type="text/event-stream")

    q: queue.Queue[dict | None] = queue.Queue()

    def on_fetch_progress(completed: int, total: int):
        q.put({"type": "progress", "completed": completed, "total": total, "phase": "fetch"})

    def run():
        try:
            api_result, forecasts = _fetch_and_process(run_date, run_hour, on_fetch_progress)
            _forecast_cache[cache_key] = api_result
            _processed_forecasts_cache[cache_key] = forecasts
            q.put({"type": "done", "data": api_result})
        except Exception as e:
            q.put({"type": "error", "error": str(e)})
        q.put(None)

    async def event_stream():
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, run)
        while True:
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


@router.get("/forecast")
async def get_forecast(
    date: str | None = Query(None, description="Date YYYY-MM-DD, defaults to today"),
    model_run: str = Query("12z", description="Model run, e.g., 12z"),
):
    """Return processed soaring forecast grid for a given date/model run."""
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"

    if cache_key in _forecast_cache:
        return _forecast_cache[cache_key]

    logger.info(f"Fetching forecast for {cache_key} (this may take a few minutes)...")

    try:
        api_result, forecasts = await asyncio.to_thread(
            _fetch_and_process, run_date, run_hour
        )
    except Exception as e:
        logger.error(f"Forecast failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    _forecast_cache[cache_key] = api_result
    _processed_forecasts_cache[cache_key] = forecasts
    return api_result


def get_cached_forecasts(date: str | None, model_run: str) -> tuple[str, dict[int, SoaringForecast] | None]:
    """Get processed forecasts from cache. Used by the task router."""
    run_date, run_hour = _resolve_run(date, model_run)
    cache_key = f"{run_date:%Y%m%d}_{run_hour:02d}z"
    return cache_key, _processed_forecasts_cache.get(cache_key)


@router.get("/forecast/hourly")
async def get_forecast_hourly(
    date: str | None = Query(None),
    hour: int = Query(18, ge=0, le=23),
):
    """Return single-hour forecast grid."""
    return {
        "status": "not_implemented",
        "note": "Use /forecast for the peak-hour grid. Per-hour endpoint coming soon.",
        "date": date,
        "hour": hour,
    }


@router.get("/airspace")
async def get_airspace():
    """Return airspace polygons as GeoJSON for map display."""
    return get_airspace_geojson()
