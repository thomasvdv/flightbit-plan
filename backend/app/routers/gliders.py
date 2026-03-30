"""API endpoints for the multi-glider polar database."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.services.polar_database import (
    get_glider,
    list_gliders,
    polar_best_ld,
    polar_circling_sink,
    polar_min_sink,
    polar_sink_rate,
)

router = APIRouter(tags=["gliders"])

MS_TO_KT = 1.0 / 0.514444
KMH_TO_KT = 1.0 / 1.852
KMH_TO_MS = 1.0 / 3.6


def _glider_summary(g) -> dict:
    ld, speed_ms, sink_ms = polar_best_ld(g)
    min_sink_ms, _ = polar_min_sink(g)
    return {
        "id": g.id,
        "name": g.name,
        "manufacturer": g.manufacturer,
        "class": g.glider_class,
        "wingspan_m": g.wingspan_m,
        "reference_mass_kg": g.reference_mass_kg,
        "min_mass_kg": g.min_mass_kg,
        "max_mass_kg": g.max_mass_kg,
        "best_ld": round(ld, 1),
        "best_ld_speed_kt": round(speed_ms * MS_TO_KT, 1),
        "min_sink_kt": round(min_sink_ms * MS_TO_KT, 2),
    }


@router.get("/gliders")
async def list_all_gliders():
    """List all available glider types with summary performance."""
    gliders = list_gliders()
    return {
        "count": len(gliders),
        "gliders": [_glider_summary(g) for g in gliders],
    }


@router.get("/gliders/{glider_id}/polar")
async def get_polar(
    glider_id: str,
    mass_kg: float | None = Query(None, description="Override mass (kg), defaults to reference mass"),
):
    """Return full polar curve data for a specific glider."""
    try:
        g = get_glider(glider_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Glider '{glider_id}' not found")

    mass = mass_kg if mass_kg is not None else g.reference_mass_kg

    # Polar curve at 5 km/h intervals
    points = []
    for v_kmh in range(60, 260, 5):
        v_ms = v_kmh * KMH_TO_MS
        sink = polar_sink_rate(g, v_ms, mass_kg=mass)
        if sink <= 0:
            continue
        ld = (v_ms / sink) if sink > 0 else 0.0
        points.append({
            "airspeed_kmh": v_kmh,
            "airspeed_kt": round(v_kmh * KMH_TO_KT, 1),
            "sink_ms": round(sink, 3),
            "sink_kt": round(sink * MS_TO_KT, 2),
            "ld_ratio": round(ld, 1),
        })

    # Summary performance
    ld, ld_speed, ld_sink = polar_best_ld(g, mass_kg=mass)
    ms_sink, ms_speed = polar_min_sink(g, mass_kg=mass)

    return {
        "glider": _glider_summary(g),
        "mass_kg": mass,
        "polar_points": points,
        "best_ld": {
            "ratio": round(ld, 1),
            "speed_kt": round(ld_speed * MS_TO_KT, 1),
            "sink_kt": round(ld_sink * MS_TO_KT, 2),
        },
        "min_sink": {
            "sink_kt": round(ms_sink * MS_TO_KT, 2),
            "speed_kt": round(ms_speed * MS_TO_KT, 1),
        },
        "circling_sink": {
            "bank_30_deg": {"sink_kt": round(polar_circling_sink(g, 30.0, mass) * MS_TO_KT, 2)},
            "bank_45_deg": {"sink_kt": round(polar_circling_sink(g, 45.0, mass) * MS_TO_KT, 2)},
            "bank_60_deg": {"sink_kt": round(polar_circling_sink(g, 60.0, mass) * MS_TO_KT, 2)},
        },
    }
