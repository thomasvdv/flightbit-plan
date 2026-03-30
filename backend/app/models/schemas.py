"""Pydantic response models for the Flightbit API."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class PolarPoint(BaseModel):
    airspeed_kt: float
    sink_kt: float
    ld_ratio: float


class GliderConfig(BaseModel):
    wing_loading_kg: float
    flap_setting: str


class TurnpointResponse(BaseModel):
    name: str
    lat: float
    lon: float
    elevation_ft: float | None = None
    runway_info: str | None = None
    landability: str | None = None
    is_control_point: bool = False
    control_number: int | None = None


class TaskLeg(BaseModel):
    from_name: str
    to_name: str
    distance_km: float
    bearing_deg: float
    expected_time_min: float
    thermal_strength_kt: float
    headwind_kt: float
    mc_setting_kt: float
    xc_speed_kmh: float


class TaskRecommendation(BaseModel):
    rank: int
    task_type: str
    turnpoints: list[str]
    total_distance_km: float
    expected_speed_kmh: float
    expected_duration_min: float
    start_time_utc: str
    legs: list[TaskLeg]


class ForecastCell(BaseModel):
    lat: float
    lon: float
    wstar_ms: float
    climb_rate_kt: float
    bl_top_ft: float
    wind_speed_kt: float
    wind_dir_deg: float
    cu_flag: bool
    od_risk: bool
    quality_score: float


class ForecastGrid(BaseModel):
    date: str
    model_run: str
    valid_hour_utc: int
    cells: list[ForecastCell]
    soaring_window_start_utc: int | None = None
    soaring_window_end_utc: int | None = None
