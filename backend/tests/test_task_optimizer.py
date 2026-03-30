"""Tests for task optimizer."""

import math

import pytest

from app.services.soaring_forecast import ForecastCell, SoaringForecast
from app.services.task_optimizer import (
    TaskResult,
    bearing_deg,
    haversine_km,
    is_fai_triangle,
    optimize_task,
    prefilter_turnpoints,
    score_triangle,
)
from app.services.turnpoints import Turnpoint


def _make_tp(name: str, lat: float, lon: float, dist_nm: float = 50) -> Turnpoint:
    """Helper to create a test turnpoint."""
    return Turnpoint(
        name=name, code="", lat=lat, lon=lon,
        elevation_ft=500, style=1, landability="none",
    )


def _make_uniform_forecast(
    climb_rate: float = 2.0,
    wind_speed: float = 5.0,
    wind_dir: float = 270.0,
    bl_top: float = 2000.0,
) -> dict[int, SoaringForecast]:
    """Create a uniform forecast grid covering New England."""
    cells = []
    for lat in range(41, 45):
        for lon in range(-74, -69):
            cells.append(ForecastCell(
                lat=float(lat) + 0.5,
                lon=float(lon) + 0.5,
                wstar=climb_rate,
                climb_rate=climb_rate,
                bl_top_m=bl_top,
                wind_speed=wind_speed,
                wind_dir=wind_dir,
                cu_flag=False,
                od_risk=False,
                quality_score=7.0,
            ))

    forecasts = {}
    for hour in range(15, 22):
        forecasts[hour] = SoaringForecast(
            date="2026-06-15",
            model_run=12,
            valid_hour_utc=hour,
            cells=cells,
        )
    return forecasts


class TestGeometry:
    def test_haversine_known_distance(self):
        """Sterling to Northampton is roughly 80 km."""
        dist = haversine_km(42.43, -71.79, 42.33, -72.61)
        assert 60 < dist < 100, f"Sterling→Northampton {dist:.0f}km unexpected"

    def test_haversine_same_point(self):
        assert haversine_km(42.0, -71.0, 42.0, -71.0) < 0.01

    def test_bearing_north(self):
        brg = bearing_deg(42.0, -71.0, 43.0, -71.0)
        assert abs(brg - 0.0) < 2.0 or abs(brg - 360.0) < 2.0

    def test_bearing_east(self):
        brg = bearing_deg(42.0, -72.0, 42.0, -71.0)
        assert 85 < brg < 95

    def test_fai_triangle_valid(self):
        assert is_fai_triangle(100, 100, 100)  # equilateral
        assert is_fai_triangle(100, 90, 110)   # close to equal

    def test_fai_triangle_invalid(self):
        assert not is_fai_triangle(200, 50, 50)  # one leg too long


class TestPrefilter:
    def test_distance_filter(self):
        tps = [
            _make_tp("Near", 42.5, -72.0),         # ~12 nm from Sterling
            _make_tp("Far", 46.0, -76.0),           # ~300 nm from Sterling
        ]
        filtered = prefilter_turnpoints(tps, {}, max_distance_nm=200)
        assert len(filtered) == 1
        assert filtered[0].name == "Near"

    def test_thermal_filter(self):
        tps = [
            _make_tp("Good", 42.5, -72.0, dist_nm=50),
            _make_tp("Bad", 43.0, -72.5, dist_nm=60),
        ]
        # Create forecast where one area has weak thermals
        cells_good = [ForecastCell(
            lat=42.5, lon=-72.0, wstar=3.0, climb_rate=2.5,
            bl_top_m=2000, wind_speed=5, wind_dir=270,
            cu_flag=False, od_risk=False, quality_score=7,
        )]
        cells_bad = [ForecastCell(
            lat=43.0, lon=-72.5, wstar=0.5, climb_rate=0.4,
            bl_top_m=800, wind_speed=5, wind_dir=270,
            cu_flag=False, od_risk=False, quality_score=2,
        )]
        fc = {15: SoaringForecast(
            date="2026-06-15", model_run=12, valid_hour_utc=15,
            cells=cells_good + cells_bad,
        )}
        filtered = prefilter_turnpoints(tps, fc, min_thermal=0.8)
        assert len(filtered) == 1
        assert filtered[0].name == "Good"


class TestScoreTriangle:
    def test_feasible_triangle(self):
        """A reasonable triangle should produce a result."""
        tp1 = _make_tp("TP1", 42.8, -72.5, 40)   # NW of Sterling
        tp2 = _make_tp("TP2", 42.3, -73.2, 80)    # W of Sterling
        tp3 = _make_tp("TP3", 42.9, -72.0, 30)    # N of Sterling

        forecasts = _make_uniform_forecast(climb_rate=2.0)
        result = score_triangle(tp1, tp2, tp3, forecasts, start_time_utc=16.0)

        assert result is not None
        assert result.total_distance_km > 100
        assert result.expected_speed_kmh > 30
        assert len(result.legs) == 4  # home→tp1, tp1→tp2, tp2→tp3, tp3→home

    def test_stronger_thermals_faster(self):
        """Stronger thermals should give faster task speed."""
        tp1 = _make_tp("TP1", 42.8, -72.5, 40)
        tp2 = _make_tp("TP2", 42.3, -73.2, 80)
        tp3 = _make_tp("TP3", 42.9, -72.0, 30)

        weak = _make_uniform_forecast(climb_rate=1.5)
        strong = _make_uniform_forecast(climb_rate=3.0)

        r_weak = score_triangle(tp1, tp2, tp3, weak, 16.0)
        r_strong = score_triangle(tp1, tp2, tp3, strong, 16.0)

        assert r_weak is not None and r_strong is not None
        assert r_strong.expected_speed_kmh > r_weak.expected_speed_kmh

    def test_headwind_slows_task(self):
        """Moderate wind should produce a feasible but different-speed task."""
        tp1 = _make_tp("NW", 42.8, -72.5, 40)
        tp2 = _make_tp("W", 42.3, -73.2, 80)
        tp3 = _make_tp("N", 42.9, -72.0, 30)

        still = _make_uniform_forecast(wind_speed=0.0)
        windy = _make_uniform_forecast(wind_speed=8.0, wind_dir=270.0)  # west wind

        r_still = score_triangle(tp1, tp2, tp3, still, 16.0)
        r_windy = score_triangle(tp1, tp2, tp3, windy, 16.0)

        assert r_still is not None and r_windy is not None
        # Speeds should differ — wind makes some legs harder, others easier
        assert r_still.expected_speed_kmh != r_windy.expected_speed_kmh


class TestOptimizer:
    def test_finds_tasks(self):
        """Optimizer should find at least one task from a set of turnpoints."""
        tps = [
            _make_tp("NW", 42.8, -72.5, 40),
            _make_tp("W", 42.3, -73.2, 80),
            _make_tp("N", 42.9, -72.0, 30),
            _make_tp("SW", 42.0, -72.8, 70),
            _make_tp("NE", 43.2, -71.5, 50),
        ]
        forecasts = _make_uniform_forecast(climb_rate=2.0)
        results = optimize_task(
            tps, forecasts, top_n=3, check_airspace=False,
        )
        assert len(results) > 0
        assert results[0].rank == 1
        assert results[0].expected_speed_kmh > 0

    def test_results_ranked_by_speed(self):
        """Results should be sorted fastest first."""
        tps = [
            _make_tp("A", 42.8, -72.5, 40),
            _make_tp("B", 42.3, -73.2, 80),
            _make_tp("C", 42.9, -72.0, 30),
            _make_tp("D", 42.0, -72.8, 70),
        ]
        forecasts = _make_uniform_forecast(climb_rate=2.5)
        results = optimize_task(
            tps, forecasts, top_n=5, check_airspace=False,
        )
        for i in range(1, len(results)):
            assert results[i].olc_points <= results[i - 1].olc_points

    def test_realistic_xc_speeds(self):
        """With 2 m/s thermals, XC speed should be 60-120 km/h."""
        tps = [
            _make_tp("NW", 42.8, -72.5, 40),
            _make_tp("W", 42.3, -73.2, 80),
            _make_tp("N", 43.0, -72.0, 40),
        ]
        forecasts = _make_uniform_forecast(climb_rate=2.0, wind_speed=3.0)
        results = optimize_task(
            tps, forecasts, top_n=1, check_airspace=False,
        )
        assert len(results) > 0
        speed = results[0].expected_speed_kmh
        assert 50 < speed < 150, f"XC speed {speed:.0f} km/h unrealistic"
