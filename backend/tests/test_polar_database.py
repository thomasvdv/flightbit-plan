"""Tests for the multi-glider polar database."""

import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.polar_database import (
    POLAR_DATABASE,
    GliderPolar,
    fit_polar_coefficients,
    get_glider,
    list_gliders,
    polar_best_ld,
    polar_circling_sink,
    polar_min_sink,
    polar_sink_rate,
    resolve_aircraft_name,
)

client = TestClient(app)

REQUIRED_GLIDERS = [
    "asg-29", "ls-4", "ls-8", "discus", "discus-2", "asw-27", "asw-28",
    "ask-21", "grob-103", "1-26", "dg-303", "dg-500", "dg-808", "cirrus",
    "std-cirrus", "ventus", "duo-discus", "ash-26",
]


# -----------------------------------------------------------------------
# Database completeness
# -----------------------------------------------------------------------

class TestDatabaseCompleteness:
    def test_all_required_gliders_present(self):
        for gid in REQUIRED_GLIDERS:
            assert gid in POLAR_DATABASE, f"Missing glider: {gid}"

    def test_at_least_18_gliders(self):
        assert len(POLAR_DATABASE) >= 18

    def test_valid_coefficients(self):
        """Every glider must have a > 0, b < 0, c > 0 for a valid sink-rate parabola."""
        for gid, g in POLAR_DATABASE.items():
            assert g.a > 0, f"{gid}: a must be positive (got {g.a})"
            assert g.b < 0, f"{gid}: b must be negative (got {g.b})"
            assert g.c > 0, f"{gid}: c must be positive (got {g.c})"

    def test_valid_mass_range(self):
        for gid, g in POLAR_DATABASE.items():
            assert g.min_mass_kg > 0, f"{gid}: min_mass must be positive"
            assert g.min_mass_kg < g.reference_mass_kg, f"{gid}: min < ref mass"
            assert g.reference_mass_kg <= g.max_mass_kg, f"{gid}: ref <= max mass"


# -----------------------------------------------------------------------
# Known specification validation
# -----------------------------------------------------------------------

class TestKnownSpecs:
    def test_asg29_best_ld(self):
        ld, _, _ = polar_best_ld(get_glider("asg-29"))
        assert 48.0 <= ld <= 55.0, f"ASG-29 L/D {ld} outside expected range"

    def test_ls8_best_ld(self):
        ld, _, _ = polar_best_ld(get_glider("ls-8"))
        assert 38.0 <= ld <= 46.0, f"LS-8 L/D {ld} outside expected range"

    def test_ask21_best_ld(self):
        ld, _, _ = polar_best_ld(get_glider("ask-21"))
        assert 30.0 <= ld <= 38.0, f"ASK-21 L/D {ld} outside expected range"

    def test_1_26_best_ld(self):
        ld, _, _ = polar_best_ld(get_glider("1-26"))
        assert 18.0 <= ld <= 26.0, f"1-26 L/D {ld} outside expected range"

    def test_all_min_sink_physically_reasonable(self):
        for gid, g in POLAR_DATABASE.items():
            sink, _ = polar_min_sink(g)
            assert 0.3 <= sink <= 1.5, f"{gid}: min sink {sink:.2f} m/s outside range"

    def test_heavier_gliders_fly_faster(self):
        """At higher mass, best-L/D speed should increase."""
        g = get_glider("ls-8")
        _, speed_light, _ = polar_best_ld(g, mass_kg=280)
        _, speed_heavy, _ = polar_best_ld(g, mass_kg=500)
        assert speed_heavy > speed_light


# -----------------------------------------------------------------------
# Coefficient fitting
# -----------------------------------------------------------------------

class TestFitPolarCoefficients:
    def test_round_trip(self):
        """Fit from 3 points, evaluate at those points, get original sinks."""
        v1, s1 = 100.0, 0.65
        v2, s2 = 150.0, 1.20
        v3, s3 = 200.0, 2.50
        a, b, c = fit_polar_coefficients(v1, s1, v2, s2, v3, s3)

        assert abs(a * v1**2 + b * v1 + c - s1) < 1e-10
        assert abs(a * v2**2 + b * v2 + c - s2) < 1e-10
        assert abs(a * v3**2 + b * v3 + c - s3) < 1e-10

    def test_known_quadratic(self):
        """Fit from a known quadratic and verify coefficients."""
        # sink = 0.0001 * V^2 - 0.015 * V + 1.0
        a_true, b_true, c_true = 0.0001, -0.015, 1.0
        v1, v2, v3 = 80.0, 120.0, 200.0
        s1 = a_true * v1**2 + b_true * v1 + c_true
        s2 = a_true * v2**2 + b_true * v2 + c_true
        s3 = a_true * v3**2 + b_true * v3 + c_true

        a, b, c = fit_polar_coefficients(v1, s1, v2, s2, v3, s3)
        assert abs(a - a_true) < 1e-12
        assert abs(b - b_true) < 1e-12
        assert abs(c - c_true) < 1e-12


# -----------------------------------------------------------------------
# Generic performance functions
# -----------------------------------------------------------------------

class TestPerformanceFunctions:
    def test_sink_rate_positive_for_all_gliders(self):
        """Sink rate is positive at reasonable cruise speeds."""
        for gid, g in POLAR_DATABASE.items():
            for v_ms in [20.0, 30.0, 40.0, 50.0]:
                sink = polar_sink_rate(g, v_ms)
                assert sink > 0, f"{gid} at {v_ms} m/s: sink={sink}"

    def test_asg29_cross_validation(self):
        """ASG-29 results must match the existing glider_performance module."""
        from app.services.glider_performance import best_ld, min_sink

        g = get_glider("asg-29")

        # Best L/D at reference mass
        ld_new, speed_new, sink_new = polar_best_ld(g)
        ld_old, speed_old, sink_old = best_ld()

        assert abs(ld_new - ld_old) < 0.5, f"L/D mismatch: {ld_new} vs {ld_old}"
        assert abs(speed_new - speed_old) < 0.5, f"Speed mismatch: {speed_new} vs {speed_old}"
        assert abs(sink_new - sink_old) < 0.05, f"Sink mismatch: {sink_new} vs {sink_old}"

        # Min sink at reference mass
        ms_new, _ = polar_min_sink(g)
        ms_old, _ = min_sink()
        assert abs(ms_new - ms_old) < 0.05, f"Min sink mismatch: {ms_new} vs {ms_old}"

    def test_mass_scaling_speed(self):
        """Heavier mass increases best-L/D speed by sqrt(mass_ratio)."""
        g = get_glider("discus")
        _, speed_ref, _ = polar_best_ld(g)
        _, speed_heavy, _ = polar_best_ld(g, mass_kg=g.reference_mass_kg * 1.5)

        expected_ratio = math.sqrt(1.5)
        actual_ratio = speed_heavy / speed_ref
        assert abs(actual_ratio - expected_ratio) < 0.01

    def test_circling_sink_exceeds_min_sink(self):
        for gid, g in POLAR_DATABASE.items():
            ms, _ = polar_min_sink(g)
            cs = polar_circling_sink(g, 45.0)
            assert cs > ms, f"{gid}: circling sink {cs:.2f} should exceed min sink {ms:.2f}"

    def test_steeper_bank_higher_sink(self):
        for gid, g in POLAR_DATABASE.items():
            cs30 = polar_circling_sink(g, 30.0)
            cs45 = polar_circling_sink(g, 45.0)
            cs60 = polar_circling_sink(g, 60.0)
            assert cs45 > cs30, f"{gid}: 45° sink should exceed 30°"
            assert cs60 > cs45, f"{gid}: 60° sink should exceed 45°"


# -----------------------------------------------------------------------
# Normalization use case
# -----------------------------------------------------------------------

class TestNormalization:
    def test_airmass_velocity_reasonable(self):
        """For a 3kt achieved climb, airmass velocity should be higher (accounts for circling sink)."""
        climb_rate_ms = 3.0 * 0.514444  # 3 kt to m/s
        for gid, g in POLAR_DATABASE.items():
            cs = polar_circling_sink(g, 45.0)
            airmass = climb_rate_ms + cs
            assert airmass > climb_rate_ms, f"{gid}: airmass should exceed climb rate"
            assert airmass < 5.0, f"{gid}: airmass {airmass:.2f} unreasonably high"

    def test_two_seat_higher_circling_sink_than_standard(self):
        """Two-seat gliders generally have higher circling sink than standard class."""
        ask21_cs = polar_circling_sink(get_glider("ask-21"), 45.0)
        ls8_cs = polar_circling_sink(get_glider("ls-8"), 45.0)
        assert ask21_cs > ls8_cs


# -----------------------------------------------------------------------
# WeGlide name resolver
# -----------------------------------------------------------------------

class TestNameResolver:
    def test_exact_id_match(self):
        assert resolve_aircraft_name("ls-8") is not None
        assert resolve_aircraft_name("ls-8").id == "ls-8"

    def test_case_insensitive(self):
        assert resolve_aircraft_name("ASG-29").id == "asg-29"
        assert resolve_aircraft_name("LS-4").id == "ls-4"

    def test_alias_variants(self):
        assert resolve_aircraft_name("ASK-21 Mi").id == "ask-21"
        assert resolve_aircraft_name("Discus 2a").id == "discus-2"
        assert resolve_aircraft_name("LS4-a").id == "ls-4"
        assert resolve_aircraft_name("DG-303 Elan").id == "dg-303"

    def test_dg505_maps_to_dg500(self):
        result = resolve_aircraft_name("DG-505")
        assert result is not None
        assert result.id == "dg-500"

    def test_no_match_returns_none(self):
        assert resolve_aircraft_name("Boeing 737") is None
        assert resolve_aircraft_name("") is None

    def test_prefix_match(self):
        """Variant suffixes beyond known aliases should still match base model."""
        result = resolve_aircraft_name("Ventus 2cxa Turbo")
        assert result is not None
        assert result.id == "ventus"

    def test_schweizer_126(self):
        assert resolve_aircraft_name("Schweizer 1-26E").id == "1-26"
        assert resolve_aircraft_name("SGS 1-26").id == "1-26"


# -----------------------------------------------------------------------
# Lookup functions
# -----------------------------------------------------------------------

class TestLookup:
    def test_get_glider_found(self):
        g = get_glider("ls-4")
        assert g.name == "LS-4"

    def test_get_glider_not_found(self):
        with pytest.raises(KeyError):
            get_glider("nonexistent")

    def test_list_gliders_sorted(self):
        gliders = list_gliders()
        names = [g.name for g in gliders]
        assert names == sorted(names)


# -----------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------

class TestAPI:
    def test_list_gliders(self):
        resp = client.get("/api/gliders")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 18
        assert len(data["gliders"]) == 18
        # Check required fields on first glider
        g = data["gliders"][0]
        assert "id" in g
        assert "best_ld" in g
        assert "min_sink_kt" in g

    def test_get_polar(self):
        resp = client.get("/api/gliders/ls-8/polar")
        assert resp.status_code == 200
        data = resp.json()
        assert data["glider"]["id"] == "ls-8"
        assert len(data["polar_points"]) > 10
        assert "best_ld" in data
        assert "circling_sink" in data
        assert "bank_45_deg" in data["circling_sink"]

    def test_get_polar_with_mass_override(self):
        resp_ref = client.get("/api/gliders/ls-8/polar")
        resp_heavy = client.get("/api/gliders/ls-8/polar?mass_kg=500")
        assert resp_ref.status_code == 200
        assert resp_heavy.status_code == 200
        # Heavier mass → higher best-L/D speed
        assert resp_heavy.json()["best_ld"]["speed_kt"] > resp_ref.json()["best_ld"]["speed_kt"]

    def test_get_polar_not_found(self):
        resp = client.get("/api/gliders/nonexistent/polar")
        assert resp.status_code == 404
