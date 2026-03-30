"""Tests for turnpoint database and airspace modules."""

import math

import pytest

from app.services.turnpoints import (
    STERLING_LAT,
    STERLING_LON,
    find_nearest,
    get_control_points,
    get_landable_fields,
    get_turnpoints,
    parse_cup_file,
)
from app.services.airspace import (
    get_airspace_geojson,
    leg_airspace_check,
    point_in_airspace,
)


class TestCupParser:
    def test_parses_all_waypoints(self):
        """Should parse ~460+ waypoints from sterling.cup."""
        tps = parse_cup_file()
        assert len(tps) > 400, f"Only parsed {len(tps)} waypoints, expected 400+"

    def test_has_control_points(self):
        """Should have numbered control points."""
        tps = parse_cup_file()
        control = [tp for tp in tps if tp.is_control_point]
        assert len(control) >= 30, f"Found {len(control)} control points"

    def test_control_points_numbered(self):
        """Control points should have numeric identifiers."""
        for tp in parse_cup_file():
            if tp.is_control_point:
                assert tp.control_number is not None
                assert tp.control_number > 0

    def test_sterling_is_first(self):
        """Sterling (home field) should be the first waypoint."""
        tps = parse_cup_file()
        assert tps[0].name == "Sterling"
        assert tps[0].code == "3B3"

    def test_fitchburg_present(self):
        """Fitchburg should be parsed (was missing in .mrk parser)."""
        tps = parse_cup_file()
        names = [tp.name for tp in tps]
        assert "Fitchburg" in names

    def test_latitude_range(self):
        """All waypoints should be in the NE region (40-46°N)."""
        for tp in parse_cup_file():
            assert 40.0 < tp.lat < 46.0, f"{tp.name} lat {tp.lat} out of range"

    def test_longitude_range(self):
        """All waypoints should be in the NE region (75-69°W)."""
        for tp in parse_cup_file():
            assert -75.0 < tp.lon < -69.0, f"{tp.name} lon {tp.lon} out of range"

    def test_elevation_parsed(self):
        """Waypoints should have elevation data."""
        tps = parse_cup_file()
        with_elev = [tp for tp in tps if tp.elevation_ft > 0]
        assert len(with_elev) > 300, f"Only {len(with_elev)} have elevation"

    def test_runway_info_parsed(self):
        """Many waypoints should have runway information."""
        tps = parse_cup_file()
        with_runway = [tp for tp in tps if tp.runway_length_ft is not None]
        assert len(with_runway) > 100, f"Only {len(with_runway)} have runway info"

    def test_landable_fields(self):
        """Should have a reasonable number of landable fields."""
        landable = get_landable_fields()
        assert len(landable) > 100, f"Only {len(landable)} landable fields"

    def test_paved_airports(self):
        """Should have paved airports (style=5)."""
        tps = parse_cup_file()
        paved = [tp for tp in tps if tp.landability == "paved"]
        assert len(paved) > 50, f"Only {len(paved)} paved"

    def test_distance_computed(self):
        """distance_nm should be computed from lat/lon."""
        tps = parse_cup_file()
        sterling = tps[0]
        assert sterling.distance_nm < 1.0, "Sterling should be ~0 nm from itself"
        # Fitchburg is ~9 nm from Sterling
        fitch = next(tp for tp in tps if tp.name == "Fitchburg")
        assert 7 < fitch.distance_nm < 12

    def test_distance_km_conversion(self):
        tps = parse_cup_file()
        tp = tps[1]
        assert abs(tp.distance_km - tp.distance_nm * 1.852) < 0.01

    def test_frequency_parsed(self):
        """Some waypoints should have radio frequencies."""
        tps = parse_cup_file()
        with_freq = [tp for tp in tps if tp.frequency]
        assert len(with_freq) > 50


class TestAirspace:
    def test_boston_class_b_center(self):
        """Point at BOS at low altitude should be in Class B."""
        violations = point_in_airspace(42.3656, -71.0096, 3000)
        class_b = [v for v in violations if v.airspace_class == "B"]
        assert len(class_b) > 0, "Should be inside BOS Class B"

    def test_sterling_clear_of_class_b(self):
        """Sterling at typical soaring altitude should be outside Class B."""
        violations = point_in_airspace(STERLING_LAT, STERLING_LON, 5000)
        class_b = [v for v in violations if v.airspace_class == "B"]
        assert len(class_b) == 0, "Sterling should be outside BOS Class B"

    def test_leg_through_boston(self):
        """A leg passing through Boston should trigger Class B."""
        violations = leg_airspace_check(
            STERLING_LAT, STERLING_LON,
            41.95, -70.73,
            cruise_altitude_ft=5000,
        )
        class_b = [v for v in violations if v.airspace_class == "B"]
        assert len(class_b) > 0, "Sterling→Plymouth should cross BOS Class B"

    def test_leg_west_clear(self):
        """A leg going west from Sterling should avoid major airspace."""
        violations = leg_airspace_check(
            STERLING_LAT, STERLING_LON,
            42.32, -73.18,
            cruise_altitude_ft=5000,
        )
        class_b = [v for v in violations if v.airspace_class == "B"]
        assert len(class_b) == 0, "Sterling→Pittsfield should be clear of Class B"

    def test_airspace_geojson(self):
        """GeoJSON export should produce valid structure."""
        geojson = get_airspace_geojson()
        assert geojson["type"] == "FeatureCollection"
        assert len(geojson["features"]) > 0
        for feature in geojson["features"]:
            assert "geometry" in feature
            assert "properties" in feature
            assert feature["geometry"]["type"] == "Polygon"
