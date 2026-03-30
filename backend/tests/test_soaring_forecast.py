"""Tests for soaring forecast engine."""

import numpy as np
import pytest
import xarray as xr

from app.services.soaring_forecast import (
    compute_lapse_rate,
    compute_quality_score,
    compute_wind_at_working_altitude,
    compute_wstar,
    deaccumulate_shtfl,
)


class TestWstar:
    def test_positive_for_normal_conditions(self):
        """Typical summer conditions should give positive W*."""
        shtfl = np.array([200.0])
        zi = np.array([1500.0])
        t = np.array([300.0])
        wstar = compute_wstar(shtfl, zi, t)
        assert wstar[0] > 0

    def test_known_case(self):
        """SHTFL=200 W/m², zi=1500m, T=300K → W* ≈ 2.0-2.5 m/s."""
        shtfl = np.array([200.0])
        zi = np.array([1500.0])
        t = np.array([300.0])
        wstar = compute_wstar(shtfl, zi, t)
        assert 1.5 < wstar[0] < 3.0, f"W*={wstar[0]:.2f} outside expected range"

    def test_higher_zi_means_stronger(self):
        """Higher BL → stronger W*."""
        shtfl = np.array([200.0, 200.0])
        t = np.array([300.0, 300.0])
        zi = np.array([1000.0, 2000.0])
        wstar = compute_wstar(shtfl, zi, t)
        assert wstar[1] > wstar[0]

    def test_higher_heat_flux_means_stronger(self):
        shtfl = np.array([100.0, 300.0])
        zi = np.array([1500.0, 1500.0])
        t = np.array([300.0, 300.0])
        wstar = compute_wstar(shtfl, zi, t)
        assert wstar[1] > wstar[0]

    def test_zero_bl_gives_zero(self):
        wstar = compute_wstar(np.array([200.0]), np.array([0.0]), np.array([300.0]))
        assert wstar[0] == 0.0

    def test_zero_heat_flux_gives_zero(self):
        wstar = compute_wstar(np.array([0.0]), np.array([1500.0]), np.array([300.0]))
        assert wstar[0] == 0.0

    def test_negative_heat_flux_gives_zero(self):
        """Negative SHTFL (surface cooling) should produce zero W*."""
        wstar = compute_wstar(np.array([-100.0]), np.array([1500.0]), np.array([300.0]))
        assert wstar[0] == 0.0


class TestLapseRate:
    def test_standard_atmosphere(self):
        """Standard atmosphere lapse rate ~6.5°C/km."""
        t_850 = np.array([285.0])  # ~12°C at 850 mb
        t_700 = np.array([275.0])  # ~2°C at 700 mb
        hgt_850 = np.array([1500.0])
        hgt_700 = np.array([3000.0])
        lr = compute_lapse_rate(t_850, t_700, hgt_850, hgt_700)
        assert 5.0 < lr[0] < 8.0, f"Lapse rate {lr[0]:.1f}°C/km unexpected"

    def test_unstable_lapse_rate(self):
        """Steep lapse rate > 8°C/km is good for thermals."""
        t_850 = np.array([290.0])
        t_700 = np.array([275.0])  # 15K difference over ~1500m
        hgt_850 = np.array([1500.0])
        hgt_700 = np.array([3000.0])
        lr = compute_lapse_rate(t_850, t_700, hgt_850, hgt_700)
        assert lr[0] > 8.0


class TestWorkingAltitudeWind:
    def test_pure_west_wind(self):
        """Pure west wind should give ~270° direction."""
        u = np.array([[10.0]])  # west-to-east component
        v = np.array([[0.0]])
        hgt_850 = np.array([[1500.0]])
        hgt_700 = np.array([[3000.0]])
        bl = np.array([[1000.0]])

        speed, direction = compute_wind_at_working_altitude(
            u, v, u, v, hgt_850, hgt_700, bl
        )
        assert abs(speed[0, 0] - 10.0) < 1.0
        assert abs(direction[0, 0] - 270.0) < 10.0 or abs(direction[0, 0] - 270.0) > 350.0

    def test_wind_speed_positive(self):
        speed, _ = compute_wind_at_working_altitude(
            np.array([[5.0]]), np.array([[5.0]]),
            np.array([[10.0]]), np.array([[10.0]]),
            np.array([[1500.0]]), np.array([[3000.0]]),
            np.array([[1500.0]]),
        )
        assert speed[0, 0] > 0


class TestQualityScore:
    def test_range_0_to_10(self):
        """Score should always be in [0, 10]."""
        wstar = np.array([0.0, 2.0, 5.0])
        bl = np.array([300.0, 1500.0, 3000.0])
        lr = np.array([5.0, 7.5, 10.0])
        cape = np.array([0.0, 500.0, 2000.0])
        rh = np.array([30.0, 60.0, 80.0])

        score = compute_quality_score(wstar, bl, lr, cape, rh)
        assert np.all(score >= 0.0)
        assert np.all(score <= 10.0)

    def test_zero_wstar_low_score(self):
        score = compute_quality_score(
            np.array([0.0]), np.array([500.0]),
            np.array([6.0]), np.array([0.0]), np.array([30.0]),
        )
        assert score[0] < 1.0

    def test_good_day_high_score(self):
        """Strong thermals, high BL, steep lapse rate → high score."""
        score = compute_quality_score(
            np.array([3.5]),    # strong W*
            np.array([2500.0]), # high BL
            np.array([9.0]),    # steep lapse rate
            np.array([800.0]),  # moderate CAPE
            np.array([75.0]),   # Cu likely
        )
        assert score[0] > 7.0, f"Good day score {score[0]:.1f} too low"


def _make_sfc_dataset(shtfl_value: float) -> xr.Dataset:
    """Create a minimal surface dataset with a single SHTFL value."""
    ds = xr.Dataset({"shtfl": (["y", "x"], np.array([[shtfl_value]]))})
    ds["shtfl"].attrs["stepType"] = "avg"  # period-average, needs de-accumulation
    return ds


class TestDeaccumulateShtfl:
    def test_basic_deaccumulation(self):
        """Period-averages should be converted to hourly values.

        Example: fxx=3 avg=100, fxx=4 avg=125
        Total at fxx=3: 100*3 = 300
        Total at fxx=4: 125*4 = 500
        Hourly at fxx=4: 500 - 300 = 200
        """
        raw_data = {
            3: {"sfc": _make_sfc_dataset(100.0), "prs": xr.Dataset()},
            4: {"sfc": _make_sfc_dataset(125.0), "prs": xr.Dataset()},
            5: {"sfc": _make_sfc_dataset(140.0), "prs": xr.Dataset()},
        }
        deaccumulate_shtfl(raw_data)

        # fxx=3: first hour, unchanged
        assert raw_data[3]["sfc"]["shtfl"].values[0, 0] == 100.0
        # fxx=4: 125*4 - 100*3 = 200
        assert abs(raw_data[4]["sfc"]["shtfl"].values[0, 0] - 200.0) < 0.01
        # fxx=5: 140*5 - 125*4 = 200
        assert abs(raw_data[5]["sfc"]["shtfl"].values[0, 0] - 200.0) < 0.01

    def test_negative_clamped_to_zero(self):
        """De-accumulated values should never go negative."""
        raw_data = {
            3: {"sfc": _make_sfc_dataset(100.0), "prs": xr.Dataset()},
            4: {"sfc": _make_sfc_dataset(50.0), "prs": xr.Dataset()},  # avg drops
        }
        deaccumulate_shtfl(raw_data)

        # fxx=4: 50*4 - 100*3 = -100 → clamped to 0
        assert raw_data[4]["sfc"]["shtfl"].values[0, 0] == 0.0

    def test_single_hour_unchanged(self):
        """With only one forecast hour, nothing to de-accumulate."""
        raw_data = {
            5: {"sfc": _make_sfc_dataset(200.0), "prs": xr.Dataset()},
        }
        deaccumulate_shtfl(raw_data)
        assert raw_data[5]["sfc"]["shtfl"].values[0, 0] == 200.0

    def test_missing_variable_graceful(self):
        """If SHTFL variable not found, data should be unchanged."""
        ds = xr.Dataset({"temperature": (["y", "x"], np.array([[300.0]]))})
        raw_data = {
            3: {"sfc": ds, "prs": xr.Dataset()},
            4: {"sfc": ds.copy(), "prs": xr.Dataset()},
        }
        deaccumulate_shtfl(raw_data)
        assert raw_data[3]["sfc"]["temperature"].values[0, 0] == 300.0
