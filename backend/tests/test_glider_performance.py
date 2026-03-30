"""Tests for ASG-29 glider performance module."""

import math

import numpy as np
import pytest

from app.services.glider_performance import (
    FlapSetting,
    KT_TO_MS,
    MS_TO_KT,
    MS_TO_KMH,
    KMH_TO_MS,
    REFERENCE_MASS_KG,
    best_ld,
    circling_sink,
    final_glide_altitude,
    mccready_speed,
    min_sink,
    optimal_flap,
    sink_rate,
    sink_rate_array,
)


class TestPolarCurve:
    """Validate the ASG-29 polar against known performance data."""

    def test_best_ld_neutral_flap(self):
        """Best L/D should be ~51:1 at reference mass, neutral flap."""
        ld, speed, sink = best_ld()
        assert 48.0 < ld < 54.0, f"Best L/D {ld:.1f} outside expected range"
        # Best L/D speed ~105-115 km/h → ~57-62 kt
        speed_kmh = speed * MS_TO_KMH
        assert 100 < speed_kmh < 120, f"Best L/D speed {speed_kmh:.0f} km/h outside range"

    def test_min_sink_neutral_flap(self):
        """Min sink should be ~0.50-0.55 m/s at reference mass, neutral flap."""
        ms, speed = min_sink()
        assert 0.45 < ms < 0.60, f"Min sink {ms:.3f} m/s outside expected range"
        # Min sink speed ~75-85 km/h
        speed_kmh = speed * MS_TO_KMH
        assert 70 < speed_kmh < 90, f"Min sink speed {speed_kmh:.0f} km/h outside range"

    def test_sink_increases_at_high_speed(self):
        """Sink rate should increase significantly at high speed."""
        v_low = 100 * KMH_TO_MS   # 100 km/h
        v_high = 200 * KMH_TO_MS  # 200 km/h
        s_low = sink_rate(v_low)
        s_high = sink_rate(v_high)
        assert s_high > s_low * 2, "Sink at 200 km/h should be much higher than at 100"

    def test_sink_positive(self):
        """Sink rate should always be positive (descending) in the normal speed range."""
        for v_kmh in range(70, 250, 10):
            s = sink_rate(v_kmh * KMH_TO_MS)
            assert s > 0, f"Negative sink at {v_kmh} km/h: {s}"

    def test_sink_rate_array_matches_scalar(self):
        """Vectorized version should match scalar version."""
        speeds = np.array([80, 100, 120, 150, 200]) * KMH_TO_MS
        array_result = sink_rate_array(speeds)
        scalar_result = np.array([sink_rate(v) for v in speeds])
        np.testing.assert_allclose(array_result, scalar_result, rtol=1e-10)


class TestWingLoading:
    """Test mass/ballast adjustments to the polar."""

    def test_heavier_means_faster_best_ld_speed(self):
        """With water ballast, best L/D speed increases but ratio stays ~same."""
        ld_dry, speed_dry, _ = best_ld(wing_loading_kg=400)
        ld_wet, speed_wet, _ = best_ld(wing_loading_kg=600)
        assert speed_wet > speed_dry, "Heavier glider should fly faster"
        # L/D ratio should be very similar (same airframe)
        assert abs(ld_wet - ld_dry) < 2.0, "L/D shouldn't change much with ballast"

    def test_heavier_means_higher_min_sink(self):
        """Heavier glider has higher min sink rate."""
        ms_light, _ = min_sink(wing_loading_kg=400)
        ms_heavy, _ = min_sink(wing_loading_kg=600)
        assert ms_heavy > ms_light

    def test_sqrt_scaling(self):
        """Speed and sink should scale by sqrt(mass_ratio)."""
        _, speed_ref, sink_ref = best_ld(REFERENCE_MASS_KG)
        mass2 = 600.0
        _, speed2, sink2 = best_ld(mass2)
        expected_ratio = math.sqrt(mass2 / REFERENCE_MASS_KG)
        assert abs(speed2 / speed_ref - expected_ratio) < 0.01
        assert abs(sink2 / sink_ref - expected_ratio) < 0.01


class TestFlapSettings:
    """Test flap position effects on performance."""

    def test_positive_flap_lower_min_sink(self):
        """Positive flap should give lower min sink (better for thermaling)."""
        ms_pos, _ = min_sink(flap=FlapSetting.PLUS_2)
        ms_neg, _ = min_sink(flap=FlapSetting.MINUS_2)
        assert ms_pos < ms_neg, "Positive flap should have lower min sink"

    def test_negative_flap_better_at_high_speed(self):
        """Negative flap should give less sink at high speed."""
        v_fast = 180 * KMH_TO_MS
        s_pos = sink_rate(v_fast, flap=FlapSetting.PLUS_2)
        s_neg = sink_rate(v_fast, flap=FlapSetting.MINUS_2)
        assert s_neg < s_pos, "Negative flap should be better at high speed"

    def test_optimal_flap_varies_with_speed(self):
        """Optimal flap should be positive at low speed, negative at high speed."""
        flap_slow = optimal_flap(80 * KMH_TO_MS)
        flap_fast = optimal_flap(200 * KMH_TO_MS)
        # Positive flaps are better for slow, negative for fast
        pos_values = {FlapSetting.PLUS_2, FlapSetting.PLUS_1}
        neg_values = {FlapSetting.MINUS_1, FlapSetting.MINUS_2}
        assert flap_slow in pos_values, f"Expected positive flap at 80 km/h, got {flap_slow}"
        assert flap_fast in neg_values, f"Expected negative flap at 200 km/h, got {flap_fast}"


class TestMcCready:
    """Test MacCready speed-to-fly calculations."""

    def test_mc_zero_gives_best_ld_speed(self):
        """MC 0 should return approximately best L/D speed (no wind)."""
        v_mc0, xc_mc0 = mccready_speed(mc_ms=0.001)  # tiny MC to avoid division issues
        _, v_best_ld, _ = best_ld()
        # Should be close to best L/D speed
        assert abs(v_mc0 - v_best_ld) / v_best_ld < 0.05, (
            f"MC~0 speed {v_mc0:.1f} m/s far from best L/D speed {v_best_ld:.1f} m/s"
        )

    def test_higher_mc_means_faster(self):
        """Higher MC setting → faster optimal cruise speed."""
        v1, _ = mccready_speed(mc_ms=1.0)
        v2, _ = mccready_speed(mc_ms=2.0)
        v3, _ = mccready_speed(mc_ms=3.0)
        assert v3 > v2 > v1, "Higher MC should mean faster cruise"

    def test_higher_mc_means_higher_xc_speed(self):
        """Higher MC → higher cross-country speed."""
        _, xc1 = mccready_speed(mc_ms=1.0)
        _, xc2 = mccready_speed(mc_ms=2.0)
        _, xc3 = mccready_speed(mc_ms=3.0)
        assert xc3 > xc2 > xc1, "Higher MC should mean higher XC speed"

    def test_headwind_reduces_xc_speed(self):
        """Headwind should reduce achieved XC speed."""
        _, xc_still = mccready_speed(mc_ms=2.0, headwind_ms=0.0)
        _, xc_head = mccready_speed(mc_ms=2.0, headwind_ms=5.0)
        assert xc_head < xc_still, "Headwind should reduce XC speed"

    def test_tailwind_increases_xc_speed(self):
        """Tailwind should increase achieved XC speed."""
        _, xc_still = mccready_speed(mc_ms=2.0, headwind_ms=0.0)
        _, xc_tail = mccready_speed(mc_ms=2.0, headwind_ms=-5.0)
        assert xc_tail > xc_still, "Tailwind should increase XC speed"

    def test_headwind_increases_airspeed(self):
        """Flying into a headwind → should fly faster (higher airspeed)."""
        v_still, _ = mccready_speed(mc_ms=2.0, headwind_ms=0.0)
        v_head, _ = mccready_speed(mc_ms=2.0, headwind_ms=10.0)
        assert v_head > v_still, "Should fly faster into headwind"

    def test_reasonable_xc_speeds(self):
        """XC speeds should be in a realistic range for a high-performance glider."""
        # MC 2 m/s (~4 kt) in still air → expect ~90-120 km/h XC
        _, xc = mccready_speed(mc_ms=2.0)
        xc_kmh = xc * MS_TO_KMH
        assert 70 < xc_kmh < 140, f"XC speed {xc_kmh:.0f} km/h unrealistic for MC 2"


class TestCirclingSink:
    """Test circling performance calculations."""

    def test_circling_sink_higher_than_straight(self):
        """Circling sink should exceed straight-flight min sink."""
        ms_straight, _ = min_sink(flap=FlapSetting.PLUS_2)
        ms_circling = circling_sink(bank_angle_deg=45.0, flap=FlapSetting.PLUS_2)
        assert ms_circling > ms_straight, "Circling sink must exceed straight min sink"

    def test_steeper_bank_more_sink(self):
        """Steeper bank angle → more sink."""
        s_30 = circling_sink(bank_angle_deg=30.0)
        s_45 = circling_sink(bank_angle_deg=45.0)
        s_60 = circling_sink(bank_angle_deg=60.0)
        assert s_60 > s_45 > s_30

    def test_typical_circling_sink(self):
        """Typical 45° bank circling sink should be ~0.55-0.85 m/s (idealized)."""
        s = circling_sink(bank_angle_deg=45.0)
        assert 0.50 < s < 0.90, f"Circling sink {s:.2f} m/s outside expected range"


class TestFinalGlide:
    """Test final glide altitude calculations."""

    def test_final_glide_positive(self):
        """Should always need positive altitude for any distance."""
        alt = final_glide_altitude(distance_m=50_000)
        assert alt > 0

    def test_longer_distance_needs_more_altitude(self):
        """More distance → more altitude needed."""
        alt_20k = final_glide_altitude(distance_m=20_000)
        alt_50k = final_glide_altitude(distance_m=50_000)
        assert alt_50k > alt_20k

    def test_headwind_needs_more_altitude(self):
        """Headwind → more altitude needed for same distance."""
        alt_still = final_glide_altitude(distance_m=30_000, headwind_ms=0.0)
        alt_head = final_glide_altitude(distance_m=30_000, headwind_ms=10.0)
        assert alt_head > alt_still

    def test_reasonable_final_glide(self):
        """50 km final glide at ~51:1 → need ~980m + 450m safety ≈ 1430m."""
        alt = final_glide_altitude(distance_m=50_000, headwind_ms=0.0)
        # At best L/D ~51:1, glide alone needs ~980m, plus 300+150 = 450m margin
        assert 1200 < alt < 1700, f"Final glide alt {alt:.0f}m seems wrong for 50km"
