"""ASG-29 speed polar and MacCready speed-to-fly calculations.

The ASG-29 is an 18m flapped sailplane. The speed polar (sink rate vs airspeed)
is modeled as a quadratic: sink(V) = a*V^2 + b*V + c, with separate coefficient
sets for each flap position. Wing loading adjustments shift the polar for water
ballast.

All internal calculations use SI units (m/s, meters). User-facing conversions
to knots and feet are provided as utilities.

Polar data sources:
- Schleicher ASG-29 flight manual / published flight test data
- Validated against: best L/D ~51:1 at ~105 kt, min sink ~0.46 m/s at ~80 km/h
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np


# --- Unit conversions ---

KMH_TO_MS = 1.0 / 3.6
MS_TO_KMH = 3.6
KT_TO_MS = 0.514444
MS_TO_KT = 1.0 / KT_TO_MS
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M


class FlapSetting(str, Enum):
    """ASG-29 flap positions from positive (slow) to negative (fast)."""
    PLUS_2 = "+2"    # thermaling, max lift
    PLUS_1 = "+1"    # slow cruise / weak thermals
    ZERO = "0"       # neutral, best L/D regime
    MINUS_1 = "-1"   # fast cruise
    MINUS_2 = "-2"   # high-speed dash


@dataclass(frozen=True)
class PolarCoefficients:
    """Quadratic polar: sink(V) = a*V^2 + b*V + c.

    V in km/h, sink in m/s (positive = descending).
    """
    a: float
    b: float
    c: float


# ASG-29 polar coefficients per flap setting at reference mass 500 kg.
# Derived from published polar curves, XCSoar polar database, and flight test data.
# Each flap setting shifts the drag curve: positive flaps increase camber for
# lower min-sink speed; negative flaps reduce camber for less drag at high speed.
#
# Neutral flap (ZERO) validated against:
#   - Best L/D ~51:1 at ~110 km/h (59 kt)
#   - Min sink ~0.52 m/s at ~80 km/h (43 kt)
#   - Sink at 200 km/h ~1.8 m/s
POLAR_COEFFICIENTS: dict[FlapSetting, PolarCoefficients] = {
    FlapSetting.PLUS_2:  PolarCoefficients(a=0.0001378, b=-0.02039, c=1.244),
    FlapSetting.PLUS_1:  PolarCoefficients(a=0.0001232, b=-0.01897, c=1.232),
    FlapSetting.ZERO:    PolarCoefficients(a=0.0000908, b=-0.01454, c=1.098),
    FlapSetting.MINUS_1: PolarCoefficients(a=0.0000794, b=-0.01349, c=1.143),
    FlapSetting.MINUS_2: PolarCoefficients(a=0.0000709, b=-0.01276, c=1.198),
}

REFERENCE_MASS_KG = 500.0
MIN_MASS_KG = 360.0   # empty + pilot, no water
MAX_MASS_KG = 600.0   # max takeoff with water ballast


def sink_rate(
    airspeed_ms: float,
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.ZERO,
) -> float:
    """Compute sink rate for the ASG-29.

    Args:
        airspeed_ms: True airspeed in m/s.
        wing_loading_kg: All-up mass in kg (affects polar via sqrt scaling).
        flap: Flap position.

    Returns:
        Sink rate in m/s (positive = descending).
    """
    coeff = POLAR_COEFFICIENTS[flap]
    mass_ratio = wing_loading_kg / REFERENCE_MASS_KG
    k = math.sqrt(mass_ratio)

    # Scale airspeed back to reference-mass equivalent, compute sink, scale back
    v_ref = airspeed_ms * MS_TO_KMH / k
    sink_ref = coeff.a * v_ref**2 + coeff.b * v_ref + coeff.c
    return sink_ref * k


def sink_rate_array(
    airspeed_ms: np.ndarray,
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.ZERO,
) -> np.ndarray:
    """Vectorized sink rate computation for arrays of airspeeds."""
    coeff = POLAR_COEFFICIENTS[flap]
    mass_ratio = wing_loading_kg / REFERENCE_MASS_KG
    k = math.sqrt(mass_ratio)

    v_ref = airspeed_ms * MS_TO_KMH / k
    sink_ref = coeff.a * v_ref**2 + coeff.b * v_ref + coeff.c
    return sink_ref * k


def best_ld(
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.ZERO,
) -> tuple[float, float, float]:
    """Find the best glide ratio and the speed at which it occurs.

    Returns:
        Tuple of (best_ld_ratio, speed_ms, sink_ms).
    """
    coeff = POLAR_COEFFICIENTS[flap]
    mass_ratio = wing_loading_kg / REFERENCE_MASS_KG
    k = math.sqrt(mass_ratio)

    # Best L/D occurs where V/sink is maximized, i.e., d(sink/V)/dV = 0
    # For sink = a*V^2 + b*V + c, the best L/D speed is V = sqrt(c/a)
    v_best_ref = math.sqrt(coeff.c / coeff.a)  # km/h at reference mass
    v_best = v_best_ref * k  # km/h at actual mass

    sink_at_best = coeff.a * v_best_ref**2 + coeff.b * v_best_ref + coeff.c
    sink_at_best *= k

    ld_ratio = (v_best * KMH_TO_MS) / sink_at_best
    return ld_ratio, v_best * KMH_TO_MS, sink_at_best


def min_sink(
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.ZERO,
) -> tuple[float, float]:
    """Find minimum sink rate and the speed at which it occurs.

    Returns:
        Tuple of (min_sink_ms, speed_ms).
    """
    coeff = POLAR_COEFFICIENTS[flap]
    mass_ratio = wing_loading_kg / REFERENCE_MASS_KG
    k = math.sqrt(mass_ratio)

    # Min sink at V = -b/(2a)
    v_min_ref = -coeff.b / (2 * coeff.a)  # km/h at reference mass
    v_min = v_min_ref * k

    sink_min = coeff.a * v_min_ref**2 + coeff.b * v_min_ref + coeff.c
    sink_min *= k

    return sink_min, v_min * KMH_TO_MS


def mccready_speed(
    mc_ms: float,
    headwind_ms: float = 0.0,
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.ZERO,
) -> tuple[float, float]:
    """Compute optimal inter-thermal cruise speed (MacCready theory).

    Given the expected thermal climb rate (MC setting), returns the airspeed
    that maximizes cross-country speed. Accounts for headwind/tailwind.

    For the quadratic polar sink = a*V^2 + b*V + c, the MacCready speed
    (with headwind h) satisfies: d/dV[(sink + MC) / (V - h)] = 0
    which gives: a*V^2 - 2*a*h*V - (c + MC) = 0

    Args:
        mc_ms: MacCready setting in m/s (expected thermal climb rate).
        headwind_ms: Headwind component in m/s (positive = headwind, negative = tailwind).
        wing_loading_kg: All-up mass in kg.
        flap: Flap position.

    Returns:
        Tuple of (optimal_airspeed_ms, achieved_xc_speed_ms).
    """
    coeff = POLAR_COEFFICIENTS[flap]
    mass_ratio = wing_loading_kg / REFERENCE_MASS_KG
    k = math.sqrt(mass_ratio)

    # Work in reference-mass km/h coordinates
    h_ref = headwind_ms * MS_TO_KMH / k

    # a*V^2 - 2*a*h*V - (c + MC/k) = 0
    mc_ref = mc_ms / k  # scale MC to reference mass
    discriminant = (2 * coeff.a * h_ref)**2 + 4 * coeff.a * (coeff.c + mc_ref)
    if discriminant < 0:
        # Fallback: return best L/D speed
        _, v_best, _ = best_ld(wing_loading_kg, flap)
        s = sink_rate(v_best, wing_loading_kg, flap)
        gs = v_best - headwind_ms
        xc = gs * mc_ms / (mc_ms + s) if mc_ms + s > 0 and gs > 0 else 0.0
        return v_best, xc

    v_opt_ref = (2 * coeff.a * h_ref + math.sqrt(discriminant)) / (2 * coeff.a)
    v_opt_ref = max(v_opt_ref, -coeff.b / (2 * coeff.a))  # never slower than min-sink speed

    v_opt = v_opt_ref * k * KMH_TO_MS  # convert to m/s at actual mass

    s = sink_rate(v_opt, wing_loading_kg, flap)
    groundspeed = v_opt - headwind_ms
    if groundspeed <= 0 or mc_ms + s <= 0:
        return v_opt, 0.0

    xc_speed = groundspeed * mc_ms / (mc_ms + s)
    return v_opt, xc_speed


def optimal_flap(airspeed_ms: float, wing_loading_kg: float = REFERENCE_MASS_KG) -> FlapSetting:
    """Return the flap setting that minimizes sink rate at the given airspeed."""
    best_flap = FlapSetting.ZERO
    best_sink = float("inf")
    for flap in FlapSetting:
        s = sink_rate(airspeed_ms, wing_loading_kg, flap)
        if s < best_sink:
            best_sink = s
            best_flap = flap
    return best_flap


def circling_sink(
    bank_angle_deg: float = 45.0,
    wing_loading_kg: float = REFERENCE_MASS_KG,
    flap: FlapSetting = FlapSetting.PLUS_2,
) -> float:
    """Compute sink rate in a coordinated turn.

    In a banked turn, the load factor increases stall speed and sink rate.
    Effective wing loading = mass / cos(bank).
    """
    load_factor = 1.0 / math.cos(math.radians(bank_angle_deg))
    effective_mass = wing_loading_kg * load_factor

    # Circling speed: fly at min-sink speed for the increased loading
    _, v_circ = min_sink(effective_mass, flap)
    return sink_rate(v_circ, effective_mass, flap)


def final_glide_altitude(
    distance_m: float,
    headwind_ms: float = 0.0,
    wing_loading_kg: float = REFERENCE_MASS_KG,
    pattern_alt_m: float = 300.0,
    safety_margin_m: float = 150.0,
) -> float:
    """Compute altitude needed above destination for final glide.

    Uses best L/D speed (MC 0) for the most conservative glide.

    Args:
        distance_m: Horizontal distance to destination in meters.
        headwind_ms: Headwind component (positive = headwind).
        wing_loading_kg: All-up mass in kg.
        pattern_alt_m: Pattern altitude above field (default 300m / ~1000ft).
        safety_margin_m: Safety margin (default 150m / ~500ft).

    Returns:
        Required altitude above destination elevation in meters.
    """
    ld_ratio, v_best, s_best = best_ld(wing_loading_kg)
    groundspeed = v_best - headwind_ms
    if groundspeed <= 0:
        return float("inf")

    glide_ratio_over_ground = groundspeed / s_best
    altitude_for_glide = distance_m / glide_ratio_over_ground
    return altitude_for_glide + pattern_alt_m + safety_margin_m


# Safety factors for landable-reach check
GLIDE_SAFETY_FACTOR = 0.75   # Use 75% of best L/D
PATTERN_ENTRY_M = 305.0      # 1000 ft pattern entry altitude


def safe_glide_range_m(
    altitude_agl_m: float,
    headwind_ms: float = 0.0,
    wing_loading_kg: float = REFERENCE_MASS_KG,
) -> float:
    """Maximum horizontal glide distance from a given altitude AGL.

    Uses best L/D degraded by 25% safety factor, minus 1000 ft pattern
    entry altitude. Accounts for wind effect on groundspeed.

    Args:
        altitude_agl_m: Altitude above the destination field in meters.
        headwind_ms: Headwind component toward destination (positive = headwind).
        wing_loading_kg: All-up mass in kg.

    Returns:
        Maximum glide distance in meters, or 0 if insufficient altitude.
    """
    usable_alt = altitude_agl_m - PATTERN_ENTRY_M
    if usable_alt <= 0:
        return 0.0

    ld_ratio, v_best, s_best = best_ld(wing_loading_kg)
    groundspeed = v_best - headwind_ms
    if groundspeed <= 0:
        return 0.0

    effective_ld = ld_ratio * GLIDE_SAFETY_FACTOR * (groundspeed / v_best)
    return usable_alt * effective_ld
