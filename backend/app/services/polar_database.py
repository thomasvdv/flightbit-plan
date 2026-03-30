"""Multi-glider polar database for performance normalization.

Stores speed polars for common glider types in the standard quadratic format:
    sink(V) = a·V² + b·V + c   (V in km/h, sink in m/s, positive = descending)

Primary use case: normalizing WeGlide training data so flights from all glider
types contribute to the thermal bias model. Each glider's circling sink rate
allows conversion from achieved climb rate to airmass vertical velocity.

Polar data sourced from XCSoar's open-source polar database, validated against
manufacturer specs where available.

Note: The ASG-29 task planning polar (with 5 flap settings) lives in
glider_performance.py and is NOT affected by this module.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np


# --- Unit conversions (duplicated from glider_performance to keep modules independent) ---
KMH_TO_MS = 1.0 / 3.6
MS_TO_KMH = 3.6
MS_TO_KT = 1.0 / 0.514444


@dataclass(frozen=True)
class GliderPolar:
    """Complete polar definition for one glider type."""

    id: str                    # slug, e.g. "asg-29", "ls-8"
    name: str                  # display name, e.g. "ASG-29 18m", "LS-8"
    manufacturer: str          # e.g. "Schleicher"
    glider_class: str          # "18m", "standard", "club", "two_seat", "open"
    a: float                   # quadratic coefficient
    b: float                   # linear coefficient
    c: float                   # constant coefficient
    reference_mass_kg: float   # mass at which a, b, c were measured
    min_mass_kg: float         # empty + pilot
    max_mass_kg: float         # max AUW
    wingspan_m: float


# ---------------------------------------------------------------------------
# Coefficient fitting from XCSoar three-point format
# ---------------------------------------------------------------------------

def fit_polar_coefficients(
    v1: float, s1: float,
    v2: float, s2: float,
    v3: float, s3: float,
) -> tuple[float, float, float]:
    """Fit quadratic polar coefficients from three speed/sink measurement points.

    XCSoar stores polars as three (speed_kmh, sink_ms) pairs. This solves
    the 3×3 linear system to recover a, b, c where sink = a·V² + b·V + c.

    Args:
        v1, s1: First measurement point (V in km/h, sink in m/s, positive = descending).
        v2, s2: Second measurement point.
        v3, s3: Third measurement point.

    Returns:
        Tuple (a, b, c) of quadratic coefficients.
    """
    V = np.array([
        [v1**2, v1, 1.0],
        [v2**2, v2, 1.0],
        [v3**2, v3, 1.0],
    ])
    S = np.array([s1, s2, s3])
    a, b, c = np.linalg.solve(V, S)
    return float(a), float(b), float(c)


# ---------------------------------------------------------------------------
# Polar database — 18 glider types from XCSoar
# ---------------------------------------------------------------------------
# XCSoar stores sink as negative; we use positive = descending.
# Each entry: (name, manufacturer, class, v1, s1, v2, s2, v3, s3, ref_mass, min_mass, max_mass, wingspan)

_XCSOAR_RAW: list[tuple[str, str, str, str, float, float, float, float, float, float, float, float, float, float]] = [
    # id,             name,                manufacturer,        class,      V1,     S1,    V2,     S2,    V3,     S3,    ref,  min,  max,  span
    ("asg-29",        "ASG-29 18m",        "Schleicher",        "18m",      0, 0, 0, 0, 0, 0,                              500,  360,  600,  18.0),  # uses existing coefficients
    ("ls-4",          "LS-4",              "Rolladen-Schneider", "standard", 100, 0.69, 120, 0.87, 150, 1.44,              361,  260,  482,  15.0),
    ("ls-8",          "LS-8 15m",          "Rolladen-Schneider", "standard", 70,  0.51, 115, 0.85, 173, 2.00,              325,  245,  510,  15.0),
    ("discus",        "Discus",            "Schempp-Hirth",     "standard", 95,  0.63, 140, 1.23, 180, 2.29,              350,  260,  532,  15.0),
    ("discus-2",      "Discus 2b",         "Schempp-Hirth",     "standard", 105, 0.66, 150, 1.05, 200, 2.00,              312,  245,  512,  15.0),
    ("asw-27",        "ASW-27",            "Schleicher",        "open",     88.8335, 0.5939, 130.0, 0.8511, 170.0, 1.6104, 365, 275, 530,  15.0),
    ("asw-28",        "ASW-28",            "Schleicher",        "15m",      92.6, 0.571, 120.38, 0.875, 148.16, 1.394,    310,  240,  510,  15.0),
    ("ask-21",        "ASK-21",            "Schleicher",        "two_seat", 74.1, 0.67, 101.9, 0.90, 166.7, 2.68,         468,  380,  468,  17.0),
    ("grob-103",      "Grob 103 Twin II",  "Grob",              "two_seat", 99,  0.80, 175.01, 1.95, 225.02, 3.80,        580,  470,  580,  17.5),
    ("1-26",          "Schweizer 1-26E",   "Schweizer",         "club",     82.3, 1.04, 117.73, 1.88, 156.86, 3.80,       315,  220,  315,  12.2),
    ("dg-303",        "DG-303",            "DG Flugzeugbau",    "club",     80.0, 0.546, 95.0, 0.609, 150.0, 1.649,       310,  240,  500,  15.0),
    ("dg-500",        "DG-500 20m",        "DG Flugzeugbau",    "two_seat", 115.4, 0.71, 152.01, 1.28, 190.02, 2.30,      659,  480,  759,  20.0),
    ("dg-808",        "DG-808C 18m",       "DG Flugzeugbau",    "18m",      102.3, 0.56, 151.1, 1.10, 200.0, 2.18,        451,  335,  607,  18.0),
    ("cirrus",        "Cirrus 18m",        "Schempp-Hirth",     "open",     100, 0.74, 120, 1.06, 150, 1.88,              330,  240,  430,  17.7),
    ("std-cirrus",    "Standard Cirrus",   "Schempp-Hirth",     "standard", 93.23, 0.74, 149.17, 1.71, 205.1, 4.20,       337,  250,  417,  15.0),
    ("ventus",        "Ventus a/b 16.6m",  "Schempp-Hirth",     "open",     100.17, 0.64, 159.69, 1.47, 239.54, 4.30,    358,  270,  509,  16.6),
    ("duo-discus",    "Duo Discus",        "Schempp-Hirth",     "two_seat", 103, 0.64, 152, 1.25, 200, 2.51,              615,  480,  695,  20.0),
    ("ash-26",        "ASH-26E",           "Schleicher",        "18m",      100, 0.56, 120, 0.74, 150, 1.16,              340,  270,  525,  18.0),
]

# ASG-29 uses the validated ZERO flap coefficients from glider_performance.py
_ASG29_COEFFICIENTS = (0.0000908, -0.01454, 1.098)


def _build_database() -> dict[str, GliderPolar]:
    db: dict[str, GliderPolar] = {}
    for row in _XCSOAR_RAW:
        gid, name, mfr, cls, v1, s1, v2, s2, v3, s3, ref, mn, mx, span = row

        if gid == "asg-29":
            a, b, c = _ASG29_COEFFICIENTS
        else:
            a, b, c = fit_polar_coefficients(v1, s1, v2, s2, v3, s3)

        db[gid] = GliderPolar(
            id=gid, name=name, manufacturer=mfr, glider_class=cls,
            a=a, b=b, c=c,
            reference_mass_kg=ref, min_mass_kg=mn, max_mass_kg=mx,
            wingspan_m=span,
        )
    return db


POLAR_DATABASE: dict[str, GliderPolar] = _build_database()


# ---------------------------------------------------------------------------
# Lookup functions
# ---------------------------------------------------------------------------

def get_glider(glider_id: str) -> GliderPolar:
    """Look up a glider by ID. Raises KeyError if not found."""
    return POLAR_DATABASE[glider_id]


def list_gliders() -> list[GliderPolar]:
    """Return all gliders sorted by name."""
    return sorted(POLAR_DATABASE.values(), key=lambda g: g.name)


# ---------------------------------------------------------------------------
# Generic performance functions
# ---------------------------------------------------------------------------

def polar_sink_rate(
    polar: GliderPolar,
    airspeed_ms: float,
    mass_kg: float | None = None,
) -> float:
    """Sink rate for any glider at given airspeed and mass.

    Returns sink in m/s (positive = descending).
    """
    mass = mass_kg if mass_kg is not None else polar.reference_mass_kg
    k = math.sqrt(mass / polar.reference_mass_kg)

    v_ref = airspeed_ms * MS_TO_KMH / k
    sink_ref = polar.a * v_ref**2 + polar.b * v_ref + polar.c
    return sink_ref * k


def polar_best_ld(
    polar: GliderPolar,
    mass_kg: float | None = None,
) -> tuple[float, float, float]:
    """Best L/D ratio, speed (m/s), and sink (m/s) for any glider.

    Returns (ld_ratio, speed_ms, sink_ms).
    """
    # Best L/D occurs where d(sink/V)/dV = 0 → V_opt = sqrt(c/a)
    v_opt_kmh = math.sqrt(polar.c / polar.a)
    sink_ref = polar.a * v_opt_kmh**2 + polar.b * v_opt_kmh + polar.c

    mass = mass_kg if mass_kg is not None else polar.reference_mass_kg
    k = math.sqrt(mass / polar.reference_mass_kg)

    v_opt_ms = v_opt_kmh * KMH_TO_MS * k
    sink_ms = sink_ref * k
    ld = (v_opt_ms / sink_ms) if sink_ms > 0 else 0.0

    return ld, v_opt_ms, sink_ms


def polar_min_sink(
    polar: GliderPolar,
    mass_kg: float | None = None,
) -> tuple[float, float]:
    """Minimum sink rate and speed for any glider.

    Returns (sink_ms, speed_ms).
    """
    # Min sink at V = -b / (2a)
    v_ms_kmh = -polar.b / (2.0 * polar.a)
    sink_ref = polar.a * v_ms_kmh**2 + polar.b * v_ms_kmh + polar.c

    mass = mass_kg if mass_kg is not None else polar.reference_mass_kg
    k = math.sqrt(mass / polar.reference_mass_kg)

    return sink_ref * k, v_ms_kmh * KMH_TO_MS * k


def polar_circling_sink(
    polar: GliderPolar,
    bank_angle_deg: float = 45.0,
    mass_kg: float | None = None,
) -> float:
    """Circling sink rate for any glider at given bank angle.

    In a coordinated turn, the effective wing loading increases by 1/cos(bank).
    This shifts the polar to a higher min-sink speed and higher sink rate.

    Used for WeGlide normalization:
        airmass_vertical_velocity = achieved_climb_rate + circling_sink_rate

    Returns sink rate in m/s (positive = descending).
    """
    mass = mass_kg if mass_kg is not None else polar.reference_mass_kg

    # Effective mass in the turn
    load_factor = 1.0 / math.cos(math.radians(bank_angle_deg))
    effective_mass = mass * load_factor

    # Circling at min-sink speed for the effective loading
    sink, _ = polar_min_sink(polar, mass_kg=effective_mass)
    return sink


# ---------------------------------------------------------------------------
# WeGlide aircraft name resolver
# ---------------------------------------------------------------------------

# Aliases map normalized strings to polar database IDs.
# Grows over time as WeGlide naming patterns are discovered.
_ALIASES: dict[str, str] = {
    # ASG-29 variants
    "asg29": "asg-29",
    "asg 29": "asg-29",
    "asg29e": "asg-29",
    "asg 29e": "asg-29",
    # LS-4 variants
    "ls4": "ls-4",
    "ls 4": "ls-4",
    "ls4a": "ls-4",
    "ls4b": "ls-4",
    # LS-8 variants
    "ls8": "ls-8",
    "ls 8": "ls-8",
    "ls8a": "ls-8",
    "ls8b": "ls-8",
    "ls8s": "ls-8",
    "ls8t": "ls-8",
    "ls8st": "ls-8",
    "ls8neo": "ls-8",
    # Discus variants
    "discus a": "discus",
    "discus b": "discus",
    "discus bt": "discus",
    "discus cs": "discus",
    # Discus 2 variants
    "discus2": "discus-2",
    "discus 2": "discus-2",
    "discus 2a": "discus-2",
    "discus 2b": "discus-2",
    "discus 2c": "discus-2",
    "discus 2ct": "discus-2",
    "discus2a": "discus-2",
    "discus2b": "discus-2",
    "discus2c": "discus-2",
    # ASW-27 variants
    "asw27": "asw-27",
    "asw 27": "asw-27",
    "asw27b": "asw-27",
    # ASW-28 variants
    "asw28": "asw-28",
    "asw 28": "asw-28",
    "asw28e": "asw-28",
    # ASK-21 variants
    "ask21": "ask-21",
    "ask 21": "ask-21",
    "ask21b": "ask-21",
    "ask21mi": "ask-21",
    "ask 21 mi": "ask-21",
    # Grob 103 variants
    "grob103": "grob-103",
    "grob 103": "grob-103",
    "g103": "grob-103",
    "twin astir": "grob-103",
    "twin 2": "grob-103",
    "twin ii": "grob-103",
    # 1-26 variants
    "126": "1-26",
    "126e": "1-26",
    "sgs 126": "1-26",
    "sgs 126e": "1-26",
    "schweizer 126": "1-26",
    "schweizer 126e": "1-26",
    "sgs126": "1-26",
    # DG-303 variants
    "dg303": "dg-303",
    "dg 303": "dg-303",
    "dg303 elan": "dg-303",
    "dg303elan": "dg-303",
    # DG-500 / DG-505 variants
    "dg500": "dg-500",
    "dg 500": "dg-500",
    "dg505": "dg-500",
    "dg 505": "dg-500",
    "dg505 elan": "dg-500",
    "dg505elan": "dg-500",
    "dg500m": "dg-500",
    # DG-808 variants
    "dg808": "dg-808",
    "dg 808": "dg-808",
    "dg808c": "dg-808",
    "dg808s": "dg-808",
    # Cirrus
    "cirrus 18": "cirrus",
    "cirrus 18m": "cirrus",
    # Standard Cirrus
    "standard cirrus": "std-cirrus",
    "stdcirrus": "std-cirrus",
    "std cirrus": "std-cirrus",
    "cirrus standard": "std-cirrus",
    "cirrus std": "std-cirrus",
    # Ventus variants
    "ventus a": "ventus",
    "ventus b": "ventus",
    "ventus ab": "ventus",
    "ventus a/b": "ventus",
    "ventus cm": "ventus",
    "ventus c": "ventus",
    "ventus ct": "ventus",
    "ventus 2": "ventus",
    "ventus 2a": "ventus",
    "ventus 2b": "ventus",
    "ventus 2c": "ventus",
    "ventus2": "ventus",
    # Duo Discus variants
    "duodiscus": "duo-discus",
    "duo discus": "duo-discus",
    "duo discus t": "duo-discus",
    "duo discus x": "duo-discus",
    "duo discus xlt": "duo-discus",
    # ASH-26 variants
    "ash26": "ash-26",
    "ash 26": "ash-26",
    "ash26e": "ash-26",
    "ash 26e": "ash-26",
}


def _normalize_name(name: str) -> str:
    """Normalize an aircraft name for matching: lowercase, collapse whitespace, strip hyphens."""
    s = name.lower().strip()
    s = s.replace("-", "")
    s = re.sub(r"\s+", " ", s)
    return s


def resolve_aircraft_name(name: str) -> GliderPolar | None:
    """Resolve a WeGlide aircraft type string to a polar database entry.

    Matching strategy:
    1. Exact match on database ID (after normalization)
    2. Exact match on alias table
    3. Prefix match against alias keys (e.g. "discus 2a turbo" → "discus 2a" → discus-2)
    4. Return None if no match (flight excluded from training data)
    """
    norm = _normalize_name(name)

    # 1. Direct ID match (with hyphens stripped)
    for gid in POLAR_DATABASE:
        if _normalize_name(gid) == norm:
            return POLAR_DATABASE[gid]

    # 2. Exact alias match
    if norm in _ALIASES:
        return POLAR_DATABASE[_ALIASES[norm]]

    # 3. Prefix match — try longest alias first to avoid false matches
    sorted_aliases = sorted(_ALIASES.keys(), key=len, reverse=True)
    for alias in sorted_aliases:
        if norm.startswith(alias):
            return POLAR_DATABASE[_ALIASES[alias]]

    return None
