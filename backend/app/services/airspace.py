"""Airspace constraint checking for New England.

Provides simple geometric approximations of controlled airspace relevant
to soaring in the NE region. Phase 1 uses circular/ring approximations;
a future version could load actual FAA airspace shapefiles.

Key airspace:
- Boston (BOS) Class B: multi-layered wedding cake
- Bradley (BDL) Class C: two-ring structure
- Restricted areas and MOAs as relevant
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AirspaceRing:
    """A circular airspace boundary ring.

    Represents one layer of a Class B/C airspace as a circle centered
    on the airport with floor and ceiling altitudes.
    """
    center_lat: float
    center_lon: float
    radius_nm: float
    floor_ft: float   # MSL
    ceiling_ft: float  # MSL
    name: str
    airspace_class: str  # "B", "C", "D", "R", "MOA"


# Boston Logan Class B — simplified as concentric rings
# Real Class B is more complex (shelf structure), but circles are adequate
# for route planning. Altitudes in feet MSL.
BOSTON_CLASS_B: list[AirspaceRing] = [
    AirspaceRing(42.3656, -71.0096, 7, 0, 7000, "BOS Class B Inner", "B"),
    AirspaceRing(42.3656, -71.0096, 15, 2000, 7000, "BOS Class B Middle", "B"),
    AirspaceRing(42.3656, -71.0096, 25, 3000, 7000, "BOS Class B Outer", "B"),
]

# Bradley International Class C
BRADLEY_CLASS_C: list[AirspaceRing] = [
    AirspaceRing(41.9389, -72.6832, 5, 0, 4400, "BDL Class C Inner", "C"),
    AirspaceRing(41.9389, -72.6832, 10, 1300, 4400, "BDL Class C Outer", "C"),
]

# Other notable airspace in the region
OTHER_AIRSPACE: list[AirspaceRing] = [
    # Worcester Class D
    AirspaceRing(42.2671, -71.8757, 4.3, 0, 3400, "ORH Class D", "D"),
    # Providence Class C
    AirspaceRing(41.7267, -71.4268, 5, 0, 4100, "PVD Class C Inner", "C"),
    AirspaceRing(41.7267, -71.4268, 10, 1300, 4100, "PVD Class C Outer", "C"),
    # Manchester-Boston Regional Class C
    AirspaceRing(42.9326, -71.4357, 5, 0, 4300, "MHT Class C Inner", "C"),
    AirspaceRing(42.9326, -71.4357, 10, 1900, 4300, "MHT Class C Outer", "C"),
]

ALL_AIRSPACE: list[AirspaceRing] = BOSTON_CLASS_B + BRADLEY_CLASS_C + OTHER_AIRSPACE


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute distance between two points in nautical miles."""
    R = 3440.065  # Earth radius in nautical miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def point_in_airspace(
    lat: float,
    lon: float,
    altitude_ft: float,
    airspace: list[AirspaceRing] | None = None,
) -> list[AirspaceRing]:
    """Check if a point is inside any airspace rings.

    Args:
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        altitude_ft: Altitude in feet MSL.
        airspace: List of airspace rings to check. Defaults to ALL_AIRSPACE.

    Returns:
        List of AirspaceRing objects that the point is inside.
    """
    airspace = airspace or ALL_AIRSPACE
    violations = []

    for ring in airspace:
        dist = _haversine_nm(lat, lon, ring.center_lat, ring.center_lon)
        if dist <= ring.radius_nm and ring.floor_ft <= altitude_ft <= ring.ceiling_ft:
            violations.append(ring)

    return violations


def leg_airspace_check(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    cruise_altitude_ft: float = 5000.0,
    n_samples: int = 10,
    airspace: list[AirspaceRing] | None = None,
) -> list[AirspaceRing]:
    """Check if a route leg penetrates any airspace.

    Samples points along the leg at equal intervals and checks each.

    Args:
        lat1, lon1: Start point.
        lat2, lon2: End point.
        cruise_altitude_ft: Assumed cruise altitude for the check.
        n_samples: Number of sample points along the leg.
        airspace: Airspace rings to check.

    Returns:
        List of unique AirspaceRing objects penetrated by the leg.
    """
    violations: list[AirspaceRing] = []
    seen_names: set[str] = set()

    for i in range(n_samples + 1):
        t = i / n_samples
        lat = lat1 + t * (lat2 - lat1)
        lon = lon1 + t * (lon2 - lon1)

        for ring in point_in_airspace(lat, lon, cruise_altitude_ft, airspace):
            if ring.name not in seen_names:
                violations.append(ring)
                seen_names.add(ring.name)

    return violations


def get_airspace_geojson() -> dict:
    """Return all airspace as GeoJSON for map display.

    Each ring is approximated as a circle polygon.
    """
    features = []
    for ring in ALL_AIRSPACE:
        # Generate circle polygon points
        coords = []
        for angle in range(0, 361, 10):
            rad = math.radians(angle)
            # Approximate: 1 nm ≈ 1/60 degree latitude
            dlat = (ring.radius_nm / 60.0) * math.cos(rad)
            dlon = (ring.radius_nm / 60.0) * math.sin(rad) / math.cos(
                math.radians(ring.center_lat)
            )
            coords.append([ring.center_lon + dlon, ring.center_lat + dlat])

        features.append({
            "type": "Feature",
            "properties": {
                "name": ring.name,
                "class": ring.airspace_class,
                "floor_ft": ring.floor_ft,
                "ceiling_ft": ring.ceiling_ft,
                "radius_nm": ring.radius_nm,
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords],
            },
        })

    return {"type": "FeatureCollection", "features": features}
