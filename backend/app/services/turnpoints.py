"""Turnpoint database for New England soaring.

Parses the Sterling CUP waypoint file from the Worldwide Soaring Turnpoint
Exchange (soaringweb.org/TP/Sterling/). Version 35 (July 2025, Taylor Strack).

CUP is the standard soaring waypoint format used by SeeYou, XCSoar, LK8000.
Format: CSV with header row:
  name,code,country,lat,lon,elev,style,rwdir,rwlen,rwwidth,freq,desc

Style codes: 0=unknown, 1=waypoint, 2=grass strip, 3=outlanding,
             4=glider site, 5=paved airport
"""

from __future__ import annotations

import csv
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"
DEFAULT_FILE = DATA_DIR / "sterling.cup"

# Sterling airport coordinates
STERLING_LAT = 42.4262
STERLING_LON = -71.7938

# CUP style code → landability
STYLE_LANDABILITY = {
    "0": "none",       # unknown
    "1": "none",       # waypoint (not landable)
    "2": "grass",      # grass strip
    "3": "marginal",   # outlanding field
    "4": "paved",      # glider site
    "5": "paved",      # paved airport
}


@dataclass
class Turnpoint:
    """A soaring turnpoint / waypoint."""
    name: str
    code: str               # ICAO or short code
    lat: float              # decimal degrees, positive north
    lon: float              # decimal degrees, negative west
    elevation_ft: float     # field elevation in feet
    style: int              # CUP style code
    landability: str        # paved, grass, marginal, none
    runway_dir: int | None = None       # runway direction in degrees
    runway_length_ft: int | None = None
    runway_width_ft: int | None = None
    frequency: str | None = None
    description: str | None = None
    is_control_point: bool = False
    control_number: int | None = None

    @property
    def distance_nm(self) -> float:
        """Distance from Sterling in nautical miles."""
        return _haversine_nm(STERLING_LAT, STERLING_LON, self.lat, self.lon)

    @property
    def distance_km(self) -> float:
        return self.distance_nm * 1.852

    @property
    def bearing_deg(self) -> float:
        """Bearing from Sterling in degrees."""
        return _bearing(STERLING_LAT, STERLING_LON, self.lat, self.lon)


def _parse_cup_coord(s: str) -> float:
    """Parse CUP coordinate format (DDMM.MMMN or DDDMM.MMMW) to decimal degrees."""
    s = s.strip()
    hemisphere = s[-1]
    num = s[:-1]

    if hemisphere in ("N", "S"):
        degrees = int(num[:2])
        minutes = float(num[2:])
    else:  # E, W
        degrees = int(num[:3])
        minutes = float(num[3:])

    decimal = degrees + minutes / 60.0
    if hemisphere in ("S", "W"):
        decimal = -decimal
    return decimal


def _parse_ft(s: str) -> float | None:
    """Parse elevation/length like '454ft' or '3086ft' to float."""
    s = s.strip()
    m = re.match(r'([\d.]+)\s*ft', s, re.IGNORECASE)
    if m:
        return float(m.group(1))
    # Try meters
    m = re.match(r'([\d.]+)\s*m', s, re.IGNORECASE)
    if m:
        return float(m.group(1)) * 3.28084
    return None


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance between two points in nautical miles."""
    R = 3440.065
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2 in degrees."""
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(math.radians(lat2))
    x = (
        math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
        - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(dlon)
    )
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def parse_cup_file(filepath: Path | None = None) -> list[Turnpoint]:
    """Parse a CUP waypoint file into a list of Turnpoint objects.

    Args:
        filepath: Path to the .cup file. Defaults to sterling.cup.

    Returns:
        List of parsed Turnpoint objects.
    """
    filepath = filepath or DEFAULT_FILE

    if not filepath.exists():
        raise FileNotFoundError(f"Turnpoint file not found: {filepath}")

    turnpoints: list[Turnpoint] = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                name = row["name"].strip().strip('"')
                code = row.get("code", "").strip()
                lat = _parse_cup_coord(row["lat"])
                lon = _parse_cup_coord(row["lon"])

                elev = _parse_ft(row.get("elev", "0ft")) or 0.0
                style = int(row.get("style", "0"))
                landability = STYLE_LANDABILITY.get(str(style), "none")

                rw_dir = None
                rw_dir_raw = row.get("rwdir", "").strip()
                if rw_dir_raw and rw_dir_raw != "0":
                    try:
                        rw_dir = int(rw_dir_raw)
                    except ValueError:
                        pass

                rw_len = _parse_ft(row.get("rwlen", "")) if row.get("rwlen") else None
                rw_width = _parse_ft(row.get("rwwidth", "")) if row.get("rwwidth") else None

                freq = row.get("freq", "").strip().strip('"') or None
                desc = row.get("desc", "").strip().strip('"') or None

                # Parse control point number from description (e.g., "#1, ...")
                is_control = False
                control_num = None
                if desc:
                    cp_match = re.match(r"#(\d+)", desc)
                    if cp_match:
                        is_control = True
                        control_num = int(cp_match.group(1))

                turnpoints.append(Turnpoint(
                    name=name,
                    code=code,
                    lat=lat,
                    lon=lon,
                    elevation_ft=elev,
                    style=style,
                    landability=landability,
                    runway_dir=rw_dir,
                    runway_length_ft=int(rw_len) if rw_len else None,
                    runway_width_ft=int(rw_width) if rw_width else None,
                    frequency=freq,
                    description=desc,
                    is_control_point=is_control,
                    control_number=control_num,
                ))
            except (KeyError, ValueError) as e:
                logger.warning(f"Failed to parse row: {row} — {e}")
                continue

    logger.info(f"Parsed {len(turnpoints)} turnpoints from {filepath.name}")
    control_count = sum(1 for tp in turnpoints if tp.is_control_point)
    logger.info(f"  {control_count} control points, {len(turnpoints) - control_count} general waypoints")

    return turnpoints


# Singleton cache
_turnpoints: list[Turnpoint] | None = None


def get_turnpoints(force_reload: bool = False) -> list[Turnpoint]:
    """Get the turnpoint database, parsing on first call."""
    global _turnpoints
    if _turnpoints is None or force_reload:
        _turnpoints = parse_cup_file()
    return _turnpoints


def get_landable_fields() -> list[Turnpoint]:
    """Get only turnpoints with landable fields (paved, grass, or marginal)."""
    return [tp for tp in get_turnpoints() if tp.landability in ("paved", "grass")]


def get_control_points() -> list[Turnpoint]:
    """Get only official control points."""
    return [tp for tp in get_turnpoints() if tp.is_control_point]


def find_nearest(lat: float, lon: float, n: int = 5) -> list[tuple[Turnpoint, float]]:
    """Find the N nearest turnpoints to a given location.

    Returns list of (turnpoint, distance_nm) tuples sorted by distance.
    """
    results = []
    for tp in get_turnpoints():
        dist = _haversine_nm(lat, lon, tp.lat, tp.lon)
        results.append((tp, dist))
    results.sort(key=lambda x: x[1])
    return results[:n]
