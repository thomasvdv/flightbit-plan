# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Flightbit is a soaring task planner for New England that uses HRRR weather model data to compute optimal cross-country glider tasks for an ASG-29 18m flapped sailplane from Sterling, MA (3B3).

## Architecture

Monorepo with Python/FastAPI backend + Next.js frontend.

- **backend/** — Python 3.11+, FastAPI, async. Fetches HRRR GRIB2 data via Herbie, computes thermal forecasts using W* (Deardorff velocity), optimizes triangle tasks with MacCready speed-to-fly theory.
- **frontend/** — Next.js (TypeScript, Tailwind, Mapbox GL). PWA with offline caching. Displays thermal overlay, task route, airspace on an interactive map.

### Key backend services (backend/app/services/)
- `glider_performance.py` — ASG-29 polar curve (quadratic per flap setting), MacCready speed-to-fly, final glide. All units internally m/s and meters.
- `hrrr_fetcher.py` — Downloads HRRR fields from AWS S3 via Herbie (byte-range requests). Caches to `backend/data/cache/`.
- `soaring_forecast.py` — W* calculation from DSWRF+HPBL, thermal quality scoring (0–10), Cu/OD flags.
- `task_optimizer.py` — Pre-filters ~474 turnpoints, exhaustive triangle search with time-varying thermals, start time sweep in 15-min increments.
- `turnpoints.py` — Parses `backend/data/strlng35.mrk` (Turnpoint Exchange v35, 474 waypoints).
- `airspace.py` — BOS Class B, BDL Class C, PVD/MHT Class C as circular approximations.

### API endpoints
- `GET /api/forecast` — Soaring forecast grid (peak hour)
- `GET /api/task` — Top 5 optimized tasks
- `GET /api/turnpoints` — Turnpoint database
- `GET /api/airspace` — Airspace polygons (GeoJSON)

## Commands

```bash
# Install everything
make install

# Run tests (71 tests across 4 test files)
make test
# or: cd backend && source .venv/bin/activate && python -m pytest tests/ -v
# Single test file: python -m pytest tests/test_glider_performance.py -v
# Single test: python -m pytest tests/test_glider_performance.py::TestMcCready::test_higher_mc_means_faster -v

# Start both backend and frontend
make dev
# Backend only: cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --port 8000
# Frontend only: cd frontend && npm run dev

# Build frontend
cd frontend && npm run build
```

## Key domain concepts

- **W* (Deardorff velocity)**: Convective velocity scale estimating thermal strength from BL height and surface heat flux. Same approach as DrJack's RASP/BLIPMAP.
- **MacCready theory**: Given expected climb rate, computes optimal cruise speed. Higher MC → fly faster between thermals.
- **ASG-29 polar**: Sink rate as quadratic function of airspeed, with coefficients per flap setting. Neutral flap: best L/D ~51:1 at 110 km/h.
- **Turnpoint Exchange**: soaringweb.org/TP/Sterling/ — canonical NE soaring waypoint database.
- **HRRR**: NOAA's 3km resolution hourly weather model. Data from `s3://noaa-hrrr-bdp-pds`.

## Environment variables

Copy `.env.example` to `.env`:
- `NEXT_PUBLIC_MAPBOX_TOKEN` — Required for map rendering
- `NEXT_PUBLIC_API_URL` — Backend URL (default: http://localhost:8000)
