"""Flightbit — Soaring task planner for New England.

FastAPI application entry point.
"""

import xarray as xr

# Opt in to new xarray combine defaults — this is what the FutureWarning
# from cfgrib/xarray_store.py recommends. Sets compat='override' globally.
xr.set_options(use_new_combine_kwarg_defaults=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import forecast, gliders, task

app = FastAPI(
    title="Flightbit",
    description="Soaring task planner using HRRR weather model data",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forecast.router, prefix="/api")
app.include_router(gliders.router, prefix="/api")
app.include_router(task.router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok"}
