"""Prediction endpoints: next day, multi-day forecast, arbitrary-history forecast."""
from __future__ import annotations

from fastapi import APIRouter, Query

import services as svc
from config import settings
from schemas import CustomPredictRequest, ForecastResponse, PredictionResponse, Season

router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.post("/custom", response_model=ForecastResponse,
             summary="Forecast from an arbitrary history, not tied to stored data")
def custom(req: CustomPredictRequest) -> dict:
    hist = [s.value for s in req.history]
    return svc.forecast(req.location, req.season.value, order=len(hist),
                        days=req.days, history=hist)


@router.get("/{location}/next", response_model=PredictionResponse,
            summary="Next-day prediction from the latest observed states")
def next_day(location: str, season: Season = Season.All,
             order: int = Query(1, ge=1, le=3)) -> dict:
    return svc.predict_next(location, season.value, order)


@router.get("/{location}/forecast", response_model=ForecastResponse,
            summary="Multi-day forecast: exact propagation + Monte-Carlo rollout")
def multi_day(location: str, season: Season = Season.All, days: int = Query(7, ge=1, le=30),
              order: int = Query(1, ge=1, le=3),
              paths: int = Query(0, ge=0, le=200_000,
                                 description=f"0 uses the default {settings.sim_paths}")) -> dict:
    return svc.forecast(location, season.value, order, days, paths=paths)
