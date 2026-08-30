"""Model management: train, fetch, list versions, steady state, delete."""
from __future__ import annotations

from fastapi import APIRouter, Query

import services as svc
from schemas import Season, TrainRequest

router = APIRouter(prefix="/api/model", tags=["model"])


@router.post("/train", summary="Train (or retrain) the chain for a slice")
def train(req: TrainRequest) -> dict:
    return svc.train_model(req.location, req.season.value, req.order)


@router.get("", summary="List stored model versions")
def listing() -> dict:
    return {"models": svc.list_models()}


@router.get("/steady-state/all", summary="Stationary distribution for every city")
def steady_all() -> dict:
    return svc.steady_state_all()


@router.get("/{location}", summary="Transition matrix for a slice")
def get(location: str, season: Season = Season.All,
        order: int = Query(1, ge=1, le=3)) -> dict:
    return svc.get_model(location, season.value, order)


@router.get("/{location}/steady-state", summary="Long-run stationary distribution")
def steady(location: str, season: Season = Season.All,
           order: int = Query(1, ge=1, le=3)) -> dict:
    return svc.steady_state(location, season.value, order)


@router.delete("/{location}", summary="Delete stored artifacts for a location")
def delete(location: str, season: Season | None = None, order: int | None = None) -> dict:
    removed = svc.delete_model(location, season.value if season else None, order)
    return {"deleted": removed, "location": location}
