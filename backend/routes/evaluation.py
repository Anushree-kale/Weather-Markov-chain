"""Evaluation endpoints. All metrics come from chains fit on the pre-split period only."""
from __future__ import annotations

from fastapi import APIRouter, Query

import services as svc
from schemas import Metrics, Season

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.get("/log", summary="Recently served predictions (drift audit trail)")
def log(limit: int = Query(50, ge=1, le=500)) -> dict:
    return {"entries": svc.read_log(limit)}


@router.get("/{location}/accuracy", response_model=Metrics,
            summary="Held-out accuracy, log-loss, Brier and per-class precision/recall")
def accuracy(location: str, season: Season = Season.All,
             order: int = Query(1, ge=1, le=3)) -> dict:
    return svc.accuracy(location, season.value, order)


@router.get("/{location}/confusion-matrix", summary="Confusion matrix on held-out data")
def confusion(location: str, season: Season = Season.All,
              order: int = Query(1, ge=1, le=3)) -> dict:
    return svc.confusion_matrix(location, season.value, order)


@router.get("/{location}/compare", summary="Markov orders vs persistence and climatology")
def compare(location: str, season: Season = Season.All) -> dict:
    return svc.compare(location, season.value)
