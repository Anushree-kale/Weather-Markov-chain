"""Data endpoints: ingested records, discretised state sequences, source reload."""
from __future__ import annotations

from fastapi import APIRouter, Query

import services as svc
from schemas import WeatherRecord

router = APIRouter(prefix="/api/data", tags=["data"])


@router.get("/summary", summary="Dataset overview")
def summary() -> dict:
    return svc.store.stats()


@router.post("/reload", summary="Re-read the source CSV and invalidate fitted chains")
def reload() -> dict:
    """Our 'ingest': the source is a static archive, so ingestion is a reload + refit."""
    return {"reloaded": True, **svc.store.reload()}


@router.get("/{location}", summary="Stored records for a location")
def records(location: str, start: str | None = None, end: str | None = None,
            limit: int = Query(100, ge=1, le=2000), offset: int = Query(0, ge=0)) -> dict:
    svc.store.check(location, svc.ALL)
    total, rows = svc.store.records(location, start, end, limit, offset)
    return {"location": location, "total": total, "limit": limit, "offset": offset,
            "records": [WeatherRecord(**r).model_dump() for r in rows]}


@router.get("/{location}/states", summary="Discretised state sequence")
def states(location: str, start: str | None = None, end: str | None = None,
           limit: int = Query(365, ge=1, le=5000)) -> dict:
    svc.store.check(location, svc.ALL)
    return svc.store.state_sequence(location, start, end, limit)
