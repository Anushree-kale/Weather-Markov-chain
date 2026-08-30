"""Entrypoint. Wires routers, one error shape, and serves the dashboard.

    python -m uvicorn app:app --reload --app-dir backend
"""
from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import services as svc
from config import settings
from routes import data, evaluation, model, predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("weather")

app = FastAPI(
    title="Markov Weather API",
    version="1.0.0",
    description="Discrete-state weather prediction for 10 Indian cities (2000-2024) using "
                "order-1..3 Markov chains conditioned on city and season.",
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors, allow_methods=["*"],
                   allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    response.headers["X-Response-Time-ms"] = f"{ms:.1f}"
    if request.url.path.startswith("/api"):
        log.info("%s %s -> %s (%.1f ms)", request.method, request.url.path,
                 response.status_code, ms)
    return response


def _error(status: int, detail, request: Request) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"status": status, "detail": detail,
                                           "path": request.url.path}})


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return _error(exc.status_code, exc.detail, request)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return _error(422, [{"field": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
                        for e in exc.errors()], request)


@app.get("/api/health", tags=["system"], summary="Health check")
def health() -> dict:
    s = svc.store.stats()
    return {"status": "ok", "version": app.version, "records": s["records"],
            "locations": len(s["locations"]), "data_span": s["span"],
            "chains_cached": len(svc.store.chains), "loaded_at": s["loaded_at"]}


for r in (data.router, model.router, predict.router, evaluation.router):
    app.include_router(r)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(settings.frontend / "index.html")


app.mount("/", StaticFiles(directory=settings.frontend), name="static")
