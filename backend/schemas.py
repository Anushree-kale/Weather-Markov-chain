"""Request/response contracts. Enums give free validation + readable /docs."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from weather_markov import SEASONS, STATES

ALL = "All"

State = Enum("State", {s: s for s in STATES}, type=str)
Season = Enum("Season", {s.replace("-", "_"): s for s in (ALL, *SEASONS)}, type=str)
Level = Enum("Level", {n: n for n in ("global", "season", "city", "city+season")}, type=str)


class TrainRequest(BaseModel):
    location: str = Field(ALL, description="City name, or 'All' for the pooled chain")
    season: Season = Season.All
    order: int = Field(1, ge=1, le=3, description="Markov order")


class CustomPredictRequest(BaseModel):
    history: list[State] = Field(..., min_length=1, max_length=3,
                                 description="Recent states, oldest first")
    location: str = ALL
    season: Season = Season.All
    days: int = Field(7, ge=1, le=30)


class WeatherRecord(BaseModel):
    location: str
    date: str
    state: str
    weather_code: int
    temp_max: float | None = None
    temp_min: float | None = None
    precip: float | None = None
    wind: float | None = None


class ModelArtifact(BaseModel):
    id: str
    version: str
    location: str
    season: str
    order: int
    level: str
    states: list[str]
    matrix: list[list[float]]
    contexts: list[str]
    support: int
    trained_on: list[str]
    created_at: str


class DayForecast(BaseModel):
    day: int
    date: str
    state: str
    confidence: float
    probabilities: dict[str, float]


class ForecastResponse(BaseModel):
    location: str
    season: str
    label: str
    model_version: str
    history: list[str]
    daily: list[DayForecast]
    simulation: dict[str, float]
    paths: int


class PredictionResponse(BaseModel):
    location: str
    season: str
    model_version: str
    as_of: str
    predicted_date: str
    history: list[str]
    predicted_state: str
    confidence: float
    probabilities: dict[str, float]
    observed: WeatherRecord | None = None


class Metrics(BaseModel):
    location: str
    season: str
    order: int
    level: str
    n_test: int
    accuracy: float
    logloss: float
    brier: float
    per_class: dict[str, dict[str, float]]
