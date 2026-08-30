"""Settings. Env-overridable, no secrets in code."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Settings:
    data_csv = Path(os.getenv("WEATHER_CSV", ROOT / "data/raw/india_2000_2024_daily_weather.csv"))
    out_dir = Path(os.getenv("WEATHER_OUT", ROOT / "outputs"))
    frontend = ROOT / "frontend"
    split = os.getenv("WEATHER_SPLIT", "2019-01-01")   # chronological train/test boundary
    max_order = 3
    sim_paths = int(os.getenv("WEATHER_SIM_PATHS", 20_000))
    max_horizon = 30
    log_keep = int(os.getenv("WEATHER_LOG_KEEP", 2_000))   # prediction-log entries retained
    registry_keep = int(os.getenv("WEATHER_REGISTRY_KEEP", 200))
    cors = os.getenv("WEATHER_CORS", "*").split(",")

    @property
    def registry_file(self) -> Path:
        return self.out_dir / "models.json"

    @property
    def log_file(self) -> Path:
        return self.out_dir / "prediction_log.jsonl"


settings = Settings()
settings.out_dir.mkdir(parents=True, exist_ok=True)
