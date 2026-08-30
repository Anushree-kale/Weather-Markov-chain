# Markov Chain Weather Prediction — Indian Cities (2000–2024)

Discrete-state weather forecasting. Daily WMO weather codes are bucketed into four states
(**Sunny / Cloudy / Rainy / Stormy**); transition matrices are estimated per city and season
with an empirical-Bayes prior, so a thin slice degrades toward the pooled matrix instead of
toward noise. Forecasts are exact matrix propagation; risk numbers come from a Monte-Carlo
rollout over the same chain.

## Architecture

```
Frontend (vanilla JS, no build)  ──▶  API layer (FastAPI routers)  ──▶  Service layer
                                 ◀──                               ◀──  (store, registry,
                                                                         predict, eval)
                                                                            │
                                                          Data layer: source CSV +
                                                          in-memory store + JSON artifacts
```

Everything is numpy/pandas in memory — 91k rows fit in well under a second, so there is no
database, no Redis and no task queue. Trained matrices are mirrored to `outputs/models.json`
so artifacts and versions survive a restart; served predictions append to
`outputs/prediction_log.jsonl` for drift auditing.

```
backend/
├── app.py                 entrypoint: routers, CORS, timing middleware, one error shape
├── config.py              env-overridable settings (paths, split date, sim paths, CORS)
├── schemas.py             Pydantic request/response models + Season/State enums
├── services.py            Store (data + cached chains), model registry, predict, eval
├── weather_markov.py      the engine: windows, MarkovChain, forecast, steady state, simulate
├── run_analysis.py        offline evaluation + figures → outputs/
├── routes/                data.py · model.py · predict.py · evaluation.py
└── tests/test_api.py      11 checks: matrix math, endpoints, error shapes
frontend/                  index.html · style.css · app.js  (3 views, zero dependencies)
data/raw/                  source CSVs
outputs/                   models.json, prediction_log.jsonl, model_scores.csv, figures
```

## Run

```bash
pip install -r requirements.txt
python -m uvicorn app:app --reload --app-dir backend
```

Dashboard on http://127.0.0.1:8000, interactive API docs on `/docs`.

```bash
python backend/tests/test_api.py
```

```bash
python backend/run_analysis.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | status, record count, data span, cached chains |
| GET | `/api/data/summary` | locations, seasons, state mix, train/test window counts |
| POST | `/api/data/reload` | re-read the source CSV and invalidate fitted chains |
| GET | `/api/data/{location}` | stored records, paginated and date-filterable |
| GET | `/api/data/{location}/states` | discretised state sequence |
| POST | `/api/model/train` | train/retrain a slice → stores a new artifact version |
| GET | `/api/model` | list stored model versions |
| GET | `/api/model/{location}` | transition matrix (`season`, `order` 1–3) |
| GET | `/api/model/{location}/steady-state` | stationary distribution |
| GET | `/api/model/steady-state/all` | stationary distribution for every city |
| DELETE | `/api/model/{location}` | drop stored artifacts |
| GET | `/api/predict/{location}/next` | next-day state + full distribution + last observation |
| GET | `/api/predict/{location}/forecast` | day-by-day distributions + Monte-Carlo risk |
| POST | `/api/predict/custom` | forecast from an arbitrary history (order = len(history)) |
| GET | `/api/eval/{location}/accuracy` | accuracy, log-loss, Brier, per-class P/R/F1 |
| GET | `/api/eval/{location}/confusion-matrix` | counts + row-normalised |
| GET | `/api/eval/{location}/compare` | Markov o1–o3 vs persistence and climatology |
| GET | `/api/eval/log` | recently served predictions |

`location` accepts a city name or `All`; `season` accepts `All`. The conditioning level
(`global` / `season` / `city` / `city+season`) follows from that pair, and the matching
chain is fitted lazily and cached.

**Train/test discipline:** evaluation always uses chains fit on data before
`WEATHER_SPLIT` (default 2019-01-01) and scores the period after it — a chronological
split, never random. Prediction endpoints use chains fit on all available data.

Errors share one shape:

```json
{ "error": { "status": 404, "detail": "unknown location 'Atlantis'; known: [...]", "path": "/api/predict/Atlantis/next" } }
```

## Frontend

Three views off the left rail:

- **Forecast** — predicted condition, 7-day probability strip with a trend wave, Monte-Carlo
  risk summary, and per-city next-day cards (click one to switch city). The sky palette
  follows the predicted state.
- **Model & evaluation** — transition-matrix heatmap, stationary distribution, confusion
  matrix, model comparison against baselines, per-class metrics.
- **Records** — recent state sequence, latest stored records, prediction log.

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `WEATHER_CSV` | `data/raw/india_2000_2024_daily_weather.csv` | source dataset |
| `WEATHER_OUT` | `outputs/` | artifacts, logs, figures |
| `WEATHER_SPLIT` | `2019-01-01` | train/test boundary |
| `WEATHER_SIM_PATHS` | `20000` | default Monte-Carlo paths |
| `WEATHER_CORS` | `*` | comma-separated allowed origins |

## Not included

No auth, rate limiting, Docker or scheduled retraining — the dataset is a static archive and
retraining is `POST /api/data/reload` followed by a train call. Add them if this ever runs
somewhere public or ingests a live feed.

and thats it 
