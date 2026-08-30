"""Data, model-registry, prediction and evaluation services.

The dataset and the fitted chains live in memory (the whole thing is ~90k rows and
fits in well under a second). Trained matrices are mirrored to `outputs/models.json`
so artifacts and their versions survive a restart, and every served prediction is
appended to `outputs/prediction_log.jsonl` for drift auditing.
"""
from __future__ import annotations

import itertools
import json
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import HTTPException

from config import settings
from weather_markov import (K, SEASONS, STATES, MarkovChain, climatology_proba, confusion,
                            load, persistence_proba, score, windows)

ALL = "All"
LEVELS = {(False, False): "global", (False, True): "season",
          (True, False): "city", (True, True): "city+season"}
_lock = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ctx_labels(order: int) -> list[str]:
    """Human-readable label for every context code, in code order."""
    return [" -> ".join(c) for c in itertools.product(STATES, repeat=order)]


def encode(history) -> int:
    c = 0
    for s in history:
        c = c * K + STATES.index(s)
    return c


def _probs(vec) -> dict:
    return {s: round(float(v), 4) for s, v in zip(STATES, vec)}


# --------------------------------------------------------------------------
class Store:
    """Dataset + lazily fitted chains. `reload()` re-reads the source and invalidates."""

    def __init__(self):
        self.reload()

    def reload(self) -> dict:
        df = load(settings.data_csv)
        cities = sorted(df.city.unique())
        city_g = pd.Categorical(df.city, categories=cities).codes.astype(np.int64)
        ctx3, y, grp, dates = windows(df, settings.max_order, group=city_g * 4 + df.season.values)
        with _lock:
            self.df, self.cities = df, cities
            self.ctx = {o: ctx3 % (K ** o) for o in range(1, settings.max_order + 1)}
            self.y, self.grp, self.dates = y, grp, dates
            self.city_w, self.season_w = grp // 4, grp % 4
            self.month = pd.DatetimeIndex(dates).month.values - 1
            split = np.datetime64(settings.split)
            self.is_train, self.is_test = dates < split, dates >= split
            self.chains = {}
            self.loaded_at = now()
        return self.stats()

    def stats(self) -> dict:
        d = self.df
        return {
            "records": int(len(d)),
            "locations": self.cities,
            "states": list(STATES),
            "seasons": list(SEASONS),
            "span": [str(d.date.min().date()), str(d.date.max().date())],
            "split": settings.split,
            "train_windows": int(self.is_train.sum()),
            "test_windows": int(self.is_test.sum()),
            "state_mix": {s: round(float(v), 4) for s, v in
                          zip(STATES, np.bincount(d.state, minlength=K) / len(d))},
            "loaded_at": self.loaded_at,
        }

    # -- validation --------------------------------------------------------
    def check(self, location: str, season: str):
        if location != ALL and location not in self.cities:
            raise HTTPException(404, f"unknown location {location!r}; known: {self.cities}")
        if season != ALL and season not in SEASONS:
            raise HTTPException(404, f"unknown season {season!r}; known: {list(SEASONS)}")
        return location, season

    def level(self, location: str, season: str) -> str:
        return LEVELS[(location != ALL, season != ALL)]

    def group_index(self, location: str, season: str) -> int:
        c = self.cities.index(location) if location != ALL else 0
        s = SEASONS.index(season) if season != ALL else 0
        return {"global": 0, "season": s, "city": c,
                "city+season": c * 4 + s}[self.level(location, season)]

    def _groups(self, level: str):
        return {"global": (None, 1), "season": (self.season_w, 4),
                "city": (self.city_w, len(self.cities)),
                "city+season": (self.grp, len(self.cities) * 4)}[level]

    def slice_mask(self, location: str, season: str) -> np.ndarray:
        m = np.ones(len(self.y), bool)
        if location != ALL:
            m &= self.city_w == self.cities.index(location)
        if season != ALL:
            m &= self.season_w == SEASONS.index(season)
        return m

    # -- chains ------------------------------------------------------------
    def chain(self, order: int, level: str, fit_on: str = "all") -> MarkovChain:
        """Fitted chain, cached. fit_on='train' holds out the test period for evaluation."""
        key = (order, level, fit_on)
        with _lock:
            if key not in self.chains:
                m = self.is_train if fit_on == "train" else slice(None)
                g, n = self._groups(level)
                self.chains[key] = MarkovChain(order).fit(
                    self.ctx[order][m], self.y[m], None if g is None else g[m], n)
            return self.chains[key]

    # -- records -----------------------------------------------------------
    def _rows(self, location: str):
        return self.df if location == ALL else self.df[self.df.city.values == location]

    def records(self, location: str, start=None, end=None, limit=100, offset=0):
        d = self.df
        m = np.ones(len(d), bool) if location == ALL else (d.city.values == location)
        if start:
            m &= d.date.values >= np.datetime64(start)
        if end:
            m &= d.date.values <= np.datetime64(end)
        sub = d[m]
        rows = sub.iloc[offset:offset + limit]
        return int(len(sub)), [
            {"location": r.city, "date": str(r.date.date()), "state": STATES[r.state],
             "weather_code": int(r.weather_code), "temp_max": float(r.temp_max),
             "temp_min": float(r.temp_min), "precip": float(r.precip), "wind": float(r.wind)}
            for r in rows.itertuples()]

    def latest(self, location: str):
        d = self._rows(location)
        if not len(d):
            return None
        row = d[d.date.values == d.date.max()].iloc[-1]
        return {"location": row.city, "date": str(row.date.date()), "state": STATES[row.state],
                "weather_code": int(row.weather_code), "temp_max": float(row.temp_max),
                "temp_min": float(row.temp_min), "precip": float(row.precip),
                "wind": float(row.wind)}

    def history(self, location: str, order: int) -> list:
        """Last `order` observed states. For 'All', the modal state across cities per day."""
        d = self._rows(location)
        if location == ALL:
            daily = d.groupby("date").state.agg(lambda s: np.bincount(s, minlength=K).argmax())
            seq = daily.sort_index().values[-order:]
        else:
            seq = d.sort_values("date").state.values[-order:]
        return [STATES[int(s)] for s in seq]

    def last_date(self, location: str):
        return self._rows(location).date.max()

    def state_sequence(self, location: str, start=None, end=None, limit=2000):
        d = self._rows(location).sort_values("date")
        if start:
            d = d[d.date.values >= np.datetime64(start)]
        if end:
            d = d[d.date.values <= np.datetime64(end)]
        d = d.tail(limit)
        return {"location": location, "n": int(len(d)),
                "from": str(d.date.min().date()) if len(d) else None,
                "to": str(d.date.max().date()) if len(d) else None,
                "states": [STATES[s] for s in d.state.values]}


store = Store()


# --------------------------------------------------------------------------
# model registry: newest artifact per slice wins, mirrored to JSON for restarts
def _read_registry() -> list:
    f = settings.registry_file
    return json.loads(f.read_text()) if f.exists() else []


def _write_registry(reg: list) -> None:
    settings.registry_file.write_text(json.dumps(reg[-settings.registry_keep:], indent=1))


def artifact_id(location: str, season: str, order: int) -> str:
    return f"{location}|{season}|o{order}"


def train_model(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    """Fit the chain for this slice and store the artifact (a new version each call)."""
    location, season = store.check(location, season)
    level = store.level(location, season)
    mc = store.chain(order, level, "all")
    g = store.group_index(location, season)
    span = store.stats()["span"]
    art = {
        "id": artifact_id(location, season, order),
        "version": f"o{order}:{level}:{span[1]}:{store.loaded_at}",
        "location": location, "season": season, "order": order, "level": level,
        "states": list(STATES),
        "matrix": np.round(mc.P[g], 6).tolist(),
        "contexts": ctx_labels(order),
        "support": int(mc.counts[g].sum()),
        "trained_on": span,
        "created_at": now(),
    }
    with _lock:
        _write_registry(_read_registry() + [art])
    return art


def get_model(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    """Newest artifact for the slice that matches the loaded data; trains one if absent."""
    store.check(location, season)
    aid = artifact_id(location, season, order)
    for a in reversed(_read_registry()):
        if a["id"] == aid and a["version"].endswith(store.loaded_at):
            return a
    return train_model(location, season, order)


def list_models() -> list:
    keys = ("id", "version", "location", "season", "order", "level", "support",
            "trained_on", "created_at")
    return [{k: a[k] for k in keys} for a in reversed(_read_registry())]


def delete_model(location: str, season=None, order=None) -> int:
    reg = _read_registry()
    keep = [a for a in reg if not (a["location"] == location
                                   and (season is None or a["season"] == season)
                                   and (order is None or a["order"] == order))]
    removed = len(reg) - len(keep)
    if not removed:
        raise HTTPException(404, f"no stored model for location {location!r}")
    with _lock:
        _write_registry(keep)
    return removed


def steady_state(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    store.check(location, season)
    mc = store.chain(order, store.level(location, season), "all")
    ss = mc.steady_state(g=store.group_index(location, season))
    return {"location": location, "season": season, "order": order,
            "distribution": _probs(ss)}


def steady_state_all() -> dict:
    """Stationary distribution for every city (order-1, city-conditioned)."""
    mc = store.chain(1, "city", "all")
    return {"locations": store.cities,
            "distributions": [_probs(mc.steady_state(g=i)) for i in range(len(store.cities))]}


# --------------------------------------------------------------------------
# prediction
def _log(entry: dict) -> None:
    """Append a served prediction for later drift auditing."""
    # ponytail: plain JSONL append, trimmed on read. Swap for a table if this ever needs
    # concurrent writers or queries beyond "last N".
    with settings.log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_log(limit: int = 50) -> list:
    f = settings.log_file
    if not f.exists():
        return []
    lines = f.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines)]


def predict_next(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    """Next-day distribution starting from the most recent observed states."""
    location, season = store.check(location, season)
    hist = store.history(location, order)
    mc = store.chain(order, store.level(location, season), "all")
    p = mc.P[store.group_index(location, season), encode(hist)]
    as_of = store.last_date(location)
    out = {
        "location": location, "season": season,
        "model_version": get_model(location, season, order)["version"],
        "as_of": str(as_of.date()), "predicted_date": str((as_of + pd.Timedelta(days=1)).date()),
        "history": hist, "predicted_state": STATES[int(p.argmax())],
        "confidence": round(float(p.max()), 4), "probabilities": _probs(p),
        "observed": store.latest(location),
    }
    _log({"logged_at": now(), "location": location, "season": season,
          "predicted_date": out["predicted_date"], "predicted_state": out["predicted_state"],
          "probabilities": out["probabilities"], "model_version": out["model_version"],
          "actual_state": None})  # one day past the dataset, so unknowable by construction
    return out


def forecast(location: str = ALL, season: str = ALL, order: int = 1, days: int = 7,
             history=None, paths: int = 0) -> dict:
    """Exact day-by-day distributions plus a Monte-Carlo rollout over the same chain."""
    location, season = store.check(location, season)
    hist = list(history) if history else store.history(location, order)
    if len(hist) < order:
        raise HTTPException(400, f"order {order} needs {order} history states, got {len(hist)}")
    g = store.group_index(location, season)
    mc = store.chain(order, store.level(location, season), "all")
    codes = [STATES.index(s) for s in hist[-order:]]
    fc = mc.forecast(codes, days, g=g)
    n_paths = paths or settings.sim_paths
    sim = mc.simulate(codes, days, n_paths=n_paths, g=g)
    start = store.last_date(location)
    return {
        "location": location, "season": season,
        "label": f"{'All India' if location == ALL else location}, "
                 f"{'all seasons' if season == ALL else season}",
        "model_version": get_model(location, season, order)["version"],
        "history": hist[-order:], "paths": n_paths,
        "daily": [{"day": i + 1, "date": str((start + pd.Timedelta(days=i + 1)).date()),
                   "state": STATES[int(row.argmax())], "confidence": round(float(row.max()), 4),
                   "probabilities": _probs(row)} for i, row in enumerate(fc)],
        "simulation": {
            "any_storm": round(float((sim == 3).any(1).mean()), 4),
            "any_rain": round(float((sim >= 2).any(1).mean()), 4),
            "rain_within_3": round(float((sim[:, :min(3, days)] >= 2).any(1).mean()), 4),
            "wet_days": round(float((sim >= 2).sum(1).mean()), 2),
            "dry_tomorrow": round(float((sim[:, 0] <= 1).mean()), 4),
        },
    }


# --------------------------------------------------------------------------
# evaluation - always on chains fit on the training period only
def _eval_slice(location: str, season: str, order: int):
    mask = store.is_test & store.slice_mask(location, season)
    if mask.sum() == 0:
        raise HTTPException(404, "no held-out windows for this slice")
    mc = store.chain(order, store.level(location, season), "train")
    g = np.full(int(mask.sum()), store.group_index(location, season))
    return mask, mc.proba(store.ctx[order][mask], g), store.y[mask]


def accuracy(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    location, season = store.check(location, season)
    mask, p, y = _eval_slice(location, season, order)
    cm = confusion(p.argmax(1), y)
    tp = np.diag(cm)
    per_class = {}
    for i, s in enumerate(STATES):
        pr = float(tp[i] / cm[:, i].sum()) if cm[:, i].sum() else 0.0
        rc = float(tp[i] / cm[i].sum()) if cm[i].sum() else 0.0
        per_class[s] = {"precision": round(pr, 4), "recall": round(rc, 4),
                        "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
                        "support": int(cm[i].sum())}
    m = score(p, y)
    return {"location": location, "season": season, "order": order,
            "level": store.level(location, season), "n_test": int(mask.sum()),
            "accuracy": round(m["acc"], 4), "logloss": round(m["logloss"], 4),
            "brier": round(m["brier"], 4), "per_class": per_class}


def confusion_matrix(location: str = ALL, season: str = ALL, order: int = 1) -> dict:
    location, season = store.check(location, season)
    _, p, y = _eval_slice(location, season, order)
    cm = confusion(p.argmax(1), y)
    return {"location": location, "season": season, "order": order, "states": list(STATES),
            "counts": cm.tolist(),
            "row_normalised": np.round(cm / np.maximum(cm.sum(1, keepdims=True), 1), 4).tolist()}


def compare(location: str = ALL, season: str = ALL) -> dict:
    """Markov orders 1-3 for this slice against persistence and climatology baselines."""
    location, season = store.check(location, season)
    level = store.level(location, season)
    sl = store.slice_mask(location, season)
    mask, tr = store.is_test & sl, store.is_train & sl
    if mask.sum() == 0:
        raise HTTPException(404, "no held-out windows for this slice")
    y = store.y[mask]
    rows = {"persistence": persistence_proba(store.ctx[1][mask]),
            "climatology": climatology_proba(store.month[tr], store.y[tr], store.month[mask])}
    for o in range(1, settings.max_order + 1):
        mc = store.chain(o, level, "train")
        rows[f"markov-o{o}"] = mc.proba(store.ctx[o][mask],
                                        np.full(int(mask.sum()), store.group_index(location, season)))
    models = [{"model": n, **{k: round(v, 4) for k, v in score(p, y).items()}}
              for n, p in rows.items()]
    models.sort(key=lambda r: r["logloss"])
    return {"location": location, "season": season, "level": level, "split": settings.split,
            "n_test": int(mask.sum()), "models": models}
