"""Markov-chain weather prediction on Indian daily weather (10 cities, 2000-2024).

State = discretised WMO weather code. Everything is vectorised: transition counting
is a single np.bincount, multi-step forecasting is exact matrix propagation over the
context space, and simulation loops only over the horizon (not over paths).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

STATES = ("Sunny", "Cloudy", "Rainy", "Stormy")
K = len(STATES)
SEASONS = ("Winter", "Summer", "Monsoon", "Post-monsoon")  # DJF / MAM / JJAS / ON

# WMO code -> state.  0-1 clear, 2-3 cloudy/overcast, 51-61 drizzle & light rain,
# 63-65 moderate & heavy rain (the closest thing to "stormy" this data carries).
_WMO = {0: 0, 1: 0, 2: 1, 3: 1, 51: 2, 53: 2, 55: 2, 61: 2, 63: 3, 65: 3}
_SEASON_OF_MONTH = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 0])  # index by month 1..12


def load(path=ROOT / "data/raw/india_2000_2024_daily_weather.csv") -> pd.DataFrame:
    """Load + clean. Adds `state`, `season`, and `link` (row continues the previous day).

    Temperature/precip/wind ride along unused by the chain; the API surfaces them as
    observed conditions next to a prediction.
    """
    cols = {"temperature_2m_max": "temp_max", "temperature_2m_min": "temp_min",
            "precipitation_sum": "precip", "wind_speed_10m_max": "wind"}
    df = pd.read_csv(path, usecols=["city", "date", "weather_code", *cols], parse_dates=["date"]).rename(columns=cols)
    unknown = set(df.weather_code.unique()) - _WMO.keys()
    if unknown:
        raise ValueError(f"unmapped WMO codes: {sorted(unknown)}")
    df = df.drop_duplicates(["city", "date"]).sort_values(["city", "date"], ignore_index=True)
    df["state"] = df.weather_code.map(_WMO).astype(np.int64)
    df["season"] = _SEASON_OF_MONTH[df.date.dt.month.values]
    same_city = df.city.values[1:] == df.city.values[:-1]
    next_day = np.diff(df.date.values).astype("timedelta64[D]").astype(int) == 1
    df["link"] = np.r_[False, same_city & next_day]  # False = gap, don't count a transition
    return df


def windows(df: pd.DataFrame, order: int, group: np.ndarray | None = None):
    """Every fully contiguous (order+1)-day window -> (context code, next state, group, target date)."""
    s, link = df.state.values, df.link.values
    n = len(s)
    ctx = np.zeros(n - order, dtype=np.int64)
    for j in range(order):
        ctx = ctx * K + s[j:n - order + j]
    cs = np.concatenate(([0], np.cumsum(link)))
    ok = (cs[order + 1:] - cs[1:n - order + 1]) == order  # all `order` links inside the window
    g = np.zeros(n - order, dtype=np.int64) if group is None else group[order:]
    return ctx[ok], s[order:][ok], g[ok], df.date.values[order:][ok]


class MarkovChain:
    """Order-N chain, optionally one matrix per group (city, season, ...).

    Groups are smoothed toward the pooled matrix rather than toward uniform, so a
    thin season/city slice degrades to the global pattern instead of to noise.
    """

    def __init__(self, order: int = 1, alpha: float = 1.0):
        self.order, self.alpha, self.m = order, alpha, K ** order

    def fit(self, ctx, nxt, g=None, n_groups=1):
        g = np.zeros_like(ctx) if g is None else g
        flat = np.bincount(g * self.m * K + ctx * K + nxt, minlength=n_groups * self.m * K)
        self.counts = flat.reshape(n_groups, self.m, K)
        pooled = self.counts.sum(0) + 1e-9
        pooled = pooled / pooled.sum(1, keepdims=True)
        p = self.counts + self.alpha * pooled  # empirical-Bayes prior, not flat Laplace
        self.P = p / p.sum(2, keepdims=True)
        return self

    def proba(self, ctx, g=None):
        return self.P[np.zeros_like(ctx) if g is None else g, ctx]

    def predict(self, ctx, g=None):
        return self.proba(ctx, g).argmax(1)

    # -- multi-step -------------------------------------------------------
    def _context_matrix(self, g=0):
        """(m,m) transition matrix on contexts: (s1..sn) -> (s2..sn,s')."""
        T = np.zeros((self.m, self.m))
        shift = (np.arange(self.m) % (K ** (self.order - 1))) * K
        T[np.arange(self.m)[:, None], shift[:, None] + np.arange(K)] = self.P[g]
        return T

    def forecast(self, history, horizon, g=0):
        """Exact P(state) for each of the next `horizon` days. history = last `order` states."""
        c = 0
        for s in history[-self.order:]:
            c = c * K + s
        T = self._context_matrix(g)
        v = np.zeros(self.m)
        v[c] = 1.0
        out = np.empty((horizon, K))
        last_digit = np.arange(self.m) % K
        for h in range(horizon):
            v = v @ T
            out[h] = np.bincount(last_digit, weights=v, minlength=K)
        return out

    def steady_state(self, g=0, iters=2000):
        """Long-run share of each weather type (power iteration on the context chain)."""
        T = self._context_matrix(g)
        v = np.full(self.m, 1.0 / self.m)
        for _ in range(iters):
            v_new = v @ T
            if np.abs(v_new - v).sum() < 1e-15:
                v = v_new
                break
            v = v_new
        return np.bincount(np.arange(self.m) % K, weights=v, minlength=K)

    def simulate(self, history, horizon, n_paths=10_000, g=0, seed=0):
        """Monte-Carlo rollout. Vectorised over paths; loops only over the horizon."""
        rng = np.random.default_rng(seed)
        c = 0
        for s in history[-self.order:]:
            c = c * K + s
        cum = self.P[g].cumsum(1)
        ctx = np.full(n_paths, c)
        paths = np.empty((n_paths, horizon), dtype=np.int8)
        for h in range(horizon):
            nxt = (cum[ctx] < rng.random(n_paths)[:, None]).sum(1)
            paths[:, h] = nxt
            ctx = (ctx % (K ** (self.order - 1))) * K + nxt
        return paths


# -- evaluation -----------------------------------------------------------
def score(proba, y) -> dict:
    p = np.clip(proba, 1e-12, None)
    hit = np.eye(K)[y]
    return {
        "acc": float((proba.argmax(1) == y).mean()),
        "logloss": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "brier": float(((proba - hit) ** 2).sum(1).mean()),
    }


def confusion(pred, y):
    return np.bincount(y * K + pred, minlength=K * K).reshape(K, K)


def persistence_proba(ctx):
    """Baseline: tomorrow == today (today is the low digit of the context code)."""
    return np.eye(K)[ctx % K]


def climatology_proba(train_month, train_y, test_month):
    """Baseline: per-month marginal distribution."""
    c = np.bincount(train_month * K + train_y, minlength=12 * K).reshape(12, K) + 1.0
    return (c / c.sum(1, keepdims=True))[test_month]


def demo():
    """Self-check on a synthetic chain with a known transition matrix."""
    true_P = np.array([[.7, .2, .1, .0], [.3, .4, .2, .1], [.1, .3, .4, .2], [.1, .2, .3, .4]])
    rng = np.random.default_rng(7)
    n = 300_000
    cum = true_P.cumsum(1)
    s = np.empty(n, dtype=np.int64)
    s[0] = 0
    u = rng.random(n)
    for i in range(1, n):
        s[i] = (cum[s[i - 1]] < u[i]).sum()
    df = pd.DataFrame({"state": s, "link": True, "date": np.arange(n)})
    ctx, nxt, g, _ = windows(df, 1)
    mc = MarkovChain(1).fit(ctx, nxt)
    assert np.abs(mc.P[0] - true_P).max() < 0.01, mc.P[0]

    # steady state must match the empirical marginal and the long-horizon forecast
    ss = mc.steady_state()
    assert np.abs(ss - np.bincount(s, minlength=K) / n).max() < 0.01, ss
    assert np.abs(mc.forecast([0], 400)[-1] - ss).max() < 1e-6

    # 1-step forecast == the matrix row; simulation must agree with the exact answer
    assert np.abs(mc.forecast([2], 1)[0] - mc.P[0, 2]).max() < 1e-12
    sim = mc.simulate([2], 3, n_paths=200_000)
    assert np.abs(np.bincount(sim[:, 2], minlength=K) / 200_000 - mc.forecast([2], 3)[2]).max() < 0.01

    # order-2 windows must skip broken links
    df2 = pd.DataFrame({"state": np.array([0, 1, 2, 3, 0, 1]), "link": [False, True, True, False, True, True],
                        "date": np.arange(6)})
    ctx2, nxt2, _, _ = windows(df2, 2)
    assert ctx2.tolist() == [0 * K + 1, 3 * K + 0] and nxt2.tolist() == [2, 1], (ctx2, nxt2)

    # order-2 forecast at h=1 must equal the fitted row for that context
    mc2 = MarkovChain(2).fit(*windows(df, 2)[:2])
    assert np.abs(mc2.forecast([1, 2], 1)[0] - mc2.P[0, 1 * K + 2]).max() < 1e-12

    assert score(np.eye(K)[[0, 1]], np.array([0, 1]))["acc"] == 1.0
    print("weather_markov: all checks passed")


if __name__ == "__main__":
    demo()
