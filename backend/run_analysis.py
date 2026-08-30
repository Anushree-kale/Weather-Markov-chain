"""Milestones 1-5: build the chains, evaluate them, plot. No UI.

Everything is scored on the SAME set of test rows (order-3 contiguous windows,
target date >= 2019) so the model comparison is apples-to-apples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from weather_markov import (K, SEASONS, STATES, MarkovChain, climatology_proba,
                            confusion, load, persistence_proba, score, windows)

from weather_markov import ROOT

OUT = str(ROOT / "outputs")
SPLIT = np.datetime64("2019-01-01")
MAX_ORDER = 3


def bar(ax, mat, title, xt=STATES, yt=STATES):
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=max(0.6, mat.max()))
    ax.set_xticks(range(len(xt)), xt, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(yt)), yt, fontsize=8)
    ax.set_title(title, fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] > 0.45 else "black")
    return im


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    df = load()
    cities = sorted(df.city.unique())
    city_code = pd.Categorical(df.city, categories=cities).codes.astype(np.int64)
    df["month"] = df.date.dt.month.values - 1

    print(f"rows={len(df):,}  cities={len(cities)}  {df.date.min().date()} -> {df.date.max().date()}")
    print("state mix:", {s: f"{v:.1%}" for s, v in
                         zip(STATES, np.bincount(df.state, minlength=K) / len(df))})

    # ---- one shared window set (order 3); lower orders slice off its low digits
    ctx3, y, grp, dates = windows(df, MAX_ORDER, group=city_code * 4 + df.season.values)
    city_g, season_g = grp // 4, grp % 4
    month = pd.DatetimeIndex(dates).month.values - 1
    ctx = {o: ctx3 % (K ** o) for o in (1, 2, 3)}
    tr, te = dates < SPLIT, dates >= SPLIT
    print(f"train windows={tr.sum():,}  test windows={te.sum():,}  (split {SPLIT})")

    # ---- models --------------------------------------------------------
    models = {}
    for o in (1, 2, 3):
        models[f"markov-o{o}"] = (MarkovChain(o).fit(ctx[o][tr], y[tr]), ctx[o], None)
    models["markov-o1 +city"] = (MarkovChain(1).fit(ctx[1][tr], y[tr], city_g[tr], len(cities)),
                                 ctx[1], city_g)
    models["markov-o1 +season"] = (MarkovChain(1).fit(ctx[1][tr], y[tr], season_g[tr], 4), ctx[1], season_g)
    models["markov-o1 +city+season"] = (MarkovChain(1).fit(ctx[1][tr], y[tr], grp[tr], len(cities) * 4),
                                        ctx[1], grp)
    models["markov-o2 +city+season"] = (MarkovChain(2).fit(ctx[2][tr], y[tr], grp[tr], len(cities) * 4),
                                        ctx[2], grp)

    probas = {"persistence": persistence_proba(ctx[1]),
              "climatology": climatology_proba(month[tr], y[tr], month)}
    for name, (mc, c, g) in models.items():
        probas[name] = mc.proba(c, g)

    # logistic-regression baseline: same information, different functional form
    X = np.column_stack([np.eye(K)[ctx[1]], np.eye(K)[ctx[2] // K], np.eye(len(cities))[city_g],
                         np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)])
    lr = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    probas["logistic-reg"] = lr.predict_proba(X)

    rows = [dict(model=n, **score(p[te], y[te])) for n, p in probas.items()]
    res = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    # train scores too, to expose higher-order overfitting
    res["train_acc"] = [score(probas[n][tr], y[tr])["acc"] for n in res.model]
    print("\n=== held-out (2019-2024) next-day scores ===")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res.to_csv(f"{OUT}/model_scores.csv", index=False)

    best = res.model.iloc[0]
    cm = confusion(probas[best][te].argmax(1), y[te])
    print(f"\nconfusion ({best}, rows=true, cols=pred):\n",
          pd.DataFrame(cm, index=STATES, columns=STATES))

    # ---- steady state --------------------------------------------------
    mc_city = models["markov-o1 +city"][0]
    ss = np.array([mc_city.steady_state(g=i) for i in range(len(cities))])
    emp = np.array([np.bincount(y[tr & (city_g == i)], minlength=K) / (tr & (city_g == i)).sum()
                    for i in range(len(cities))])  # train period, same data the chain saw
    print(f"\nsteady-state vs empirical, max abs error: {np.abs(ss - emp).max():.4f}")

    # ---- multi-day horizon ---------------------------------------------
    mc1 = models["markov-o1"][0]
    Ph, horizons = np.eye(K), range(1, 15)
    curve = {"markov-o1": [], "persistence": [], "climatology": []}
    for h in horizons:
        Ph = Ph @ mc1.P[0]
        c_h, y_h, _, d_h = windows(df, h)
        m_h = pd.DatetimeIndex(d_h).month.values - 1
        te_h = d_h >= SPLIT
        start = c_h[te_h] // (K ** (h - 1))
        curve["markov-o1"].append(score(Ph[start], y_h[te_h])["acc"])
        curve["persistence"].append((start == y_h[te_h]).mean())
        curve["climatology"].append(score(climatology_proba(month[tr], y[tr], m_h[te_h]),
                                          y_h[te_h])["acc"])
    print("\nhorizon accuracy (day 1 / 3 / 7 / 14):")
    for k, v in curve.items():
        print(f"  {k:12s} " + "  ".join(f"{v[i]:.3f}" for i in (0, 2, 6, 13)))

    # ---- Monte-Carlo rollout example -----------------------------------
    mum = cities.index("Mumbai")
    mc_cs = models["markov-o1 +city+season"][0]
    paths = mc_cs.simulate([STATES.index("Sunny")], 10, n_paths=20_000, g=mum * 4 + 2)
    print("\nMumbai, monsoon, 10-day rollout from Sunny (20k paths):")
    print("  P(>=1 stormy day) =", f"{(paths == 3).any(1).mean():.3f}",
          " mean rainy+stormy days =", f"{(paths >= 2).sum(1).mean():.2f}")

    # ---- plots ---------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    bar(axes[0], mc1.P[0], "All India (order 1)")
    mc_s = models["markov-o1 +season"][0]
    for i, s in enumerate(SEASONS):
        bar(axes[i + 1], mc_s.P[i], s)
    fig.suptitle("P(tomorrow | today)")
    fig.tight_layout(); fig.savefig(f"{OUT}/transition_matrices.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(cities))
    for i, s in enumerate(STATES):
        ax.bar(x + i * .2 - .3, ss[:, i], .2, label=s)
    ax.set_xticks(x, cities, rotation=45, ha="right")
    ax.set_ylabel("long-run share"); ax.legend(fontsize=8)
    ax.set_title("Stationary distribution per city (order-1 chain)")
    fig.tight_layout(); fig.savefig(f"{OUT}/steady_state.png", dpi=140); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for k, v in curve.items():
        a1.plot(list(horizons), v, marker="o", ms=3, label=k)
    a1.set_xlabel("days ahead"); a1.set_ylabel("accuracy"); a1.legend(); a1.grid(alpha=.3)
    a1.set_title("Forecast skill decay (2019-2024 held out)")
    f = mc1.forecast([STATES.index("Stormy")], 14)
    for i, s in enumerate(STATES):
        a2.plot(range(1, 15), f[:, i], marker="o", ms=3, label=s)
    for i, v in enumerate(mc1.steady_state()):
        a2.axhline(v, color=f"C{i}", ls=":", lw=1)
    a2.set_xlabel("days ahead"); a2.set_ylabel("P(state)"); a2.legend(fontsize=8); a2.grid(alpha=.3)
    a2.set_title("Convergence to steady state (start = Stormy)")
    fig.tight_layout(); fig.savefig(f"{OUT}/horizon.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bar(ax, cm / cm.sum(1, keepdims=True), f"Confusion, row-normalised\n{best}")
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    fig.tight_layout(); fig.savefig(f"{OUT}/confusion.png", dpi=140); plt.close(fig)
    print(f"\nplots -> {OUT}/")


if __name__ == "__main__":
    main()
