"""Reproduce the Team Bike Demand paper from the UCI daily records."""
from pathlib import Path
import hashlib
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED, REPS, BLOCK = 2026, 10000, 7
WINDOWS = [(365, 456), (456, 547), (547, 639), (639, 731)]
WEATHER = ["weathersit", "temp", "hum", "windspeed"]
# Inclusive calendar windows from the original project. See README for sources.
EVENTS = {
    "cherry": [("2011-03-26", "2011-04-10"), ("2012-03-20", "2012-04-27")],
    "folklife": [("2011-06-30", "2011-07-04"), ("2011-07-07", "2011-07-11"),
                 ("2012-06-27", "2012-07-01"), ("2012-07-04", "2012-07-08")]
}


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10f")
    print("\n" + name + "\n" + frame.to_string(index=False, float_format="{:.2f}".format))
    return frame


def load_days():
    path = ROOT / "day.csv"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert digest == "537e98e2c8b8f53e3094d953f847788b1dc224764a4a1e538b3e1ec4e30dac8a", "Verify day.csv"
    print("SHA-256 (LF)", digest)
    d = pd.read_csv(path)
    assert d.shape == (731, 16)
    print("Raw rows and columns", d.shape, "missing cells", d.isna().sum().sum())
    assert not d.isna().any().any()
    d["dteday"] = pd.to_datetime(d.dteday, format="%Y-%m-%d", errors="raise")
    print("Parsed dates", len(d), "duplicate dates", d.dteday.duplicated().sum())
    d = d.sort_values("dteday").reset_index(drop=True)
    assert pd.DatetimeIndex(d.dteday).equals(pd.date_range("2011-01-01", "2012-12-31"))
    assert (d.casual + d.registered == d.cnt).all()
    d["elapsed_days"] = (d.dteday - d.dteday.min()).dt.days
    for name, ranges in EVENTS.items():
        d[name] = np.logical_or.reduce([d.dteday.between(a, b) for a, b in ranges]).astype(int)
    print("Sorted, checked, derived", len(d), "removed", 731 - len(d))
    parts = {"All": d, "Training": d.iloc[:547], "Validation": d.iloc[547:639],
             "Development": d.iloc[:639], "Test": d.iloc[639:]}
    parts.update({f"Weather {k}": g for k, g in d.groupby("weathersit")})
    save("summary", [dict(group=k, days=len(g), mean=g.cnt.mean(), sd=g.cnt.std(),
                          median=g.cnt.median(), minimum=g.cnt.min(), maximum=g.cnt.max(),
                          cherry=g.cherry.sum(), folklife=g.folklife.sum())
                     for k, g in parts.items()])
    return d


def predict(train, future, method, weather=(), events=False):
    """Each fit gets fresh preprocessing, with an explicit predictor allowlist."""
    cats = ["mnth", "weekday"] + [x for x in weather if x == "weathersit"]
    nums = ["holiday", "workingday", "elapsed_days"] + [x for x in weather if x != "weathersit"]
    if events:
        nums.extend(EVENTS)
    features = cats + nums
    assert train.dteday.max() < future.dteday.min()
    assert not set(features).intersection({"cnt", "registered", "casual"})
    transform = ColumnTransformer([
        ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), cats),
        ("numbers", StandardScaler(), nums)])
    reg = LinearRegression() if method == "LR" else GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1, loss="squared_error", random_state=SEED)
    pipe = make_pipeline(transform, reg)
    pipe.fit(train[features], train.cnt)
    return pipe.predict(future[features])


def indices(n, block=BLOCK):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - block + 1, size=(REPS, (n + block - 1) // block))
    return (starts[:, :, None] + np.arange(block)).reshape(REPS, -1)[:, :n]


def score(error, metric):
    if metric == "MAE":
        return np.abs(error).mean(axis=-1)
    return np.sqrt(np.square(error).mean(axis=-1))


def compare(y, base, candidate, idx, metric="MAE"):
    """Positive gains favor the candidate. Keep dates paired for each draw."""
    a, b = y - base, y - candidate
    s, t = score(a, metric), score(b, metric)
    u, v = score(a[idx], metric), score(b[idx], metric)
    lo, hi = np.percentile(u - v, [2.5, 97.5])
    pl, ph = np.percentile(100 * (u - v) / u, [2.5, 97.5])
    return dict(metric=metric, base=s, candidate=t, gain=s-t, low=lo, high=hi,
                pct=100*(s-t)/s, pct_low=pl, pct_high=ph)


def main():
    OUT.mkdir(exist_ok=True)
    print("Python", platform.python_version(), "sklearn", sklearn.__version__,
          "numpy", np.__version__, "pandas", pd.__version__, "matplotlib", matplotlib.__version__)
    print("Seed, replications, block length", SEED, REPS, BLOCK)
    d = load_days()
    comparisons, extras, diagnostics, daily = [], [], [], []
    for q, (start, end) in enumerate(WINDOWS, 1):
        train, future = d.iloc[:start], d.iloc[start:end]
        y = future.cnt.to_numpy()
        idx = indices(len(y))
        preds = {}
        for method in ("LR", "GB"):
            base = predict(train, future, method)
            full = predict(train, future, method, WEATHER)
            preds[method+"_C"], preds[method+"_W"] = base, full
            for metric in ("MAE", "RMSE"):
                comparisons.append(dict(quarter=q, train=start, days=len(y), model=method,
                                        **compare(y, base, full, idx, metric)))
            if q == 3:
                # The held-out quarter is excluded from all feature diagnostics.
                for x in WEATHER:
                    reduced = predict(train, future, method, [k for k in WEATHER if k != x])
                    extras.append(dict(model=method, contrast="drop_"+x,
                                       **compare(y, reduced, full, idx)))
                event = predict(train, future, method, WEATHER, True)
                extras.append(dict(model=method, contrast="add_events",
                                   **compare(y, full, event, idx)))
            if q == 4:
                for length in (3, 7, 14):
                    diagnostics.append(dict(block=length, contrast=method,
                                            **compare(y, base, full, indices(len(y), length))))
        daily.append(pd.DataFrame(dict(date=future.dteday, quarter=q, actual=y, **preds)))
        if q == 4:
            for length in (3, 7, 14):
                diagnostics.append(dict(block=length, contrast="LR_W_to_GB_W",
                                        **compare(y, preds["LR_W"], preds["GB_W"], indices(len(y), length))))
            diagnostics.append(dict(block=BLOCK, contrast="LR_C_to_GB_W",
                                    **compare(y, preds["LR_C"], preds["GB_W"], idx)))
    daily = pd.concat(daily, ignore_index=True)
    daily.to_csv(OUT / "predictions.csv", index=False, float_format="%.10f")
    scores = save("weather", comparisons)
    save("exploratory", extras)
    checks = save("paired_checks", diagnostics)
    print("Positive validation MAE gains", (scores.query("quarter < 4 and metric == 'MAE'").gain > 0).sum(), "of 6")
    assert len(daily) == 366 and not daily.isna().any().any()
    print("Lowest test count and corresponding predictions")
    print(daily.loc[daily.actual.idxmin()].to_string())
    figures(scores, checks, daily)


def figures(scores, checks, daily):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#89949e",
                         "axes.linewidth": .6, "pdf.fonttype": 42})
    teal, navy, rust = "#00756e", "#1d4268", "#9f4217"

    def export(fig, name):
        fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
        fig.savefig(OUT / (name + ".png"), dpi=400)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 1.64))
    fig.subplots_adjust(left=.32, right=.96, bottom=.30, top=.96)
    ax.axvline(0, color="#585858", ls="--", lw=.9)
    limits = checks[checks.block == BLOCK].iloc[:3]
    for y, (_, r), color in zip([2, 1, 0], limits.iterrows(), [navy, teal, rust]):
        ax.errorbar(r.pct, y, xerr=[[r.pct-r.pct_low], [r.pct_high-r.pct]],
                    fmt="o", ms=4, color=color, lw=1.6, capsize=3)
        ax.text(r.pct, y+.20, f"{r.pct:.2f}%", ha="center", color=color, weight="bold")
    ax.set(yticks=[2,1,0], yticklabels=["Weather · LR", "Weather · GB", "GB vs. LR · W"],
           xlim=(-20, 72), ylim=(-.45, 2.65), xticks=[-20, 0, 20, 40, 60],
           xlabel="Reduction in test MAE (%)")
    ax.tick_params(length=0, pad=3)
    export(fig, "fig1_effects")

    fig, ax = plt.subplots(figsize=(3.5, 1.93))
    fig.subplots_adjust(left=.145, right=.935, bottom=.175, top=.81)
    q4 = daily[daily.quarter == 4].reset_index(drop=True)
    for key, label, color, ls in [("actual","Observed","#232323","-"),
                                  ("GB_C","Calendar",rust,"--"),("GB_W","With weather",teal,"-")]:
        ax.plot(q4.index, q4[key], label=label, color=color, lw=1.05, linestyle=ls)
    ax.set(xticks=[0,31,61,91], xticklabels=["Oct 1","Nov 1","Dec 1","Dec 31"],
           yticks=[0, 2000, 4000, 6000, 8000], xlim=(-1,94), ylim=(0,9400))
    ax.tick_params(length=0, pad=2)
    ax.grid(axis="y", lw=.4, color="#dce1e5")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.48,1.00),frameon=False,
              handlelength=1.45, columnspacing=.85, handletextpad=.38, fontsize=7.3)
    export(fig, "fig2_daily")

    fig, ax = plt.subplots(figsize=(3.5, 1.94))
    fig.subplots_adjust(left=.15, right=.97, top=.84, bottom=.18)
    ax.axhline(0, color="#585858",lw=.8,ls="--")
    for method, dx, color, shape in [("LR",-.09,navy,"o"), ("GB",.09,teal,"s")]:
        r = scores[(scores.metric == "MAE") & (scores.model == method)]
        ax.errorbar(r.quarter+dx, r.pct, yerr=[r.pct-r.pct_low,r.pct_high-r.pct],
                    fmt=shape, color=color,ms=4,lw=1.4, capsize=3, label=method)
    ax.axvline(3.5, color="#8e989e", lw=.7)
    ax.set(xticks=[1,2,3,4], xticklabels=["Q1","Q2","Q3","Q4 test"], xlim=(.55,4.55))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.grid(axis="y",lw=.4, color="#dce1e5")
    ax.tick_params(length=0)
    ax.legend(ncol=2, loc="lower center",bbox_to_anchor=(.5,.95),frameon=False)
    export(fig, "fig3_quarters")


if __name__ == "__main__":
    main()


