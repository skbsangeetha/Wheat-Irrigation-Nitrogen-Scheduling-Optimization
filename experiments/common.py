import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheatsched import config as C                      # noqa: E402
from wheatsched.model import Problem                    # noqa: E402
from wheatsched.optimizers import optimize, MAIN        # noqa: E402
from wheatsched.weather import load_seasons, mean_season  # noqa: E402

C.RESULTS.mkdir(exist_ok=True)


def repeat(name, problem, runs=C.RUNS, func=None, **kw):
    """Repeated runs with seeds 0..runs-1. Returns (records, xs, histories)."""
    records, xs, hist = [], [], []
    for seed in range(runs):
        start = time.perf_counter()
        x, f, h = optimize(name, func or problem, problem.lb, problem.ub, seed, **kw)
        elapsed = time.perf_counter() - start
        r = problem.evaluate(x)
        r.pop("irrigation"), r.pop("depletion")
        conv = int(np.argmax(np.abs(h - h[-1]) <= 0.001 * abs(h[-1]))) + 1
        records.append(dict(r, seed=seed, convergence=conv, time_s=elapsed))
        xs.append(x), hist.append(h)
    return pd.DataFrame(records), np.array(xs), np.array(hist)


def best_rule(problem, runs=C.RUNS):
    df, xs, _ = repeat("PSO", problem, runs)
    return df, xs[df.fitness.argmax()]


def save(df, name, **kw):
    df.to_csv(C.RESULTS / f"{name}.csv", index=kw.get("index", False))
    print(f"\n== {name} ==\n{df.to_string(index=kw.get('index', False))}")
