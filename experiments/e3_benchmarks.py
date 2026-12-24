"""Tables 15-16: shifted 30-D benchmark functions, and the shifted-sphere test."""
from common import *
from numba import njit


@njit
def sphere(z): return np.sum(z * z)
@njit
def rosenbrock(z):
    y = z + 1.0
    return np.sum(100 * (y[1:] - y[:-1] ** 2) ** 2 + (y[:-1] - 1) ** 2)
@njit
def rastrigin(z): return np.sum(z * z - 10 * np.cos(2 * np.pi * z) + 10)
@njit
def ackley(z):
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(z * z)))
            - np.exp(np.mean(np.cos(2 * np.pi * z))) + 20 + np.e)
@njit
def griewank(z):
    return np.sum(z * z) / 4000 - np.prod(np.cos(z / np.sqrt(np.arange(1.0, z.size + 1)))) + 1
@njit
def zakharov(z):
    s = np.sum(0.5 * np.arange(1.0, z.size + 1) * z)
    return np.sum(z * z) + s ** 2 + s ** 4


FUNCS = {"Sphere": (sphere, 100), "Rosenbrock": (rosenbrock, 30),
         "Rastrigin": (rastrigin, 5.12), "Ackley": (ackley, 32),
         "Griewank": (griewank, 600), "Zakharov": (zakharov, 10)}
D = 30

rows, curves = [], {}
for k, (fname, (fn, bound)) in enumerate(FUNCS.items()):
    cache = C.RESULTS / f"bench_{fname}.npz"
    if cache.exists():                      # resume an interrupted run
        saved = np.load(cache)
        rows += [dict(function=fname, algorithm=n, median_error=float(saved["e|" + n]))
                 for n in MAIN + ["SSA-HHO-C"]]
        curves.update({f"{fname}|{n}": saved["c|" + n] for n in MAIN + ["SSA-HHO-C"]})
        continue
    store = {}
    shift = np.random.default_rng(1000 + k).uniform(-0.8 * bound, 0.8 * bound, D)
    lb, ub = np.full(D, -float(bound)), np.full(D, float(bound))
    for name in MAIN + ["SSA-HHO-C"]:
        out = [optimize(name, lambda x: -fn(x - shift), lb, ub, s) for s in range(C.RUNS)]
        rows.append(dict(function=fname, algorithm=name,
                         median_error=np.median([-o[1] for o in out])))
        curves[f"{fname}|{name}"] = -np.median([o[2] for o in out], axis=0)
        store["e|" + name] = rows[-1]["median_error"]
        store["c|" + name] = curves[f"{fname}|{name}"]
    np.savez_compressed(cache, **store)
    print(fname, "done", flush=True)
save(pd.DataFrame(rows), "table15_16_benchmarks")
np.savez_compressed(C.RESULTS / "benchmark_curves.npz", **curves)

rows = []
lb, ub = np.full(D, -100.0), np.full(D, 100.0)
for name in ("SSA", "HHO", "SSA-HHO"):
    for offset in (0.0, 37.0):
        err = [-optimize(name, lambda x: -sphere(x - offset), lb, ub, s)[1] for s in range(C.RUNS)]
        rows.append(dict(algorithm=name, offset=offset, median_error=np.median(err)))
save(pd.DataFrame(rows), "fig15_shifted_sphere")
