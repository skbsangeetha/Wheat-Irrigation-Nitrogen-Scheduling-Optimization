"""Tables 6-11: both encodings, nine optimizers, random search, statistics."""
from common import *
from wheatsched.stats import friedman_ranks, pairwise

seasons = load_seasons()
rain, eto = mean_season(seasons)

save(pd.DataFrame({"sowing_year": C.YEARS, "rain_mm": seasons["rain"].sum(1).round(1),
                   "eto_mm": seasons["eto"].sum(1).round(1)}), "table02_weather")

allrows, store = [], {}
for enc in ("daily", "rule"):
    problem = Problem(rain, eto, encoding=enc)
    for name in MAIN + (["RANDOM"] if enc == "rule" else []):
        df, xs, hist = repeat(name, problem)
        allrows.append(df.assign(algorithm=name, encoding=enc))
        store[f"{enc}|{name}|x"], store[f"{enc}|{name}|h"] = xs, hist
        print(enc, name, round(df.fitness.median(), 3), flush=True)
runs = pd.concat(allrows, ignore_index=True)
runs.to_csv(C.RESULTS / "runs_main.csv", index=False)
np.savez_compressed(C.RESULTS / "runs_main.npz", **store)

g = runs.groupby(["encoding", "algorithm"], sort=False)
save(g.agg(feasible_runs=("feasible", "sum"), median_fitness=("fitness", "median"))
     .reset_index(), "table06_encodings")
rule = runs[runs.encoding == "rule"].assign(
    success=lambda d: d.feasible & (d.yield_t > 5.5)).groupby("algorithm", sort=False)
save(rule.agg(best=("yield_t", "max"), mean=("yield_t", "mean"), worst=("yield_t", "min"),
              std=("yield_t", "std"), success_pct=("success", lambda s: 100 * s.mean()))
     .reset_index(), "table07_yield")
save(rule[["water_m3", "nitrogen", "nue", "convergence", "time_s"]].median().reset_index(),
     "table08_resources")

ranks = {}
for enc in ("daily", "rule"):
    table = runs[(runs.encoding == enc) & runs.algorithm.isin(MAIN)].pivot(
        index="seed", columns="algorithm", values="fitness")[MAIN]
    ranks[enc], chi2, p, cd = friedman_ranks(table)
    print(f"{enc}: Friedman chi2={chi2:.1f} p={p:.2e} Nemenyi CD={cd:.2f}")
    if enc == "rule":
        save(pairwise(table, "PSO"), "table10_pso_pairwise")
        save(pairwise(table, "SSA-HHO"), "table11_ssahho_pairwise")
save(pd.DataFrame(ranks).rename_axis("algorithm").reset_index(), "table09_ranks")
