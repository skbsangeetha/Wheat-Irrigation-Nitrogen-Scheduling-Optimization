"""Tables 17-20 and the trigger-anticipation study."""
from common import *
from wheatsched.reference import static_calendar, refill, dynamic_programming, STAGE_DOSES

S = load_seasons()
rain, eto = mean_season(S)
problem = Problem(rain, eto)

store = np.load(C.RESULTS / "runs_main.npz")
candidates = np.vstack([store[f"rule|{n}|x"] for n in MAIN])
best = candidates[np.argmax([problem(x) for x in candidates])]
np.save(C.RESULTS / "best_rule.npy", best)
opt = problem.evaluate(best)

stage_events = [int((opt["irrigation"][C.STAGE_OF_DAY == s] > 0).sum()) for s in range(4)]
stage_water = [10 * opt["irrigation"][C.STAGE_OF_DAY == s].sum() for s in range(4)]
save(pd.DataFrame(dict(stage=["Initial", "Development", "Mid", "Late"], trigger=best[:4],
                       depth_mm=best[4:8], n_dose=best[8:], events=stage_events,
                       water_m3=stage_water)), "table17_best_rule")

schedules = {"Static calendar": static_calendar(rain, eto), "Refill": refill(rain, eto),
             "Optimised rule": opt, "Dynamic programming": dynamic_programming(rain, eto)}
keys = ("yield_t", "water_m3", "events", "percolation", "violations")
save(pd.DataFrame([dict(schedule=n, **{k: r[k] for k in keys}) for n, r in schedules.items()]),
     "table18_reference")
np.savez(C.RESULTS / "reference_series.npz",
         **{f"{n}|{k}": r[k] for n, r in schedules.items() for k in ("irrigation", "depletion")})

fixed_depths = opt["irrigation"]
detail = []
for i, year in enumerate(C.YEARS):
    r, e = S["rain"][i], S["eto"][i]
    p = Problem(r, e)
    _, own = best_rule(p)
    _, held = best_rule(Problem(*mean_season(S, [j for j in range(10) if j != i])))
    res = {
        "Static calendar": static_calendar(r, e),
        "Fixed optimised depths": Problem(r, e, "series").evaluate(np.r_[fixed_depths, best[8:]]),
        "Fixed optimised rule": p.evaluate(best),
        "Rule re-optimised per season": p.evaluate(own),
        "Refill": refill(r, e),
        "Rule, season held out": p.evaluate(held),
        "Dynamic programming": dynamic_programming(r, e)}
    for factor in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70):
        x = held.copy()
        x[:4] *= factor
        res[f"Held out, triggers x{factor:.2f}"] = p.evaluate(x)
    for lead in range(1, 6):
        res[f"Held out, {lead}-day lead"] = Problem(r, e, lead=lead).evaluate(held)
    for name, v in res.items():
        detail.append(dict(year=year, strategy=name, yield_t=v["yield_t"],
                           water_m3=v["water_m3"], violations=v["violations"]))
    print("season", year, "done", flush=True)
detail = pd.DataFrame(detail)
detail.to_csv(C.RESULTS / "seasons_detail.csv", index=False)
save(detail.groupby("strategy", sort=False).agg(
    mean_yield=("yield_t", "mean"), min_yield=("yield_t", "min"),
    water_mean=("water_m3", "mean"), water_sd=("water_m3", "std"),
    violation_days=("violations", "mean")).reset_index(), "table19_seasons")
save(detail.pivot(index="year", columns="strategy", values="water_m3")[
    ["Fixed optimised rule", "Rule re-optimised per season", "Refill",
     "Dynamic programming"]].reset_index(), "table20_water_by_season")

# How much do the across-season results depend on which near-optimal rule is used?
rows = []
for name in ("PSO", "DE"):
    for seed, x in enumerate(store[f"rule|{name}|x"]):
        res = [Problem(S["rain"][i], S["eto"][i]).evaluate(x) for i in range(10)]
        avg = problem.evaluate(x)
        rows.append(dict(optimizer=name, seed=seed, fitness=avg["fitness"],
                         events=avg["events"], water_m3=avg["water_m3"],
                         season_violation_days=np.mean([r["violations"] for r in res]),
                         season_water_m3=np.mean([r["water_m3"] for r in res])))
eq = pd.DataFrame(rows)
eq.to_csv(C.RESULTS / "near_optimal_rules.csv", index=False)
save(eq.drop(columns=["optimizer", "seed"]).describe().loc[["min", "50%", "max"]]
     .rename_axis("statistic").reset_index(), "near_optimal_spread")
