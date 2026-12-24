"""Tables 21-25 and the common-rule response surface (Fig. 28)."""
from common import *

S = load_seasons()
rain, eto = mean_season(S)
tmean = ((S["tmin"] + S["tmax"]) / 2).mean(axis=0)


def summary(p, name="PSO", runs=C.RUNS, **kw):
    df = repeat(name, p, runs, **kw)[0]
    return dict(yield_t=df.yield_t.median(), water_m3=df.water_m3.median(),
                nue=df.nue.median(), violations=df.violations.median(),
                feasible=f"{int(df.feasible.sum())}/{runs}", fitness=df.fitness.median())


scen = {
    "Reference": Problem(rain, eto), "Rain -20%": Problem(0.8 * rain, eto),
    "Rain +20%": Problem(1.2 * rain, eto), "ETo -10%": Problem(rain, 0.9 * eto),
    "ETo +10%": Problem(rain, 1.1 * eto), "TAW -10%": Problem(rain, eto, taw=0.9 * C.TAW),
    "TAW +10%": Problem(rain, eto, taw=1.1 * C.TAW),
    "Water cap -30%": Problem(rain, eto, wmax=0.7 * C.W_MAX),
    "Water cap -50%": Problem(rain, eto, wmax=0.5 * C.W_MAX),
    "N cap -10%": Problem(rain, eto, fmax=0.9 * C.F_MAX),
    # Hargreaves temperature index: ETo proportional to (Tmean + 17.8)
    "Temperature +2C": Problem(rain, eto * (tmean + 19.8) / (tmean + 17.8))}
save(pd.DataFrame([dict(scenario=k, **summary(p)) for k, p in scen.items()]),
     "table21_scenarios")
save(pd.DataFrame([dict(cap_m3=c, **summary(Problem(rain, eto, wmax=c / 10), runs=10))
                   for c in (500, 1000, 1500, 2000, 2500, 3000, 3500)]), "table22_water_cap")
save(pd.DataFrame([dict(n_cap=c, **summary(Problem(rain, eto, fmax=float(c)), runs=10))
                   for c in (60, 90, 120, 150, 165, 180)]), "table23_n_cap")
save(pd.DataFrame([dict(weight=w, **summary(Problem(rain, eto, weight=float(w))))
                   for w in (0, 0.05, 0.5, 5, 50, 500)]), "table24_penalty")
save(pd.DataFrame([dict(evaluations=b, **{n: summary(Problem(rain, eto), n, budget=b)["fitness"]
                                          for n in ("PSO", "DE", "SSA-HHO")})
                   for b in (1000, 2500, 5050, 10000, 20000)]), "table25_budget")

p = Problem(rain, eto)
rows = []
for trig in np.linspace(0.05, 0.9, 35):
    for depth in np.linspace(5, 50, 19):
        r = p.evaluate(np.r_[np.full(4, trig), np.full(4, depth), C.N_DEMAND / C.ETA])
        rows.append(dict(trigger=trig, depth=depth, yield_t=r["yield_t"], water_m3=r["water_m3"]))
pd.DataFrame(rows).to_csv(C.RESULTS / "fig28_common_rule.csv", index=False)
