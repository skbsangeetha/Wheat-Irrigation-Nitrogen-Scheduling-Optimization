"""Tables 12-14: switch point, order, mirrored variables, centred variant."""
from common import *

rain, eto = mean_season(load_seasons())
rule, daily = Problem(rain, eto, "rule"), Problem(rain, eto, "daily")

rows = []
for label, share, rev in [(f"{int(s*100)}% SSA", s, False) for s in
                          (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0)] + [("HHO then SSA", 0.8, True)]:
    df, _, _ = repeat("SSA-HHO", rule, share=share, reverse=rev)
    rows.append(dict(variant=label, fitness=df.fitness.median(),
                     yield_t=df.yield_t.median(), water_m3=df.water_m3.median()))
save(pd.DataFrame(rows), "table12_switch_point")

rows = []
for name in ("SSA", "HHO", "SSA-HHO", "GWO", "PSO"):
    row = {"algorithm": name}
    for label, p in (("daily", daily), ("rule", rule)):
        row[label] = repeat(name, p)[0].fitness.median()
        total = p.lb + p.ub
        row[label + "_mirrored"] = np.median(
            [optimize(name, lambda x: p(total - x), p.lb, p.ub, s)[1] for s in range(C.RUNS)])
    rows.append(row)
save(pd.DataFrame(rows), "table13_mirrored")

rows = []
for label, p in (("daily", daily), ("rule", rule)):
    for name in ("SSA-HHO", "SSA-HHO-C"):
        df = repeat(name, p)[0]
        rows.append(dict(encoding=label, variant=name, fitness=df.fitness.median(),
                         feasible_runs=int(df.feasible.sum())))
save(pd.DataFrame(rows), "table14_centred")
