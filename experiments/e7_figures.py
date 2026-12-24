"""Regenerate the data figures from the files in results/."""
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = C.RESULTS, C.RESULTS / "figures"
F.mkdir(exist_ok=True)
S = load_seasons()
rain, eto = mean_season(S)
day = np.arange(1, C.N_DAYS + 1)
runs = pd.read_csv(R / "runs_main.csv")
store = np.load(R / "runs_main.npz")
read = lambda n: pd.read_csv(R / f"{n}.csv")


def done(fig, name):
    fig.tight_layout()
    fig.savefig(F / f"{name}.png", dpi=300)
    plt.close(fig)


def panels(n, w=4.5, h=3.2, cols=2):
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False)
    return fig, ax.ravel()


fig, ax = panels(2)
for a, key, label in ((ax[0], "rain", "Rainfall (mm)"), (ax[1], "eto", "Reference ET (mm)")):
    a.plot(day, S[key].mean(0))
    a.fill_between(day, *np.percentile(S[key], [10, 90], axis=0), alpha=0.25)
    a.set(xlabel="Day after sowing", ylabel=label)
done(fig, "fig06_daily_weather")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(np.array(C.YEARS) - 0.2, S["rain"].sum(1), 0.4, label="Rainfall")
ax.bar(np.array(C.YEARS) + 0.2, S["eto"].sum(1), 0.4, label="Reference ET")
ax.set(xlabel="Sowing year", ylabel="mm"), ax.legend()
done(fig, "fig07_season_totals")

fig, ax = panels(2)
ax[0].step(day, C.KC[C.STAGE_OF_DAY]), ax[0].set(ylabel="Kc", xlabel="Day")
ax[1].step(day, C.MAD[C.STAGE_OF_DAY] * C.TAW), ax[1].axhline(C.P_FRACTION * C.TAW, ls="--", c="k")
ax[1].set(ylabel="Depletion limit (mm)", xlabel="Day")
done(fig, "fig08_crop_parameters")

fig, ax = panels(2)
for a, enc in zip(ax, ("daily", "rule")):
    for n in MAIN:
        a.plot(np.median(store[f"{enc}|{n}|h"], 0), label=n)
    a.set(title=f"{enc} encoding", xlabel="Evaluations", ylabel="Median best fitness")
    if enc == "daily":
        a.set_yscale("symlog")
    else:
        a.set_ylim(1, 6.5)
ax[1].legend(fontsize=6, ncol=2)
done(fig, "fig09_convergence")

fig, ax = panels(2)
for a, enc in zip(ax, ("daily", "rule")):
    a.boxplot([runs[(runs.encoding == enc) & (runs.algorithm == n)].fitness for n in MAIN],
              tick_labels=MAIN)
    a.set(title=f"{enc} encoding", ylabel="Final fitness")
    a.tick_params(axis="x", rotation=60)
    if enc == "daily":
        a.set_yscale("symlog")
    else:
        a.set_ylim(1, 6.5)
done(fig, "fig10_final_fitness")

good = runs.assign(success=runs.feasible & (runs.yield_t > 5.5))
for col, name, label in (("success", "fig11_success", "Success rate"),
                         ("time_s", "fig12_runtime", "Mean run time (s)")):
    t = good[good.algorithm.isin(MAIN)].groupby(["algorithm", "encoding"])[col].mean().unstack()
    ax = t.loc[MAIN].plot.bar(figsize=(8, 3.5), ylabel=label)
    done(ax.figure, name)

ranks = read("table09_ranks").sort_values("rule")
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(ranks.algorithm, ranks.rule,
        color=np.where(ranks.rule - ranks.rule.min() <= 2.19, "0.3", "0.75"))
ax.set_xlabel("Mean Friedman rank (rule encoding)"), ax.invert_yaxis()
done(fig, "fig13_ranks")

sw = read("table12_switch_point")
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot([0, 10, 20, 30, 40, 60, 100], sw.fitness[:7], "o-")
ax.axhline(sw.fitness.iloc[7], ls="--", c="k")
ax.set(xlabel="SSA share of budget (%)", ylabel="Median fitness")
done(fig, "fig14_switch_point")

sp = read("fig15_shifted_sphere")
ax = sp.pivot(index="algorithm", columns="offset", values="median_error").plot.bar(
    logy=True, ylabel="Median error", figsize=(5, 3.2))
done(ax.figure, "fig15_shifted_sphere")

curves = np.load(R / "benchmark_curves.npz")
bench = read("table15_16_benchmarks")
fig, ax = panels(6)
for a, fn in zip(ax, bench.function.unique()):
    for n in MAIN + ["SSA-HHO-C"]:
        a.semilogy(curves[f"{fn}|{n}"], label=n)
    a.set(title=fn, xlabel="Evaluations", ylabel="Median error")
ax[0].legend(fontsize=6, ncol=2)
done(fig, "fig16_benchmark_convergence")

table = bench.pivot(index="algorithm", columns="function", values="median_error").rank()
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(table, cmap="viridis_r", aspect="auto")
ax.set_xticks(range(len(table.columns)), table.columns)
ax.set_yticks(range(len(table)), table.index)
for (i, j), v in np.ndenumerate(table.to_numpy()):
    ax.text(j, i, int(v), ha="center", va="center", color="w")
done(fig, "fig17_benchmark_ranks")

xs = store["rule|PSO|x"]
fig, ax = panels(3, cols=3)
for a, sl, lab in zip(ax, (slice(0, 4), slice(4, 8), slice(8, 12)),
                      ("Trigger", "Refill depth (mm)", "N dose (kg/ha)")):
    a.boxplot(xs[:, sl], tick_labels=["Ini", "Dev", "Mid", "Late"])
    a.set_ylabel(lab)
done(fig, "fig18_parameters")

ref = np.load(R / "reference_series.npz")
limit = C.MAD[C.STAGE_OF_DAY] * C.TAW


def water_plot(a, name):
    a.plot(day, ref[f"{name}|depletion"], label="Depletion")
    a.step(day, limit, c="r", label="Limit")
    a.bar(day, ref[f"{name}|irrigation"], color="g", label="Irrigation")
    a.set(title=name, xlabel="Day", ylabel="mm")


fig, a = plt.subplots(figsize=(8, 3.2))
water_plot(a, "Optimised rule"), a.legend()
done(fig, "fig19_best_rule")

best = np.load(R / "best_rule.npy")
fig, ax = panels(6, cols=3)
for a, y, lab in ((ax[0], eto, "ETo (mm)"), (ax[1], rain, "Rain (mm)"),
                  (ax[2], C.KC[C.STAGE_OF_DAY], "Kc"),
                  (ax[3], ref["Optimised rule|irrigation"], "Irrigation (mm)"),
                  (ax[4], ref["Optimised rule|depletion"], "Depletion (mm)"),
                  (ax[5], best[8:][C.STAGE_OF_DAY], "Stage N dose (kg/ha)")):
    a.plot(day, y), a.set(xlabel="Day", ylabel=lab)
    for edge in np.cumsum(C.STAGE_DAYS)[:-1]:
        a.axvline(edge + 0.5, ls=":", c="k")
done(fig, "fig20_inputs_outputs")

names = ["Static calendar", "Refill", "Optimised rule", "Dynamic programming"]
fig, ax = panels(4, w=8, cols=1)
for a, n in zip(ax, names):
    water_plot(a, n)
done(fig, "fig21_schedules")

fig, a = plt.subplots(figsize=(7, 3.5))
for n in names:
    a.plot(day, np.cumsum(ref[f"{n}|irrigation"]), label=n)
a.set(xlabel="Day", ylabel="Cumulative irrigation (mm)"), a.legend()
done(fig, "fig22_cumulative")

det = read("seasons_detail")
fig, ax = panels(2, w=7, cols=1)
for a, col in zip(ax, ("yield_t", "water_m3")):
    t = det[det.strategy.isin(["Static calendar", "Fixed optimised rule", "Refill"])].pivot(
        index="year", columns="strategy", values=col)
    t.plot.bar(ax=a, ylabel=col)
    a.legend(fontsize=7)
done(fig, "fig23_seasons")

fig1, a1 = plt.subplots(figsize=(8, 3.2))
fig2, a2 = plt.subplots(figsize=(8, 3.2))
for i, year in enumerate(C.YEARS):
    r = Problem(S["rain"][i], S["eto"][i]).evaluate(best)
    a1.plot(day, r["depletion"], label=year), a2.plot(day, r["irrigation"], label=year)
a1.step(day, limit, c="k"), a1.set(xlabel="Day", ylabel="Depletion (mm)"), a1.legend(fontsize=6, ncol=5)
a2.set(xlabel="Day", ylabel="Irrigation (mm)"), a2.legend(fontsize=6, ncol=5)
done(fig1, "fig24_depletion_by_season"), done(fig2, "fig25_irrigation_by_season")

sc = read("table21_scenarios").set_index("scenario")
delta = sc[["water_m3", "yield_t"]] - sc.loc["Reference", ["water_m3", "yield_t"]]
fig, ax = panels(2)
for a, col in zip(ax, delta):
    a.barh(delta.index[1:], delta[col][1:].astype(float)), a.set_xlabel("Change in " + col)
done(fig, "fig26_sensitivity")

fig, ax = panels(2)
for a, name, col in ((ax[0], "table22_water_cap", "cap_m3"), (ax[1], "table23_n_cap", "n_cap")):
    t = read(name)
    a.plot(t[col], t.yield_t, "o-"), a.set(xlabel=col, ylabel="Yield (t/ha)")
done(fig, "fig27_caps")

cr = read("fig28_common_rule")
fig, ax = panels(2)
for a, col in zip(ax, ("yield_t", "water_m3")):
    z = cr.pivot(index="depth", columns="trigger", values=col)
    fig.colorbar(a.contourf(z.columns, z.index, z.values, 15), ax=a, label=col)
    a.set(xlabel="Trigger", ylabel="Refill depth (mm)")
done(fig, "fig28_common_rule")

pen = read("table24_penalty")
fig, ax = panels(2)
for a, col in zip(ax, ("violations", "water_m3")):
    a.plot(range(len(pen)), pen[col], "o-")
    a.set_xticks(range(len(pen)), pen.weight), a.set(xlabel="Violation weight", ylabel=col)
done(fig, "fig29_penalty")

bud = read("table25_budget")
ax = bud.plot(x="evaluations", marker="o", ylabel="Median fitness", figsize=(5, 3))
done(ax.figure, "fig30_budget")

ac = read("aquacrop_cases")
fig, a = plt.subplots(figsize=(4.6, 3.8))
a.scatter(ac.aquacrop, ac.proposed, c=ac.multiplier)
a.plot([0, 7], [0, 7], "k--"), a.set(xlabel="AquaCrop-OSPy (t/ha)", ylabel="Proposed (t/ha)")
done(fig, "fig31_aquacrop")

fig, ax = panels(2)
dep = np.linspace(0, C.TAW, 200)
ax[0].plot(dep, np.clip((C.TAW - dep) / ((1 - C.P_FRACTION) * C.TAW), 0, 1))
ax[0].set(xlabel="Depletion (mm)", ylabel="Ks")
ratio = np.linspace(0, 1, 100)
for s, lab in enumerate(["Initial", "Development", "Mid", "Late"]):
    ax[1].plot(ratio, 1 - C.KY[s] * (1 - ratio), label=lab)
ax[1].set(xlabel="N supply ratio", ylabel="Stage yield factor"), ax[1].legend()
done(fig, "fig03_response_functions")
print("figures written to", F)
