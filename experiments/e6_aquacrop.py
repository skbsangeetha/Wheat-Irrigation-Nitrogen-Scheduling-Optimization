"""Table 26: cross-check of the yield response against AquaCrop-OSPy."""
from common import *
from scipy import stats
from aquacrop import (AquaCropModel, Soil, Crop, InitialWaterContent,
                      IrrigationManagement)
from aquacrop.utils import prepare_weather, get_filepath

SCALE = C.N_DAYS / 197.0   # compress the default wheat calendar to 120 days


def wheat(year):
    base = Crop("Wheat", planting_date="11/15")
    keys = ("EmergenceCD", "MaxRootingCD", "SenescenceCD", "MaturityCD",
            "HIstartCD", "FloweringCD", "YldFormCD")
    over = {k: int(round(getattr(base, k) * SCALE)) for k in keys}
    over.update(CalendarType=1, SwitchGDD=0, Zmax=C.ROOT_DEPTH,
                CGC_CD=base.CGC_CD / SCALE, CDC_CD=base.CDC_CD / SCALE)
    return Crop("Wheat", planting_date="11/15", **over)


def soil():
    s = Soil("custom")
    # saturation and Ksat are not specified in the study; loam-type values used
    s.add_layer(thickness=1.2, thWP=C.WILTING_POINT, thFC=C.FIELD_CAPACITY,
                thS=0.46, Ksat=500, penetrability=100)
    return s


def run_aquacrop(year, irrigation, weather):
    dates = pd.date_range(f"{year}-11-15", periods=C.N_DAYS)
    plan = pd.DataFrame({"Date": dates, "Depth": irrigation})
    iwc = C.FIELD_CAPACITY - C.D0 / (1000 * C.ROOT_DEPTH)
    model = AquaCropModel(
        sim_start_time=f"{year}/11/15", sim_end_time=f"{year + 1}/04/30",
        weather_df=weather, soil=soil(), crop=wheat(year),
        initial_water_content=InitialWaterContent(wc_type="Num", value=[iwc]),
        irrigation_management=IrrigationManagement(irrigation_method=3,
                                                   Schedule=plan, MaxIrr=100))
    model.run_model(till_termination=True)
    return float(model.get_simulation_results()["Dry yield (tonne/ha)"].iloc[0])


S = load_seasons()
best = np.load(C.RESULTS / "best_rule.npy")
weather = prepare_weather(get_filepath("hyderabad_climate.txt"))
rows = []
for i, year in enumerate(C.YEARS):
    base = Problem(S["rain"][i], S["eto"][i]).evaluate(best)["irrigation"]
    for m in (0, 0.25, 0.5, 0.75, 1.0, 1.5):
        irr = m * base
        ours = Problem(S["rain"][i], S["eto"][i], "series", wmax=1e9).evaluate(
            np.r_[irr, C.N_DEMAND / C.ETA])
        rows.append(dict(year=year, multiplier=m, water_m3=ours["water_m3"],
                         proposed=ours["yield_t"], aquacrop=run_aquacrop(year, irr, weather)))
df = pd.DataFrame(rows)
df.to_csv(C.RESULTS / "aquacrop_cases.csv", index=False)
save(df.groupby("multiplier")[["water_m3", "proposed", "aquacrop"]].mean().reset_index(),
     "table26_aquacrop")
print("Pearson r =", round(stats.pearsonr(df.proposed, df.aquacrop)[0], 3),
      " Spearman =", round(stats.spearmanr(df.proposed, df.aquacrop)[0], 3))
