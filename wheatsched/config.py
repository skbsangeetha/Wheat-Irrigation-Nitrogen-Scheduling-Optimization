"""Model, crop, soil and experiment parameters (manuscript Tables 3-5)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "hyderabad_climate.txt"
RESULTS = ROOT / "results"

N_DAYS = 120
STAGE_DAYS = np.array([20, 35, 40, 25])
STAGE_OF_DAY = np.repeat(np.arange(4), STAGE_DAYS)
KC = np.array([0.30, 0.70, 1.15, 0.40])
KY = np.array([0.20, 0.20, 0.60, 0.50])
MAD = np.array([0.35, 0.45, 0.20, 0.55])
N_DEMAND = np.array([20.0, 48.0, 60.0, 16.0])

FIELD_CAPACITY, WILTING_POINT, ROOT_DEPTH = 0.30, 0.14, 1.0
TAW = 1000.0 * (FIELD_CAPACITY - WILTING_POINT) * ROOT_DEPTH   # 160 mm
P_FRACTION, D0 = 0.55, 40.0
Y_MAX, ETA, CN = 6.5, 0.80, 75.0
W_MAX, F_MAX = 350.0, 180.0        # mm (3500 m3/ha), kg/ha
I_MAX, DOSE_MAX = 50.0, 90.0       # mm, kg/ha
VIOLATION_WEIGHT = 50.0

YEARS = list(range(2000, 2010))
SOW_MONTH, SOW_DAY = 11, 15

POP, BUDGET, RUNS = 50, 5050, 30
MAX_ITER = 100
