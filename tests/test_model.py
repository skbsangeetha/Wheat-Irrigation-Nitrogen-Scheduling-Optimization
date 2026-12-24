import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheatsched import config as C
from wheatsched.model import Problem
from wheatsched.optimizers import optimize, MAIN
from wheatsched.weather import load_seasons, mean_season


class TestModel(unittest.TestCase):
    def setUp(self):
        self.rain, self.eto = mean_season(load_seasons())
        self.p = Problem(self.rain, self.eto)

    def test_water_balance_closes(self):
        rain = np.minimum(self.rain, 15.0)   # below the runoff threshold
        p = Problem(rain, self.eto, "series")
        irr = np.zeros(C.N_DAYS)
        irr[::10] = 30
        r = p.evaluate(np.r_[irr, C.N_DEMAND / C.ETA])
        d, eta = C.D0, 0.0
        for t in range(C.N_DAYS):
            ks = min(1, max(0, (C.TAW - d) / ((1 - C.P_FRACTION) * C.TAW)))
            eta += ks * C.KC[C.STAGE_OF_DAY[t]] * self.eto[t]
            d = r["depletion"][t]
        self.assertAlmostEqual(d, C.D0 - rain.sum() - irr.sum() + eta + r["percolation"], 6)

    def test_bounds_and_budget(self):
        for name in MAIN + ["SSA-HHO-C", "RANDOM"]:
            x, _, h = optimize(name, self.p, self.p.lb, self.p.ub, 0, budget=600)
            self.assertEqual(len(h), 600, name)
            self.assertTrue(np.all(x >= self.p.lb - 1e-9) and np.all(x <= self.p.ub + 1e-9))
            self.assertTrue(np.all(np.diff(h) >= 0))


if __name__ == "__main__":
    unittest.main()
