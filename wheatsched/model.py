"""FAO-56 root-zone water balance, nitrogen coefficient and FAO-33 yield."""
from dataclasses import dataclass, replace
import numpy as np
from numba import njit
from . import config as C

DAILY, RULE, SERIES = 0, 1, 2


@njit(cache=True)
def simulate_core(x, mode, rain, eto, stage, kc, ky, mad, ndem, taw, wmax, fmax,
                  weight, lead, irr, dep):
    """Simulate one season. Fills irr and dep in place and returns
    (fitness, yield, water_mm, nitrogen, nue, excess_n, violations, percolation)."""
    n = rain.shape[0]
    s_cn = 25400.0 / C.CN - 254.0
    dose = np.zeros(4)
    if mode == 0:
        dose[:] = x[n:n + 4]
    elif mode == 1:
        dose[:] = x[8:12]
    else:
        dose[:] = x[n:n + 4]
    d, w, perc, nv = C.D0, 0.0, 0.0, 0
    eta_a = np.zeros(4)
    eta_c = np.zeros(4)
    for t in range(n):
        s = stage[t]
        if mode == 1:
            q = stage[min(t + lead, n - 1)]     # lead > 0: anticipate next stage
            i = 0.0
            if d > x[q] * taw:
                i = max(0.0, min(x[4 + q], wmax - w))
        else:
            i = x[t]
        w += i
        p = rain[t]
        ro = 0.0
        if p > 0.2 * s_cn:
            ro = (p - 0.2 * s_cn) ** 2 / (p + 0.8 * s_cn)
        etc = kc[s] * eto[t]
        ks = min(1.0, max(0.0, (taw - d) / ((1.0 - C.P_FRACTION) * taw)))
        eta = ks * etc
        dp = max(0.0, p - ro + i - eta - d)
        d = min(taw, max(0.0, d - (p - ro) - i + eta + dp))
        perc += dp
        eta_a[s] += eta
        eta_c[s] += etc
        if d > mad[s] * taw + 1e-9:
            nv += 1
        irr[t] = i
        dep[t] = d
    y = C.Y_MAX
    used, total, excess = 0.0, 0.0, 0.0
    for s in range(4):
        supply = C.ETA * dose[s]
        kn = min(1.0, supply / ndem[s])
        r = kn * eta_a[s] / eta_c[s]
        y *= max(0.0, 1.0 - ky[s] * (1.0 - r))
        used += min(supply, ndem[s])
        total += dose[s]
        excess += max(0.0, supply - ndem[s])
    nue = 100.0 * used / total if total > 0 else 0.0
    penalty = 1000.0 * max(0.0, w - wmax) + 100.0 * max(0.0, total - fmax)
    fit = y - 0.001 * w - 0.01 * excess - weight * nv - penalty
    return fit, y, w, total, nue, excess, float(nv), perc


@dataclass
class Problem:
    rain: np.ndarray
    eto: np.ndarray
    encoding: str = "rule"          # "rule" (12 var) or "daily" (124 var)
    taw: float = C.TAW
    wmax: float = C.W_MAX
    fmax: float = C.F_MAX
    weight: float = C.VIOLATION_WEIGHT
    lead: int = 0

    def __post_init__(self):
        if self.encoding == "rule":
            self.lb = np.r_[np.full(4, 0.05), np.zeros(8)]
            self.ub = np.r_[np.full(4, 0.90), np.full(4, C.I_MAX), np.full(4, C.DOSE_MAX)]
            self.mode = RULE
        else:
            self.lb = np.zeros(C.N_DAYS + 4)
            self.ub = np.r_[np.full(C.N_DAYS, C.I_MAX), np.full(4, C.DOSE_MAX)]
            self.mode = DAILY if self.encoding == "daily" else SERIES
        self.dim = self.lb.size
        self._irr = np.zeros(C.N_DAYS)
        self._dep = np.zeros(C.N_DAYS)

    def _run(self, x):
        return simulate_core(np.ascontiguousarray(x, np.float64), self.mode, self.rain,
                             self.eto, C.STAGE_OF_DAY, C.KC, C.KY, C.MAD, C.N_DEMAND,
                             self.taw, self.wmax, self.fmax, self.weight, self.lead,
                             self._irr, self._dep)

    def __call__(self, x):
        return self._run(x)[0]

    def evaluate(self, x):
        fit, y, w, f, nue, exc, nv, perc = self._run(x)
        return dict(fitness=fit, yield_t=y, water_m3=10.0 * w, nitrogen=f, nue=nue,
                    excess_n=exc, violations=nv, percolation=perc,
                    events=int((self._irr > 1e-9).sum()),
                    feasible=bool(nv == 0 and w <= self.wmax + 1e-9 and f <= self.fmax + 1e-9),
                    irrigation=self._irr.copy(), depletion=self._dep.copy())

    def with_weather(self, rain, eto):
        return replace(self, rain=rain, eto=eto)
