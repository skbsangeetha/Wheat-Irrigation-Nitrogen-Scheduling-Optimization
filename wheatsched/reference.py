"""Static calendar, refill rule and dynamic-programming references."""
import numpy as np
from numba import njit
from . import config as C
from .model import Problem

STAGE_DOSES = C.N_DEMAND / C.ETA


def _series(rain, eto, irrigation, **kw):
    p = Problem(rain, eto, encoding="series", **kw)
    return p.evaluate(np.r_[irrigation, STAGE_DOSES])


def static_calendar(rain, eto):
    irr = np.zeros(C.N_DAYS)
    irr[np.arange(8) * 15] = 51.25
    return _series(rain, eto, irr)


def refill(rain, eto):
    """Irrigate when depletion reaches 80 % of the stage limit."""
    irr = np.zeros(C.N_DAYS)
    used = 0.0
    for t in range(C.N_DAYS):
        dep = C.D0 if t == 0 else _series(rain, eto, irr)["depletion"][t - 1]
        if dep >= 0.8 * C.MAD[C.STAGE_OF_DAY[t]] * C.TAW:
            irr[t] = max(0.0, min(dep, C.I_MAX, C.W_MAX - used))
            used += irr[t]
    return _series(rain, eto, irr)


@njit(cache=True)
def _dp(rain, eto, stage, kc, mad, taw, step):
    n = rain.shape[0]
    m = int(round(taw / step)) + 1
    s_cn = 25400.0 / C.CN - 254.0
    V = np.zeros((n + 1, m))
    policy = np.zeros((n, m), dtype=np.int64)
    for t in range(n - 1, -1, -1):
        s = stage[t]
        p = rain[t]
        pe = p - ((p - 0.2 * s_cn) ** 2 / (p + 0.8 * s_cn) if p > 0.2 * s_cn else 0.0)
        for k in range(m):
            d = k * step
            ks = min(1.0, max(0.0, (taw - d) / ((1.0 - C.P_FRACTION) * taw)))
            eta = ks * kc[s] * eto[t]
            best = np.inf
            for i in range(int(C.I_MAX) + 1):
                dp = max(0.0, pe + i - eta - d)
                nd = min(taw, max(0.0, d - pe - i + eta + dp))
                if nd > mad[s] * taw + 1e-9:
                    continue
                pos = nd / step
                lo = int(pos)
                hi = min(lo + 1, m - 1)
                frac = pos - lo
                if frac < 1e-9:
                    future = V[t + 1, lo]
                else:
                    future = (1 - frac) * V[t + 1, lo] + frac * V[t + 1, hi]
                if i + future < best:
                    best = i + future
                    policy[t, k] = i
            V[t, k] = best if best < np.inf else 1e9
            if best == np.inf:
                policy[t, k] = int(C.I_MAX)
    return policy


def dynamic_programming(rain, eto, step=0.5):
    """Minimum irrigation keeping depletion within limits, perfect foresight."""
    policy = _dp(rain, eto, C.STAGE_OF_DAY, C.KC, C.MAD, C.TAW, step)
    irr = np.zeros(C.N_DAYS)
    dep = C.D0
    for t in range(C.N_DAYS):
        irr[t] = policy[t, int(np.ceil(dep / step - 1e-9))]   # round up: never under-irrigate
        dep = _series(rain, eto, irr)["depletion"][t]
    return _series(rain, eto, irr)
