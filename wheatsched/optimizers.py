"""Maximizing optimizers sharing one evaluation-budget wrapper (manuscript Sec. 3.6)."""
import numpy as np
from math import gamma, sin, pi
from . import config as C


class BudgetExhausted(Exception):
    pass


class Evaluator:
    def __init__(self, func, lb, ub, budget):
        self.func, self.lb, self.ub, self.budget = func, lb, ub, budget
        self.n = 0
        self.best_f, self.best_x = -np.inf, None
        self.history = np.empty(budget)

    def __call__(self, x):
        if self.n >= self.budget:
            raise BudgetExhausted
        x = np.clip(np.nan_to_num(x), self.lb, self.ub)
        f = self.func(x)
        if f > self.best_f or self.best_x is None:
            self.best_f, self.best_x = f, x.copy()
        self.history[self.n] = self.best_f
        self.n += 1
        return f, x


def _evaluate_all(ev, X):
    f = np.empty(len(X))
    for i in range(len(X)):
        f[i], X[i] = ev(X[i])
    return f


# Each step function runs until ev.n reaches `until`, updating X and F in place.

def ga(ev, X, F, rng, until):
    n, d = X.shape
    while ev.n < until:
        elite, elite_f = X[F.argmax()].copy(), F.max()
        def pick():
            a, b = rng.integers(n, size=2)
            return X[a] if F[a] >= F[b] else X[b]
        children = []
        while len(children) < n - 1:
            p1, p2 = pick().copy(), pick().copy()
            if rng.random() < 0.8:
                c = rng.integers(1, d)
                p1[c:], p2[c:] = p2[c:].copy(), p1[c:].copy()
            for p in (p1, p2):
                m = rng.random(d) < 0.05
                p[m] = rng.uniform(ev.lb[m], ev.ub[m])
                children.append(p)
        newX = np.array(children[:n - 1])
        newF = _evaluate_all(ev, newX)
        X[0], F[0] = elite, elite_f
        X[1:], F[1:] = newX, newF


def pso(ev, X, F, rng, until):
    n, d = X.shape
    V = np.zeros((n, d))
    P, PF = X.copy(), F.copy()
    while ev.n < until:
        g = P[PF.argmax()].copy()
        V = 0.7298 * (V + 2.05 * rng.random((n, d)) * (P - X)
                      + 2.05 * rng.random((n, d)) * (g - X))
        for i in range(n):
            F[i], X[i] = ev(X[i] + V[i])
            if F[i] > PF[i]:
                P[i], PF[i] = X[i].copy(), F[i]
    X[:], F[:] = P, PF


def de(ev, X, F, rng, until):
    n, d = X.shape
    while ev.n < until:
        for i in range(n):
            r = rng.choice(n - 1, 3, replace=False)
            r[r >= i] += 1
            mutant = X[r[0]] + 0.5 * (X[r[1]] - X[r[2]])
            cross = rng.random(d) < 0.9
            cross[rng.integers(d)] = True
            f, trial = ev(np.where(cross, mutant, X[i]))
            if f >= F[i]:
                X[i], F[i] = trial, f


def gwo(ev, X, F, rng, until):
    n, d = X.shape
    start, span = ev.n, max(until - ev.n, 1)
    leaders = X[np.argsort(-F)[:3]].copy()
    lf = np.sort(F)[::-1][:3].copy()
    while ev.n < until:
        a = 2.0 * (1.0 - (ev.n - start) / span)
        for i in range(n):
            new = np.zeros(d)
            for leader in leaders:
                A = a * (2 * rng.random(d) - 1)
                Cc = 2 * rng.random(d)
                new += leader - A * np.abs(Cc * leader - X[i])
            F[i], X[i] = ev(new / 3.0)
        allX = np.vstack([leaders, X])
        allF = np.r_[lf, F]
        top = np.argsort(-allF)[:3]
        leaders, lf = allX[top].copy(), allF[top].copy()


def ssa(ev, X, F, rng, until):
    n, d = X.shape
    n_prod = int(0.2 * n)
    while ev.n < until:
        order = np.argsort(-F)
        X[:], F[:] = X[order], F[order]
        worst = X[-1].copy()
        r2 = rng.random()
        best_prod, best_prod_f = X[0].copy(), -np.inf
        for i in range(n):
            rank = i + 1
            if i < n_prod:
                if r2 < 0.8:
                    new = X[i] * np.exp(-rank / ((1.0 - rng.random()) * C.MAX_ITER))
                else:
                    new = X[i] + rng.standard_normal() * np.ones(d)
            elif rank > n / 2:
                expo = np.clip((worst - X[i]) / rank ** 2, -50, 50)
                new = rng.standard_normal() * np.exp(expo)
            else:
                A = rng.choice([-1.0, 1.0], size=d)
                new = best_prod + (np.abs(X[i] - best_prod) @ A / d) * np.ones(d)
            F[i], X[i] = ev(new)
            if i < n_prod and F[i] > best_prod_f:
                best_prod, best_prod_f = X[i].copy(), F[i]


def _levy(d, rng, beta=1.5):
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return 0.01 * rng.standard_normal(d) * sigma / np.abs(rng.standard_normal(d)) ** (1 / beta)


def hho(ev, X, F, rng, until):
    n, d = X.shape
    t = 0
    while ev.n < until:
        for i in range(n):
            E = 2 * (2 * rng.random() - 1) * max(0.0, 1 - t / C.MAX_ITER)
            J = 2 * (1 - rng.random())
            xb, mean = ev.best_x, X.mean(axis=0)
            if abs(E) >= 1:
                if rng.random() >= 0.5:
                    xr = X[rng.integers(n)]
                    new = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    new = (xb - mean) - rng.random() * (ev.lb + rng.random() * (ev.ub - ev.lb))
                F[i], X[i] = ev(new)
            elif rng.random() < 0.5:
                ref = X[i] if abs(E) >= 0.5 else mean
                y = xb - E * np.abs(J * xb - ref)
                fy, y = ev(y)
                if fy > F[i]:
                    X[i], F[i] = y, fy
                else:
                    fz, z = ev(y + rng.random(d) * _levy(d, rng))
                    if fz > F[i]:
                        X[i], F[i] = z, fz
            else:
                if abs(E) >= 0.5:
                    new = (xb - X[i]) - E * np.abs(J * xb - X[i])
                else:
                    new = xb - E * np.abs(xb - X[i])
                F[i], X[i] = ev(new)
        t += 1


# name -> list of (step, cumulative share of budget)
SCHEDULES = {
    "GA": [(ga, 1.0)], "PSO": [(pso, 1.0)], "DE": [(de, 1.0)], "GWO": [(gwo, 1.0)],
    "SSA": [(ssa, 1.0)], "HHO": [(hho, 1.0)],
    "PSO-GWO": [(pso, 0.5), (gwo, 1.0)], "GA-PSO": [(ga, 0.5), (pso, 1.0)],
    "SSA-HHO": [(ssa, 0.2), (hho, 1.0)],
}
MAIN = list(SCHEDULES)


def optimize(name, func, lb, ub, seed, budget=C.BUDGET, pop=C.POP,
             share=None, reverse=False):
    """Run one optimizer. Returns (best_x, best_f, best-so-far history)."""
    rng = np.random.default_rng(seed)
    centered = name == "SSA-HHO-C"
    if centered:
        mid, half = (lb + ub) / 2, (ub - lb) / 2
        inner = func
        func = lambda z: inner(mid + half * z)
        lb, ub = -np.ones_like(lb), np.ones_like(ub)
        name = "SSA-HHO"
    ev = Evaluator(func, lb, ub, budget)
    try:
        if name == "RANDOM":
            while True:
                ev(rng.uniform(lb, ub))
        schedule = SCHEDULES[name]
        if share is not None:
            first, second = (hho, ssa) if reverse else (ssa, hho)
            schedule = [(first, share), (second, 1.0)]
        X = rng.uniform(lb, ub, size=(pop, lb.size))
        F = _evaluate_all(ev, X)
        for step, frac in schedule:
            step(ev, X, F, rng, int(round(frac * budget)))
    except BudgetExhausted:
        pass
    best = mid + half * ev.best_x if centered else ev.best_x
    return best, ev.best_f, ev.history[:ev.n]
