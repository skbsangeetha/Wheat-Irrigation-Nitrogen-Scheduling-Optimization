"""Friedman, Nemenyi, Holm-corrected Wilcoxon and Cliff's delta."""
import numpy as np
import pandas as pd
from scipy import stats

NEMENYI_Q05_K9 = 3.102


def friedman_ranks(table):
    """table: runs x algorithms DataFrame of fitness (higher is better)."""
    ranks = stats.rankdata(-table.to_numpy(), axis=1).mean(axis=0)
    chi2, p = stats.friedmanchisquare(*[table[c] for c in table])
    k, n = table.shape[1], table.shape[0]
    cd = NEMENYI_Q05_K9 * np.sqrt(k * (k + 1) / (6 * n))
    return pd.Series(ranks, index=table.columns), chi2, p, cd


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sign(a[:, None] - b[None, :]).mean())


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def pairwise(table, ref):
    others = [c for c in table if c != ref]
    raw = [stats.wilcoxon(table[ref], table[o]).pvalue
           if np.any(table[ref] != table[o]) else 1.0 for o in others]
    return pd.DataFrame({
        "compared_with": others,
        "median_difference": [np.median(table[ref] - table[o]) for o in others],
        "p_holm": holm(raw),
        "cliffs_delta": [cliffs_delta(table[ref], table[o]) for o in others]})
