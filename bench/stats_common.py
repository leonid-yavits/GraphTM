# Shared statistics: Nadeau-Bengio corrected resampled t-test and Holm correction.
import numpy as np
from scipy import stats

TU_RATIO = 0.1 / 0.81      # 10-fold CV: test share / training share after the 10% inner split


def ctest(a, b, ratio=TU_RATIO):
    """Two-sided corrected resampled t-test (Nadeau and Bengio, 2003) on paired fold scores."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / n + ratio) * var)
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj.tolist()
