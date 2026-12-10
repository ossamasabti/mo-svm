"""Pareto utilities for minimisation problems."""
import numpy as np


def pareto_mask(F):
    """Boolean mask of non-dominated rows of F (all objectives minimised)."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominated = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dominated.any():
            mask[i] = False
    return mask


def hypervolume_2d(F, ref):
    """Hypervolume of a 2-objective front (minimisation) with respect to a reference point."""
    F = np.asarray(F, dtype=float)
    F = F[pareto_mask(F)]
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0])]
    hv, prev_f2 = 0.0, ref[1]
    for f1, f2 in F:
        hv += (ref[0] - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return hv
