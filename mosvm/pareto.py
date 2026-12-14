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


def dichotomic_search(solve_weighted, left, right, tol=1e-6, max_points=500):
    """Extreme supported points of a bi-objective front (Aneja and Nair, 1979).

    Parameters
    ----------
    solve_weighted : callable (l1, l2) -> (point, payload)
        Minimises l1 * f1 + l2 * f2 (l1, l2 > 0) and returns the image
        point (f1, f2) of an optimal solution, plus any payload.
    left, right : (point, payload)
        The two lexicographic optima: ``left`` minimises f1 then f2,
        ``right`` minimises f2 then f1.
    tol : float
        A new point is accepted when it improves the weighted objective of
        the segment by more than ``tol``, measured in the objective space
        normalised by the two lexicographic points (both ranges become 1).
        For a finite front (e.g. a MILP with an integer objective) a small
        tol gives exactly the extreme supported points; for a continuous
        strictly convex front every point is extreme and tol controls how
        finely the front is sampled.
    max_points : int
        Safety cap on the number of points.

    Returns
    -------
    list of (point, payload) sorted by increasing f1.
    """
    a = np.asarray(left[0], float)
    c = np.asarray(right[0], float)
    lo = np.array([a[0], c[1]])          # ideal point
    span = np.array([c[0] - a[0], a[1] - c[1]])
    if np.any(span <= 0):                # single non-dominated point
        return [left]
    norm = lambda p: (np.asarray(p, float) - lo) / span

    found = [left, right]
    stack = [(left, right)]
    while stack and len(found) < max_points:
        L, R = stack.pop()
        pl, pr = norm(L[0]), norm(R[0])
        # weight orthogonal to the segment [L, R] in normalised space
        l1, l2 = pl[1] - pr[1], pr[0] - pl[0]
        if l1 <= 0 or l2 <= 0:
            continue
        s = l1 + l2
        l1, l2 = l1 / s, l2 / s
        new = solve_weighted(l1 / span[0], l2 / span[1])
        pn = norm(new[0])
        if l1 * pn[0] + l2 * pn[1] < l1 * pl[0] + l2 * pl[1] - tol:
            found.append(new)
            stack.append((L, new))
            stack.append((new, R))
    found.sort(key=lambda t: (t[0][0], t[0][1]))
    return found


def supported_mask(F, tol=1e-9):
    """Classify the points of a 2-objective non-dominated set.

    Returns two boolean masks ``(supported, extreme)``: a point is supported
    when it lies on the boundary of the convex hull of the set (it then
    minimises some weighted sum with positive weights), and extreme when it
    is a vertex of that hull. Collinearity is tested in the objective space
    normalised to [0, 1] with tolerance ``tol``.
    """
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n <= 2:
        return np.ones(n, bool), np.ones(n, bool)
    lo, span = F.min(axis=0), np.ptp(F, axis=0)
    span[span == 0] = 1.0
    G = (F - lo) / span
    order = np.lexsort((G[:, 1], G[:, 0]))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    hull = []                            # lower hull, monotone chain
    for i in order:
        while len(hull) >= 2 and cross(G[hull[-2]], G[hull[-1]], G[i]) <= tol:
            hull.pop()
        hull.append(i)
    extreme = np.zeros(n, bool)
    extreme[hull] = True
    supported = extreme.copy()
    for u, v in zip(hull, hull[1:]):
        for i in range(n):
            if G[u, 0] < G[i, 0] < G[v, 0] and abs(cross(G[u], G[v], G[i])) <= tol:
                supported[i] = True
    return supported, extreme
