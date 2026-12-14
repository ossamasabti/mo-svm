import numpy as np
from sklearn.datasets import make_classification
from mosvm import BiObjectiveLinearSVM, pareto_mask
from mosvm.pareto import dichotomic_search, supported_mask


def _dist_to_polyline(P, Q):
    """Distance from each point of P to the polyline through the points Q."""
    out = []
    for p in P:
        best = np.inf
        for a, b in zip(Q, Q[1:]):
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-300), 0, 1)
            best = min(best, np.linalg.norm(p - (a + t * ab)))
        out.append(best)
    return np.array(out)


def test_dichotomic_points_lie_on_dense_grid_front():
    X, y = make_classification(n_samples=80, n_features=2, n_redundant=0, random_state=1)
    y = 2 * y - 1
    svm = BiObjectiveLinearSVM()
    dic = svm.dichotomic(X, y, tol=1e-3)
    grid = svm.weighted_sum(X, y, np.logspace(-4, 4, 300))
    D = np.array([[s["f1"], s["f2"]] for s in dic])
    G = np.array([[s["f1"], s["f2"]] for s in grid])
    G = G[np.argsort(G[:, 0])]
    assert len(D) >= 5
    assert pareto_mask(D).all()
    lo, span = G.min(axis=0), np.ptp(G, axis=0)
    dist = _dist_to_polyline((D - lo) / span, (G - lo) / span)
    assert dist.max() < 1e-2, dist.max()


def test_dichotomic_search_on_a_finite_front():
    # Front of 6 points, 2 of them (3 and 5) not supported.
    F = np.array([[0, 10], [1, 6], [2, 5.5], [3, 3], [5, 2.6], [7, 0]], float)

    def solve(l1, l2):
        i = int(np.argmin(l1 * F[:, 0] + l2 * F[:, 1]))
        return tuple(F[i]), i

    out = dichotomic_search(solve, (tuple(F[0]), 0), (tuple(F[-1]), 5))
    assert sorted(i for _, i in out) == [0, 1, 3, 5]
    sup, ext = supported_mask(F)
    assert ext.tolist() == [True, True, False, True, False, True]
    assert sup.tolist() == ext.tolist()


def test_supported_mask_detects_points_on_hull_edges():
    F = np.array([[0, 2], [1, 1], [2, 0], [1.5, 1.2]], float)
    sup, ext = supported_mask(F)
    assert sup.tolist() == [True, True, True, False]
    assert ext.tolist() == [True, False, True, False]
