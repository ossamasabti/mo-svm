import numpy as np
from sklearn.datasets import make_classification
from sklearn.svm import SVC
from mosvm import pareto_mask, hypervolume_2d, BiObjectiveLinearSVM


def test_pareto_mask():
    F = np.array([[1, 3], [2, 2], [3, 1], [2, 3], [3, 3]])
    assert pareto_mask(F).tolist() == [True, True, True, False, False]


def test_hypervolume():
    assert np.isclose(hypervolume_2d([[1, 1]], ref=[2, 2]), 1.0)
    assert np.isclose(hypervolume_2d([[0, 1], [1, 0]], ref=[2, 2]), 3.0)


def test_weighted_sum_matches_sklearn():
    X, y = make_classification(n_samples=80, n_features=3, n_redundant=0, random_state=0)
    y = 2 * y - 1
    sol = BiObjectiveLinearSVM().weighted_sum(X, y, [1.0])[0]
    ref = SVC(kernel="linear", C=1.0, tol=1e-8).fit(X, y)
    assert np.allclose(sol["w"], ref.coef_.ravel(), atol=1e-3)
    assert np.isclose(sol["b"], ref.intercept_[0], atol=1e-3)
    assert np.array_equal(BiObjectiveLinearSVM.predict(sol, X), ref.predict(X))


def test_epsilon_constraint_is_monotone():
    X, y = make_classification(n_samples=80, n_features=2, n_redundant=0, random_state=1)
    y = 2 * y - 1
    out = BiObjectiveLinearSVM().epsilon_constraint(X, y, np.linspace(0.05, 2, 8))
    f2 = [s["f2"] for s in out]
    assert all(a >= b - 1e-6 for a, b in zip(f2, f2[1:]))
