import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from mosvm import pareto_mask
from mosvm.milp import SparseSVMMILP, BigMWarning, classify_front


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=60, n_features=6, n_informative=4, n_redundant=0,
                               flip_y=0.15, class_sep=0.8, random_state=3)
    return StandardScaler().fit_transform(X), 2 * y - 1


@pytest.fixture(scope="module")
def model(data):
    return SparseSVMMILP(*data)


@pytest.fixture(scope="module")
def front(model):
    return model.exact_front()


def test_k_equal_p_matches_lp(model):
    lp = model.lp_solution()
    v = model.solve_k(model.p)
    assert np.isclose(v["f1"], lp["f1"], atol=1e-5)
    assert np.isclose(v["f3"], lp["f3"], atol=1e-5)
    assert np.allclose(v["w"], lp["w"], atol=1e-4)
    assert np.isclose(v["b"], lp["b"], atol=1e-4)


def test_k_zero_is_the_constant_classifier(model, data):
    _, y = data
    v = model.solve_k(0)
    assert v["f2"] == 0 and np.allclose(v["w"], 0)
    # with w = 0 the best hinge loss is 2 min(n+, n-), reached at b = +-1
    assert np.isclose(v["f1"], 2 * min((y == 1).sum(), (y == -1).sum()), atol=1e-6)


def test_exact_front_is_mutually_non_dominated(front, model):
    F = np.array([[v["f1"], v["f2"]] for v in front])
    assert pareto_mask(F).all()
    assert len(np.unique(F[:, 1])) == len(F)
    assert F[0, 1] == 0
    assert all(v["nnz"] == v["f2"] for v in front)
    assert not model.events


def test_exact_front_matches_enumeration_of_all_supports(model, front):
    import itertools
    F = []
    for mask in itertools.product([0, 1], repeat=model.p):
        F.append([model.restricted_hinge(np.array(mask, bool)), sum(mask)])
    F = np.array(F)
    F = F[pareto_mask(F)]
    F = F[np.argsort(F[:, 1])]
    # several masks may give the same point: keep one per value of f2
    _, first = np.unique(F[:, 1], return_index=True)
    F = F[first]
    E = np.array([[v["f1"], v["f2"]] for v in front])
    assert E.shape == F.shape
    assert np.allclose(E, F, atol=1e-5)


def test_dichotomy_finds_exactly_the_extreme_points(model, front):
    sup = model.supported_points(front[-1], front[0])
    front = classify_front(front, sup)
    F = {(round(v["f1"], 5), v["f2"]) for v in front}
    assert {(round(v["f1"], 5), v["f2"]) for v in sup} <= F
    assert [v["extreme"] for v in front] == [v["found_by_dichotomy"] for v in front]


def test_small_big_m_is_detected_and_increased(data):
    m = SparseSVMMILP(*data, M=1e-3)
    with pytest.warns(BigMWarning):
        v = m.solve_k(2)
    assert m.events and m.M > 1e-3
    assert np.isclose(v["f1"], SparseSVMMILP(*data).solve_k(2)["f1"], atol=1e-5)


def test_three_objective_representation(model, front):
    rep = model.representation_3obj(front, n_eps=4)
    F = np.array([[v["f1"], v["f2"], v["f3"]] for v in rep])
    assert pareto_mask(F).all()
    assert all(v["f3"] <= v["eps"] * (1 + 1e-6) + 1e-9 for v in rep)

