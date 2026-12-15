import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from mosvm.milp import SparseSVMMILP
from mosvm.hyper import select_features_nsga2


def test_nsga2_masks_are_dominated_by_or_on_the_exact_front():
    X, y = make_classification(n_samples=60, n_features=6, n_informative=4, n_redundant=0,
                               flip_y=0.15, class_sep=0.8, random_state=3)
    model = SparseSVMMILP(StandardScaler().fit_transform(X), 2 * y - 1)
    front = model.exact_front()
    res = select_features_nsga2(model, pop_size=12, n_gen=8, seed=0)
    E = {v["f2"]: v["f1"] for v in front}
    for f1, f2 in res.F:
        # the exact front gives the best loss for at most f2 features
        best = min(v for k, v in E.items() if k <= f2)
        assert f1 >= best - 1e-6
