"""Multi-objective model selection for an RBF SVM with NSGA-II.

Decision variables: log10(C) and log10(gamma).
Objectives (both minimised):
    1. cross-validated classification error,
    2. fraction of training points kept as support vectors
       (a proxy for model complexity and prediction cost).
"""
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class SVMSelectionProblem(ElementwiseProblem):
    def __init__(self, X, y, n_splits=5, seed=0):
        super().__init__(n_var=2, n_obj=2, xl=np.array([-2.0, -4.0]), xu=np.array([3.0, 1.0]))
        self.X, self.y = X, y
        self.cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def _evaluate(self, x, out, *args, **kwargs):
        C, gamma = 10 ** x[0], 10 ** x[1]
        errs, sv = [], []
        for tr, va in self.cv.split(self.X, self.y):
            model = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf"))
            model.fit(self.X[tr], self.y[tr])
            errs.append(1 - model.score(self.X[va], self.y[va]))
            sv.append(model[-1].n_support_.sum() / len(tr))
        out["F"] = [np.mean(errs), np.mean(sv)]


def tune_rbf_svm_nsga2(X, y, pop_size=30, n_gen=25, seed=0):
    problem = SVMSelectionProblem(X, y, seed=seed)
    res = minimize(problem, NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)
    return res


# ---------------------------------------------------------------------------
# Feature selection for the linear SVM with NSGA-II (approximate counterpart
# of the exact epsilon-constraint front of mosvm.milp).
# ---------------------------------------------------------------------------
from pymoo.core.problem import Problem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling


class FeatureMaskProblem(Problem):
    """Binary masks m in {0,1}^p; objectives (f1, f2) = (min hinge loss with
    the features outside m fixed to 0, |m|). Each f1 is one LP, cached."""

    def __init__(self, milp_model):
        p = milp_model.p
        super().__init__(n_var=p, n_obj=2, xl=0, xu=1, vtype=bool)
        self.model, self.cache = milp_model, {}

    def f1(self, mask):
        key = np.asarray(mask, bool).tobytes()
        if key not in self.cache:
            self.cache[key] = self.model.restricted_hinge(np.asarray(mask, bool))
        return self.cache[key]

    def _evaluate(self, M, out, *args, **kwargs):
        out["F"] = np.array([[self.f1(m), m.sum()] for m in np.asarray(M, bool)], float)


def select_features_nsga2(milp_model, pop_size=40, n_gen=60, seed=0):
    problem = FeatureMaskProblem(milp_model)
    algo = NSGA2(pop_size=pop_size, sampling=BinaryRandomSampling(), crossover=TwoPointCrossover(),
                 mutation=BitflipMutation(), eliminate_duplicates=True)
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    res.n_distinct_lp = len(problem.cache)
    return res
