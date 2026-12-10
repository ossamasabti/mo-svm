r"""Training a linear SVM as a bi-objective problem.

The soft-margin SVM balances two conflicting objectives:

    f1(w, b, xi) = 1/2 ||w||^2      (model complexity, inverse of the margin)
    f2(w, b, xi) = sum_i xi_i       (total hinge loss on the training set)

    subject to  y_i (w^T x_i + b) >= 1 - xi_i,  xi_i >= 0.

The classical C-SVM is the weighted-sum scalarisation  f1 + C f2.
Here the Pareto front is also computed with the epsilon-constraint method,
min f2  s.t.  f1 <= eps, which reaches every Pareto-optimal point of this
convex problem and gives an explicit control on the margin.
"""
import numpy as np
import cvxpy as cp


class BiObjectiveLinearSVM:
    def __init__(self, solver="CLARABEL"):
        self.solver = solver

    def _problem(self, X, y):
        n, d = X.shape
        w, b, xi = cp.Variable(d), cp.Variable(), cp.Variable(n)
        cons = [cp.multiply(y, X @ w + b) >= 1 - xi, xi >= 0]
        f1 = 0.5 * cp.sum_squares(w)
        f2 = cp.sum(xi)
        return w, b, xi, cons, f1, f2

    def weighted_sum(self, X, y, Cs):
        """Front obtained by sweeping C in min f1 + C f2 (the usual C-SVM)."""
        w, b, xi, cons, f1, f2 = self._problem(X, y)
        C = cp.Parameter(nonneg=True)
        prob = cp.Problem(cp.Minimize(f1 + C * f2), cons)
        out = []
        for c in Cs:
            C.value = c
            prob.solve(solver=self.solver)
            if prob.status not in ("optimal", "optimal_inaccurate"):
                continue
            out.append(dict(param=c, f1=f1.value, f2=f2.value, w=w.value.copy(), b=float(b.value)))
        return out

    def epsilon_constraint(self, X, y, eps_values):
        """Front obtained with min f2 s.t. f1 <= eps."""
        w, b, xi, cons, f1, f2 = self._problem(X, y)
        eps = cp.Parameter(nonneg=True)
        prob = cp.Problem(cp.Minimize(f2), cons + [f1 <= eps])
        out = []
        for e in eps_values:
            eps.value = e
            prob.solve(solver=self.solver)
            if prob.status not in ("optimal", "optimal_inaccurate"):
                continue
            out.append(dict(param=e, f1=f1.value, f2=f2.value, w=w.value.copy(), b=float(b.value)))
        return out

    @staticmethod
    def predict(sol, X):
        return np.where(X @ sol["w"] + sol["b"] >= 0, 1, -1)
