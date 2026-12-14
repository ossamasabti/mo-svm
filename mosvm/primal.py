r"""Training a linear SVM as a bi-objective problem.

The soft-margin SVM balances two conflicting objectives:

    f1(w, b, xi) = 1/2 ||w||^2      (model complexity, inverse of the margin)
    f2(w, b, xi) = sum_i xi_i       (total hinge loss on the training set)

    subject to  y_i (w^T x_i + b) >= 1 - xi_i,  xi_i >= 0.

The classical C-SVM is the weighted-sum scalarisation  f1 + C f2.
Here the Pareto front is also computed with the epsilon-constraint method,
min f2  s.t.  f1 <= eps, which reaches every Pareto-optimal point of this
convex problem and gives an explicit control on the margin.

The dichotomic search of Aneja and Nair (1979) computes extreme supported
points adaptively: starting from the two lexicographic optima, it solves the
weighted sum whose weight vector is orthogonal to the segment joining two
neighbouring points, and recurses until no new point is found.
"""
import numpy as np
import cvxpy as cp

from .pareto import dichotomic_search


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

    def lexicographic(self, X, y, first="f1", rtol=1e-7):
        """Lexicographic optimum: minimise ``first``, then the other objective."""
        w, b, xi, cons, f1, f2 = self._problem(X, y)
        g, h = (f1, f2) if first == "f1" else (f2, f1)
        cp.Problem(cp.Minimize(g), cons).solve(solver=self.solver)
        cap = g.value + rtol * max(1.0, abs(g.value))
        cp.Problem(cp.Minimize(h), cons + [g <= cap]).solve(solver=self.solver)
        return dict(param=first, f1=f1.value, f2=f2.value, w=w.value.copy(), b=float(b.value))

    def dichotomic(self, X, y, tol=1e-3, max_points=200):
        """Extreme supported points by the dichotomic search of Aneja and Nair.

        Every point of this strictly convex front is extreme, so ``tol``
        (in the objective space normalised by the two lexicographic points)
        sets how finely it is sampled; the weights are chosen adaptively,
        where the front bends, instead of on a fixed grid of C values.
        """
        w, b, xi, cons, f1, f2 = self._problem(X, y)
        l1, l2 = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        prob = cp.Problem(cp.Minimize(l1 * f1 + l2 * f2), cons)

        def solve_weighted(a, c):
            s = a + c                     # rescale: the minimiser is unchanged
            l1.value, l2.value = a / s, c / s
            prob.solve(solver=self.solver)
            sol = dict(param=(a / s, c / s), f1=f1.value, f2=f2.value, w=w.value.copy(), b=float(b.value))
            return (sol["f1"], sol["f2"]), sol

        pack = lambda s: ((s["f1"], s["f2"]), s)
        left = pack(self.lexicographic(X, y, first="f1"))
        right = pack(self.lexicographic(X, y, first="f2"))
        return [s for _, s in dichotomic_search(solve_weighted, left, right, tol=tol, max_points=max_points)]

    @staticmethod
    def predict(sol, X):
        return np.where(X @ sol["w"] + sol["b"] >= 0, 1, -1)
