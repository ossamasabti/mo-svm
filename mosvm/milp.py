r"""Linear SVM with feature selection as a multi-objective MILP.

On standardised data (x_i, y_i), y_i in {-1, +1}, i = 1..n, j = 1..p:

    variables   w = w+ - w-,  w+, w- >= 0,  b free,  xi_i >= 0,  z_j in {0, 1}
    constraints y_i (w . x_i + b) >= 1 - xi_i              (hinge)
                w+_j + w-_j <= M z_j                       (big-M link)
    objectives  f1 = sum_i xi_i                            (hinge loss)
                f2 = sum_j z_j                             (selected features)
                f3 = sum_j (w+_j + w-_j)                   (L1 norm of w)

All problems are solved with scipy.optimize.milp (HiGHS).

Choice of M
-----------
With the cardinality constraint inactive (k = p) the MILP reduces to the LP
"min f1, then min f3", whose solution w_LP is computed first. The default is
M = 10 * max_j |w_LP_j|: it never cuts the unconstrained optimum, and the
factor 10 leaves room for sparser models, whose coefficients grow when
correlated features are dropped. Since a too small M silently changes the
problem, every solution is checked a posteriori:
  * no selected feature may saturate the big-M constraint, and
  * the LP restricted to the selected features, solved without big-M, must
    not reach a lower hinge loss.
If either check fails, M is multiplied by 10, a BigMWarning is issued, the
event is logged in ``self.events`` and the problem is solved again.
The reported solution is, among the solutions with the support chosen
by the MILP and the same hinge loss, the one of minimal L1 norm (an LP
without big-M); the checks apply to it. They are necessary conditions only: they do not prove that no other
support would do better with |w_j| > M.

When the L1 norm is capped (f3 <= eps, part c), M = eps is valid by
construction, because |w_j| <= w+_j + w-_j <= f3 <= eps.
"""
import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .pareto import dichotomic_search, pareto_mask, supported_mask


class BigMWarning(UserWarning):
    """Raised when the big-M constant had to be increased."""


class SparseSVMMILP:
    OBJECTIVES = ("f1", "f2", "f3")

    def __init__(self, X, y, M=None, M_factor=10.0, mip_rel_gap=1e-9, time_limit=None,
                 rtol=1e-7, max_M_increases=6):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if not set(np.unique(y)) <= {-1.0, 1.0}:
            raise ValueError("labels must be in {-1, +1}")
        self.X, self.y = X, y
        self.n, self.p = n, p = X.shape
        self.N = 3 * p + 1 + n
        self.iwp, self.iwm = np.arange(p), np.arange(p, 2 * p)
        self.ib = 2 * p
        self.ixi = np.arange(2 * p + 1, 2 * p + 1 + n)
        self.iz = np.arange(2 * p + 1 + n, 3 * p + 1 + n)
        self.rtol, self.mip_rel_gap, self.time_limit = rtol, mip_rel_gap, time_limit
        self.max_M_increases = max_M_increases

        YX = y[:, None] * X
        self.A_hinge = sp.hstack([YX, -YX, y[:, None], sp.eye(n), sp.csr_matrix((n, p))]).tocsr()
        self.cost = {o: np.zeros(self.N) for o in self.OBJECTIVES}
        self.cost["f1"][self.ixi] = 1.0
        self.cost["f2"][self.iz] = 1.0
        self.cost["f3"][np.r_[self.iwp, self.iwm]] = 1.0

        self.n_solves, self.solve_time, self.events = 0, 0.0, []
        lp = self.lp_solution()
        self.w_lp_ = lp["w"]
        self.M = float(M) if M is not None else M_factor * max(np.abs(lp["w"]).max(), 1e-3)

    # ------------------------------------------------------------------ core
    def _solve(self, cost, caps, M, integer=True, zero=None):
        """min cost.x under hinge, big-M (if integer) and objective caps."""
        p = self.p
        lb, ub = np.zeros(self.N), np.full(self.N, np.inf)
        lb[self.ib] = -np.inf
        ub[self.iz] = 1.0 if integer else 0.0
        if zero is not None:
            ub[self.iwp[zero]] = ub[self.iwm[zero]] = 0.0
        cons = [LinearConstraint(self.A_hinge, 1.0, np.inf)]
        if integer:
            A_M = sp.hstack([sp.eye(p), sp.eye(p), sp.csr_matrix((p, 1 + self.n)), -M * sp.eye(p)])
            cons.append(LinearConstraint(A_M.tocsr(), -np.inf, 0.0))
        for o, cap in caps.items():
            cons.append(LinearConstraint(self.cost[o][None, :], -np.inf, cap))
        integrality = np.zeros(self.N)
        if integer:
            integrality[self.iz] = 1
        opts = {"mip_rel_gap": self.mip_rel_gap}
        if self.time_limit is not None:
            opts["time_limit"] = self.time_limit
        t = time.perf_counter()
        res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub), options=opts)
        self.solve_time += time.perf_counter() - t
        self.n_solves += 1
        if res.status != 0:
            raise RuntimeError(f"HiGHS did not prove optimality (status {res.status}): {res.message}")
        return res.x

    def _values(self, x):
        wp, wm = x[self.iwp], x[self.iwm]
        w = wp - wm
        return dict(w=w, b=float(x[self.ib]), f1=float(x[self.ixi].sum()),
                    f2=int(round(x[self.iz].sum())), f3=float((wp + wm).sum()),
                    nnz=int((np.abs(w) > 1e-7).sum()), z=np.round(x[self.iz]).astype(int),
                    abs_w=wp + wm)

    def _cap(self, obj, value):
        if obj == "f2":
            return float(round(value))
        return value + self.rtol * max(1.0, abs(value))

    def _lex(self, order, caps, M, integer=True, zero=None, first_cost=None):
        """Lexicographic optimisation of the objectives in ``order``.

        If ``first_cost`` is given, the weighted objective first_cost.x is
        minimised first; f1 and f2 are then frozen at its optimum and the
        objectives of ``order`` are used as tie-breakers.
        """
        caps = dict(caps)
        if first_cost is not None:
            v = self._values(self._solve(first_cost, caps, M, integer, zero))
            caps["f1"], caps["f2"] = self._cap("f1", v["f1"]), self._cap("f2", v["f2"])
        for o in order:
            v = self._values(self._solve(self.cost[o], caps, M, integer, zero))
            caps[o] = self._cap(o, v[o])
        return v

    def _solve_refine(self, cost, caps, M=None, full_support=False):
        """One MILP, then an LP refinement on the support it selects.

        The MILP minimises ``cost`` under ``caps``. Its support S (z_j = 1,
        or every feature if ``full_support``) is then kept fixed and, without
        any big-M, the LP min f3 s.t. f1 <= f1(MILP) gives the reported
        solution: among the solutions with the same support and hinge loss,
        the one of minimal L1 norm. It is optimal for the MILP as long as
        no |w_j| reaches M, which is checked, together with the LP min f1
        on S without big-M (see the module docstring). ``M`` given means a
        big-M valid by construction: the checks are then skipped.
        """
        fixed = M is not None
        lp_caps = {o: c for o, c in caps.items() if o != "f2"}
        for _ in range(self.max_M_increases + 1):
            M_use = M if fixed else self.M
            v0 = self._values(self._solve(cost, caps, M_use))
            sel = np.ones(self.p, bool) if full_support else v0["z"] == 1
            f1_free = self._solve_lp_f1(lp_caps, sel)
            # f1_free is the exact loss of the selected support; it can exceed
            # the MILP value by the integrality tolerance (z_j ~ 1e-6 > 0)
            rc = dict(lp_caps, f1=self._cap("f1", f1_free))
            v = self._values(self._solve(self.cost["f3"], rc, None, integer=False, zero=~sel))
            # report the optimal value; the refined w reaches it up to rtol
            v["f1_w"], v["f1"] = v["f1"], f1_free
            v["f2"], v["M"], v["f1_milp"] = v["nnz"], M_use, v0["f1"]
            if fixed:
                return v
            saturated = np.where(v["abs_w"] >= M_use * (1 - 1e-6))[0]
            gap = v0["f1"] - f1_free
            if len(saturated) == 0 and gap <= 1e-5 * max(1.0, v0["f1"]):
                return v
            reason = (f"saturated features {saturated.tolist()}" if len(saturated)
                      else f"restricted LP without big-M lowers f1 by {gap:.3g}")
            self.events.append(dict(caps=dict(caps), M_old=M_use, M_new=10 * M_use, reason=reason))
            warnings.warn(f"big-M too small (M={M_use:.3g}, {reason}); M -> {10 * M_use:.3g}", BigMWarning)
            self.M = 10 * M_use
        raise RuntimeError("big-M still binding after the maximal number of increases")

    def _solve_lp_f1(self, caps, sel):
        return self._values(self._solve(self.cost["f1"], caps, None, integer=False, zero=~sel))["f1"]

    # ------------------------------------------------------------- problems
    def lp_solution(self):
        """L1 SVM without cardinality constraint (an LP): min f1, then min f3."""
        v = self._lex(("f1", "f3"), {}, None, integer=False)
        v["f2"] = v["nnz"]
        return v

    def solve_k(self, k):
        """epsilon-constraint on the cardinality: min f1 s.t. f2 <= k.

        For k >= p the cardinality constraint is inactive and the solution
        is refined on all features, so it coincides with ``lp_solution``.
        """
        return self._solve_refine(self.cost["f1"], {"f2": float(k)}, full_support=k >= self.p)

    def exact_front(self, f1_zero=1e-6):
        """Exact non-dominated set of (f1, f2) by the epsilon-constraint on k.

        Let f1*(k) = min f1 s.t. f2 <= k, for k = 0, 1, ..., p. f1* is
        non-increasing, and the point of value k is non-dominated if and only
        if f1*(k) < f1*(k - 1): otherwise a model with fewer features has
        the same loss. This replaces the lexicographic step min f2 s.t.
        f1 <= f1*(k), which is a much harder MILP (when f1*(k) = 0 it asks
        for the sparsest separating hyperplane). The sweep stops once
        f1*(k) = 0, because no later point can be non-dominated.
        """
        t, s = time.perf_counter(), self.n_solves
        pts, ks, prev = [], [], np.inf
        for k in range(self.p + 1):
            v = self.solve_k(k)
            v["k"] = k
            ks.append(dict(k=k, f1=v["f1"]))
            if v["f1"] < prev - 1e-6 * max(1.0, v["f1"]):
                pts.append(v)
                prev = v["f1"]
            if v["f1"] <= f1_zero:
                break
        F = np.array([[v["f1"], v["f2"]] for v in pts])
        pts = [v for v, keep in zip(pts, pareto_mask(F)) if keep]
        pts.sort(key=lambda v: v["f2"])
        self.front_stats_ = dict(time=time.perf_counter() - t, n_solves=self.n_solves - s, sweep=ks)
        return pts

    def supported_points(self, left, right, tol=1e-9):
        """Extreme supported points of (f1, f2) by the dichotomic search.

        ``left`` and ``right`` are the lexicographic optima (min f1 then f2,
        and min f2 then f1): the last and the first point of ``exact_front``.
        Each weighted sum l1 f1 + l2 f2 is one MILP.
        """
        t, s = time.perf_counter(), self.n_solves
        calls = []

        def solve_weighted(l1, l2):
            calls.append((l1, l2))
            v = self._solve_refine(l1 * self.cost["f1"] + l2 * self.cost["f2"], {})
            return (v["f1"], v["f2"]), v

        out = dichotomic_search(solve_weighted, ((left["f1"], left["f2"]), left),
                                ((right["f1"], right["f2"]), right), tol=tol)
        self.supported_stats_ = dict(time=time.perf_counter() - t, n_solves=self.n_solves - s,
                                     n_weighted_sums=len(calls))
        return [v for _, v in out]

    def representation_3obj(self, front, n_eps=8):
        """Representation (not the exact set) of the (f1, f2, f3) non-dominated set.

        For each point of the exact (f1, f2) front with k = f2 > 0, the L1
        norm is capped on the grid eps = f3_k * j / n_eps, j = 1..n_eps,
        where f3_k is the L1 norm of that point, and min f1 s.t. f2 <= k,
        f3 <= eps is solved (then min f3 on the support). Here M = eps is
        valid by construction. With two continuous objectives the
        non-dominated set of a MOMILP contains segments and curves, so a
        finite grid only samples it.
        """
        t, s = time.perf_counter(), self.n_solves
        pts = []
        for p in front:
            k = p["f2"]
            if k == 0:
                pts.append(dict(p, k=0, eps=0.0))
                continue
            for eps in p["f3"] * np.arange(1, n_eps + 1) / n_eps:
                v = self._solve_refine(self.cost["f1"], {"f2": float(k), "f3": float(eps)}, M=float(eps))
                v.update(k=int(k), eps=float(eps))
                pts.append(v)
        F = np.array([[v["f1"], v["f2"], v["f3"]] for v in pts])
        _, first = np.unique(np.round(F, 6), axis=0, return_index=True)
        first = sorted(first)
        pts, F = [pts[i] for i in first], F[first]
        pts = [v for v, keep in zip(pts, pareto_mask(F)) if keep]
        self.rep_stats_ = dict(time=time.perf_counter() - t, n_solves=self.n_solves - s)
        return pts

    def restricted_hinge(self, mask):
        """min f1 with the features outside ``mask`` fixed to 0 (an LP)."""
        mask = np.asarray(mask, bool)
        return self._solve_lp_f1({}, mask)

    @staticmethod
    def predict(sol, X):
        return np.where(X @ sol["w"] + sol["b"] >= 0, 1, -1)


def classify_front(front, supported):
    """Flags each exact point as extreme supported (found by the dichotomy),
    supported (on the convex hull) or non-supported."""
    F = np.array([[v["f1"], v["f2"]] for v in front])
    sup, ext = supported_mask(F, tol=1e-7)
    found = {v["f2"] for v in supported}
    for v, s, e in zip(front, sup, ext):
        v["supported"], v["extreme"], v["found_by_dichotomy"] = bool(s), bool(e), v["f2"] in found
    return front
