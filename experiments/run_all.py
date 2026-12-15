"""Reproduce all figures of the README.  Usage: python experiments/run_all.py"""
import os, sys, json, time, csv, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mosvm import BiObjectiveLinearSVM, tune_rbf_svm_nsga2, pareto_mask, hypervolume_2d
from mosvm.milp import SparseSVMMILP, BigMWarning, classify_front
from mosvm.hyper import select_features_nsga2

# Size of the training subsample used for the MILP parts (None = full set).
# On the full training set (426 points) the sweep k = 0..5 already takes
# about 5 minutes and the hinge loss is still positive at k = 5, so the
# exact front is out of reach; 300 points keep it non-trivial.
MILP_N_SUB = 300

def log(msg):
    print(f"[run_all] {msg}", flush=True)

T_START = time.perf_counter()
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)
results = {}

# ---------- Part 1: bi-objective linear SVM ----------
X, y = make_classification(n_samples=200, n_features=2, n_redundant=0, n_informative=2,
                           n_clusters_per_class=1, class_sep=1.0, flip_y=0.05, random_state=1)
y = 2 * y - 1
X = StandardScaler().fit_transform(X)
svm = BiObjectiveLinearSVM()
ws = svm.weighted_sum(X, y, np.logspace(-3, 2, 25))
f1_max = max(s["f1"] for s in ws)
ec = svm.epsilon_constraint(X, y, np.linspace(0.02, f1_max, 25))

t0 = time.perf_counter()
dic = svm.dichotomic(X, y, tol=1e-3)
t_dic = time.perf_counter() - t0

F_ws = np.array([[s["f1"], s["f2"]] for s in ws])
F_dic = np.array([[s["f1"], s["f2"]] for s in dic])
F_ec = np.array([[s["f1"], s["f2"]] for s in ec])
ref = np.array([F_ec[:, 0].max() * 1.05, F_ec[:, 1].max() * 1.05])
results["linear"] = dict(dichotomic_tol=1e-3, hv_weighted_sum=hypervolume_2d(F_ws, ref),
                         hv_epsilon_constraint=hypervolume_2d(F_ec, ref),
                         hv_dichotomic=hypervolume_2d(F_dic, ref),
                         n_points_ws=len(F_ws), n_points_ec=len(F_ec), n_points_dichotomic=len(F_dic),
                         time_dichotomic_s=t_dic)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(F_ws[:, 0], F_ws[:, 1], "o", ms=5, label="weighted sum (C sweep)")
ax[0].plot(F_ec[:, 0], F_ec[:, 1], "x", ms=6, label="epsilon-constraint")
ax[0].plot(F_dic[:, 0], F_dic[:, 1], "+", ms=9, c="k", label="dichotomic search")
ax[0].set_xlabel(r"$f_1 = \frac{1}{2}\|w\|^2$ (complexity)")
ax[0].set_ylabel(r"$f_2 = \sum_i \xi_i$ (hinge loss)")
ax[0].set_title("Pareto front of the linear soft-margin SVM")
ax[0].legend()
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 200),
                     np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 200))
ax[1].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12, edgecolor="k", lw=.3)
for s, c in zip([ec[0], ec[len(ec) // 2], ec[-1]], ["#1b9e77", "#d95f02", "#7570b3"]):
    Z = (np.c_[xx.ravel(), yy.ravel()] @ s["w"] + s["b"]).reshape(xx.shape)
    ax[1].contour(xx, yy, Z, levels=[0], colors=[c])
    ax[1].plot([], [], c=c, label=fr"$\varepsilon$ = {s['param']:.2f}")
ax[1].set_title("Decision boundaries along the front")
ax[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, "linear_pareto_front.png"), dpi=150)

# ---------- Part 2: NSGA-II model selection for RBF SVM ----------
Xb, yb = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=0)
res = tune_rbf_svm_nsga2(Xtr, ytr, pop_size=40, n_gen=40, seed=0)
F, Xs = res.F, res.X
_, keep = np.unique(np.round(F, 4), axis=0, return_index=True)
F, Xs = F[keep], Xs[keep]
order = np.argsort(F[:, 1]); F, Xs = F[order], Xs[order]
results["rbf_nsga2"] = dict(front=[dict(log10_C=float(a), log10_gamma=float(g), cv_error=float(e), sv_fraction=float(s))
                                   for (a, g), (e, s) in zip(Xs, F)])

from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
test_err = []
for a, g in Xs:
    m = make_pipeline(StandardScaler(), SVC(C=10 ** a, gamma=10 ** g)).fit(Xtr, ytr)
    test_err.append(1 - m.score(Xte, yte))
for d, t in zip(results["rbf_nsga2"]["front"], test_err):
    d["test_error"] = float(t)

fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(F[:, 1], F[:, 0], "o-", label="NSGA-II front (5-fold CV error)")
ax.plot(F[:, 1], test_err, "s--", alpha=.7, label="same models, held-out test error")
ax.set_xlabel("fraction of support vectors (complexity)")
ax.set_ylabel("classification error")
ax.set_title("RBF SVM: error vs complexity (breast cancer data)")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "rbf_nsga2_front.png"), dpi=150)

# ---------- Part 3: sparse linear SVM as a multi-objective MILP ----------
# Same breast cancer split as Part 2; the MILP uses the training set
# (subsampled if MILP_N_SUB is set), standardised with its own statistics.
Xm, ym = Xtr, ytr
if MILP_N_SUB is not None and MILP_N_SUB < len(Xtr):
    Xm, _, ym, _ = train_test_split(Xtr, ytr, train_size=MILP_N_SUB, stratify=ytr, random_state=0)
scaler = StandardScaler().fit(Xm)
Xm_s, ym_s = scaler.transform(Xm), 2 * ym - 1
Xte_s, yte_s = scaler.transform(Xte), 2 * yte - 1

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", BigMWarning)
    milp = SparseSVMMILP(Xm_s, ym_s)
    log(f"MILP: n = {len(Xm_s)}, p = {milp.p}, M = {milp.M:.3g}")
    M0 = milp.M
    front = milp.exact_front()
    log(f"exact front: {len(front)} points in {milp.front_stats_['time']:.1f} s")
    sup = milp.supported_points(front[-1], front[0])
    front = classify_front(front, sup)
    log(f"dichotomy: {len(sup)} points in {milp.supported_stats_['time']:.1f} s")
    rep = milp.representation_3obj(front, n_eps=8)
    log(f"3-objective representation: {len(rep)} points in {milp.rep_stats_['time']:.1f} s")
bigm_warnings = [str(w.message) for w in caught if issubclass(w.category, BigMWarning)]

def test_error(v):
    return float(np.mean(SparseSVMMILP.predict(v, Xte_s) != yte_s))

F_ex = np.array([[v["f1"], v["f2"]] for v in front], float)
results["milp"] = dict(
    n_train=int(len(Xm_s)), n_train_full=int(len(Xtr)), n_test=int(len(Xte)),
    n_features=int(milp.p), subsampled=bool(len(Xm_s) < len(Xtr)),
    feature_names=[str(f) for f in load_breast_cancer().feature_names],
    big_M_initial=float(M0), big_M_final=float(milp.M), big_M_events=milp.events,
    big_M_warnings=bigm_warnings,
    n_nondominated=len(front),
    n_supported=int(sum(v["supported"] for v in front)),
    n_extreme_supported=int(sum(v["extreme"] for v in front)),
    n_nonsupported=int(sum(not v["supported"] for v in front)),
    n_found_by_dichotomy=len(sup),
    time_exact_front_s=milp.front_stats_["time"], n_milp_exact_front=len(milp.front_stats_["sweep"]),
    time_dichotomic_s=milp.supported_stats_["time"], n_weighted_sums=milp.supported_stats_["n_weighted_sums"],
    n_solver_calls_dichotomic=milp.supported_stats_["n_solves"], n_solver_calls_exact_front=milp.front_stats_["n_solves"],
    time_representation_3obj_s=milp.rep_stats_["time"], n_points_representation_3obj=len(rep),
    front=[dict(k=int(v["f2"]), hinge_loss=v["f1"], l1_norm=v["f3"],
                features=np.flatnonzero(np.abs(v["w"]) > 1e-7).tolist(),
                supported=v["supported"], extreme=v["extreme"],
                train_error=float(np.mean(SparseSVMMILP.predict(v, Xm_s) != ym_s)),
                test_error=test_error(v)) for v in front],
    representation_3obj=[dict(hinge_loss=v["f1"], k=int(v["f2"]), l1_norm=v["f3"], eps=v["eps"],
                              test_error=test_error(v)) for v in rep],
)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ext = np.array([v["extreme"] for v in front]); supm = np.array([v["supported"] for v in front])
H = F_ex[ext]
ax[0].plot(H[:, 1], H[:, 0], "-", c="#1f77b4", lw=1, alpha=.6, label="convex hull (weighted sums)")
ax[0].plot(F_ex[ext, 1], F_ex[ext, 0], "o", c="#1f77b4", ms=8, label="supported, found by dichotomy")
if (supm & ~ext).any():
    ax[0].plot(F_ex[supm & ~ext, 1], F_ex[supm & ~ext, 0], "o", c="#2ca02c", ms=8, label="supported, not extreme")
ax[0].plot(F_ex[~supm, 1], F_ex[~supm, 0], "s", c="#d62728", ms=8, label="non-supported")
ax[0].set_xlabel(r"$f_2$ = number of selected features")
ax[0].set_ylabel(r"$f_1 = \sum_i \xi_i$ (hinge loss)")
ax[0].set_title("Exact non-dominated set of the MILP (f1, f2)")
ax[0].legend()
cmap = plt.get_cmap("viridis")
ks = sorted({v["f2"] for v in rep if v["f2"] > 0})
for i, k in enumerate(ks):
    P = np.array(sorted([(v["f3"], v["f1"]) for v in rep if v["f2"] == k]))
    ax[1].plot(P[:, 0], P[:, 1], "o-", ms=3, c=cmap(i / max(1, len(ks) - 1)), label=f"k = {k}")
ax[1].set_xscale("log")
ax[1].set_xlabel(r"$f_3 = \|w\|_1$ (log scale)")
ax[1].set_ylabel(r"$f_1$ (hinge loss)")
ax[1].set_title("Representation of the (f1, f2, f3) non-dominated set")
ax[1].legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "milp_fronts.png"), dpi=150)

# ---------- Part 4: exact front vs NSGA-II on feature masks ----------
t0 = time.perf_counter()
GA_POP, GA_GEN = 40, 60
res_ga = select_features_nsga2(milp, pop_size=GA_POP, n_gen=GA_GEN, seed=0)
t_ga = time.perf_counter() - t0
log(f"NSGA-II on masks: {t_ga:.1f} s")
F_ga = np.unique(np.round(res_ga.F, 9), axis=0)
F_ga = F_ga[pareto_mask(F_ga)]
F_ga = F_ga[np.argsort(F_ga[:, 1])]
ref_hv = np.array([1.1 * F_ex[:, 0].max(), milp.p + 1.0])
hv_ex, hv_ga = hypervolume_2d(F_ex, ref_hv), hypervolume_2d(F_ga, ref_hv)
match = lambda a, b: a[1] == b[1] and abs(a[0] - b[0]) <= 1e-6 * max(1.0, abs(b[0]))
n_found = sum(any(match(g, e) for g in F_ga) for e in F_ex)
results["exact_vs_nsga2"] = dict(
    reference_point=ref_hv.tolist(), hv_exact=hv_ex, hv_nsga2=hv_ga,
    hv_relative_gap=(hv_ex - hv_ga) / hv_ex,
    n_exact_points=len(F_ex), n_nsga2_points=len(F_ga), n_exact_points_found_by_nsga2=int(n_found),
    time_exact_s=milp.front_stats_["time"], time_nsga2_s=t_ga,
    nsga2_pop_size=GA_POP, nsga2_generations=GA_GEN,
    nsga2_evaluations=int(res_ga.algorithm.evaluator.n_eval), nsga2_distinct_lps=int(res_ga.n_distinct_lp),
    nsga2_front=[dict(hinge_loss=float(a), k=int(b)) for a, b in F_ga],
)

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.step(F_ex[:, 1], F_ex[:, 0], where="post", c="#1f77b4", alpha=.4)
ax.plot(F_ex[:, 1], F_ex[:, 0], "o", c="#1f77b4", ms=9, mfc="none", mew=2, label="exact (epsilon-constraint MILP)")
ax.plot(F_ga[:, 1], F_ga[:, 0], "x", c="#ff7f0e", ms=8, mew=2, label="NSGA-II on feature masks")
ax.set_xlabel(r"$f_2$ = number of selected features")
ax.set_ylabel(r"$f_1$ (hinge loss)")
ax.set_title(f"Exact vs approximate front (HV gap {100 * (hv_ex - hv_ga) / hv_ex:.2f}%)")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "exact_vs_nsga2.png"), dpi=150)

# ---------- data for the Julia port (julia/) ----------
JL = os.path.join(os.path.dirname(__file__), "..", "julia", "data")
os.makedirs(JL, exist_ok=True)
with open(os.path.join(JL, "train_std.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow([f"x{j + 1}" for j in range(milp.p)] + ["y"])
    for xi, yi in zip(Xm_s, ym_s):
        wr.writerow([repr(float(v)) for v in xi] + [int(yi)])
with open(os.path.join(JL, "front_python.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["k", "hinge_loss"])
    for v in front:
        wr.writerow([int(v["f2"]), repr(float(v["f1"]))])

results["time_total_s"] = time.perf_counter() - T_START
with open(os.path.join(FIG, "results.json"), "w") as f:
    json.dump(results, f, indent=2, default=float)
print(json.dumps(results["linear"], indent=2))
print("NSGA-II front size:", len(F))
for d in results["rbf_nsga2"]["front"]:
    print({k: round(v, 3) for k, v in d.items()})
print(json.dumps({k: v for k, v in results["milp"].items() if k not in ("front", "representation_3obj")}, indent=2))
print(json.dumps({k: v for k, v in results["exact_vs_nsga2"].items() if k != "nsga2_front"}, indent=2))
