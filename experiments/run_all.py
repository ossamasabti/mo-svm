"""Reproduce all figures of the README.  Usage: python experiments/run_all.py"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mosvm import BiObjectiveLinearSVM, tune_rbf_svm_nsga2, pareto_mask, hypervolume_2d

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

F_ws = np.array([[s["f1"], s["f2"]] for s in ws])
F_ec = np.array([[s["f1"], s["f2"]] for s in ec])
ref = np.array([F_ec[:, 0].max() * 1.05, F_ec[:, 1].max() * 1.05])
results["linear"] = dict(hv_weighted_sum=hypervolume_2d(F_ws, ref),
                         hv_epsilon_constraint=hypervolume_2d(F_ec, ref),
                         n_points_ws=len(F_ws), n_points_ec=len(F_ec))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(F_ws[:, 0], F_ws[:, 1], "o", ms=5, label="weighted sum (C sweep)")
ax[0].plot(F_ec[:, 0], F_ec[:, 1], "x", ms=6, label="epsilon-constraint")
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

with open(os.path.join(FIG, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results["linear"], indent=2))
print("NSGA-II front size:", len(F))
for d in results["rbf_nsga2"]["front"]:
    print({k: round(v, 3) for k, v in d.items()})
