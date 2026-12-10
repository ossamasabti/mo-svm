# mo-svm: Multi-objective optimization for Support Vector Machines

Training and tuning an SVM always means trading one goal against another: a wide margin against a low training error, or accuracy against model size. Instead of hiding these trade-offs inside a single hyperparameter, this project treats them as **multi-objective optimization problems** and computes their **Pareto fronts**.

## 1. The linear SVM as a bi-objective problem

For data $(x_i, y_i)$ with $y_i \in \{-1, +1\}$:

$$
\min_{w,b,\xi}\; \Big( f_1 = \tfrac12\|w\|^2,\;\; f_2 = \textstyle\sum_i \xi_i \Big)
\quad \text{s.t.}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\;\; \xi_i \ge 0 .
$$

* $f_1$ measures complexity (it is inversely related to the margin $2/\|w\|$).
* $f_2$ is the total hinge loss.

Two scalarisations are implemented, both solved as convex QPs with `cvxpy`:

| Method | Subproblem | Remark |
|---|---|---|
| Weighted sum | $\min f_1 + C f_2$ | This is exactly the classical C-SVM. |
| ε-constraint | $\min f_2 \;\text{s.t.}\; f_1 \le \varepsilon$ | Gives direct control on the margin. |

Because the problem is convex, both methods recover the same front (the test suite checks that the weighted-sum solution matches scikit-learn's `SVC`).

![linear front](figures/linear_pareto_front.png)

## 2. Model selection of an RBF SVM with NSGA-II

Decision variables: $\log_{10} C \in [-2, 3]$ and $\log_{10}\gamma \in [-4, 1]$.
Objectives (minimised): 5-fold cross-validated error, and fraction of training points kept as support vectors (a proxy for model size and prediction cost). The front is found with the evolutionary algorithm NSGA-II (`pymoo`) on the Wisconsin breast cancer data, and each Pareto model is then evaluated on a held-out test set.

![rbf front](figures/rbf_nsga2_front.png)

The test errors show that the model with the lowest cross-validation error is not necessarily the best one on new data: the front gives a set of candidates to choose from rather than a single answer.

## Repository layout

```
mosvm/pareto.py      Pareto filtering and 2-D hypervolume
mosvm/primal.py      bi-objective linear SVM (weighted sum, epsilon-constraint)
mosvm/hyper.py       NSGA-II model selection for the RBF SVM
experiments/run_all.py   reproduces every figure and figures/results.json
tests/               unit tests (pytest)
```

## Usage

```bash
pip install -r requirements.txt
pytest -q
python experiments/run_all.py
```

## Possible extensions

* Fairness or robustness as a third objective.
* Exact multi-objective methods (augmented ε-constraint, AUGMECON) for the kernel case.
* Comparison of fronts with hypervolume across several datasets.

## Author

Ossama Sabti, [ossamasabti.me](https://ossamasabti.me)
