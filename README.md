# mo-svm: Multi-objective optimization for Support Vector Machines

Training and tuning an SVM always means trading one goal against another: a wide margin against a low training error, or accuracy against model size. Instead of hiding these trade-offs inside a single hyperparameter, this project treats them as **multi-objective optimization problems** and computes their **Pareto fronts**, first for a convex continuous problem, then for a mixed-integer linear program (MILP) where exact and approximate methods can be compared.

## 1. The linear SVM as a bi-objective problem

For data $(x_i, y_i)$ with $y_i \in \{-1, +1\}$:

$$
\min_{w,b,\xi}\; \Big( f_1 = \tfrac12\|w\|^2,\;\; f_2 = \textstyle\sum_i \xi_i \Big)
\quad \text{s.t.}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\;\; \xi_i \ge 0 .
$$

* $f_1$ measures complexity (it is inversely related to the margin $2/\|w\|$).
* $f_2$ is the total hinge loss.

Three scalarisations are implemented, all solved as convex QPs with `cvxpy`:

| Method | Subproblem | Remark |
|---|---|---|
| Weighted sum | $\min f_1 + C f_2$ | This is exactly the classical C-SVM (fixed grid of C values). |
| ε-constraint | $\min f_2 \;\text{s.t.}\; f_1 \le \varepsilon$ | Gives direct control on the margin. |
| Dichotomic search | $\min \lambda_1 f_1 + \lambda_2 f_2$, $\lambda$ adaptive | Aneja and Nair (1979), see below. |

The **dichotomic search** starts from the two lexicographic optima (min $f_1$ then $f_2$, and min $f_2$ then $f_1$). For two neighbouring points $y^a, y^c$ it solves the weighted sum with $\lambda = (y^a_2 - y^c_2,\; y^c_1 - y^a_1)$, the normal of the segment $[y^a, y^c]$; a new point below that segment is added and the search recurses on both sides, otherwise the segment is final. On this strictly convex front every point is extreme, so a tolerance (0.001 in normalised objective space) decides when to stop: the search placed 21 points where the front bends, in 0.25 s. A test checks that every dichotomic point lies on the front obtained by a dense grid of 300 weighted sums.

![linear front](figures/linear_pareto_front.png)

## 2. Model selection of an RBF SVM with NSGA-II

Decision variables: $\log_{10} C \in [-2, 3]$ and $\log_{10}\gamma \in [-4, 1]$.
Objectives (minimised): 5-fold cross-validated error, and fraction of training points kept as support vectors (a proxy for model size and prediction cost). The front is found with the evolutionary algorithm NSGA-II (`pymoo`) on the Wisconsin breast cancer data, and each Pareto model is then evaluated on a held-out test set.

![rbf front](figures/rbf_nsga2_front.png)

The test errors show that the model with the lowest cross-validation error is not necessarily the best one on new data: the front gives a set of candidates to choose from rather than a single answer.

## 3. Feature selection as a multi-objective MILP

### Formulation

On standardised data, with $p$ features and binary selection variables $z_j$:

$$
\begin{aligned}
\min\;\; & \Big( f_1 = \textstyle\sum_i \xi_i,\;\; f_2 = \sum_j z_j,\;\; f_3 = \sum_j (w^+_j + w^-_j) \Big) \\
\text{s.t.}\;\; & y_i\big((w^+ - w^-)^\top x_i + b\big) \ge 1 - \xi_i, && i = 1..n \\
& w^+_j + w^-_j \le M z_j, && j = 1..p \\
& w^+, w^- \ge 0,\;\; \xi \ge 0,\;\; b \in \mathbb{R},\;\; z \in \{0, 1\}^p .
\end{aligned}
$$

$f_1$ is the hinge loss, $f_2$ the number of selected features and $f_3 = \|w\|_1$. Every subproblem is solved with `scipy.optimize.milp` (HiGHS).

**Choice of M.** With $k = p$ the cardinality constraint is inactive and the problem is the LP "min $f_1$, then min $f_3$". Its solution $w^{LP}$ gives the default $M = 10 \max_j |w^{LP}_j|$: it never cuts the unconstrained optimum, and the factor 10 leaves room for sparser models, whose coefficients grow when correlated features are removed. Because a too small M silently changes the problem, each solution is checked: (i) no selected feature may reach $|w_j| = M$, and (ii) the LP restricted to the selected features, solved without big-M, must not reach a lower hinge loss. If a check fails, M is multiplied by 10, a warning is raised and the subproblem is solved again. These checks are necessary conditions, not a proof. When $f_3 \le \varepsilon$ is imposed (part c), $M = \varepsilon$ is valid by construction, since $|w_j| \le f_3$.

### a) Exact bi-objective front $(f_1, f_2)$

$f_2$ takes the values $0, 1, \dots, p$, so the ε-constraint method on $f_2$ is exact. Let $f_1^*(k) = \min f_1$ s.t. $f_2 \le k$. The point with $k$ features is non-dominated if and only if $f_1^*(k) < f_1^*(k-1)$ (otherwise a smaller model has the same loss), and the sweep $k = 0, 1, \dots$ stops when $f_1^*(k) = 0$. This replaces the lexicographic step "min $f_2$ s.t. $f_1 \le f_1^*(k)$", a much harder MILP (for $f_1^* = 0$ it asks for the sparsest separating hyperplane). For each point, the reported $w$ is the minimal L1 norm solution on the selected support (an LP). A test compares the front with the brute-force enumeration of all $2^p$ supports on a small instance.

### b) Supported and non-supported points

The dichotomic search of part 1 is applied to the weighted-sum MILP $\min \lambda_1 f_1 + \lambda_2 f_2$. It returns the extreme supported points only: a point that lies strictly above the convex hull of the front minimises no weighted sum, whatever the weights. These **non-supported** points are found by the ε-constraint method and shown in red below.

### c) Three objectives $(f_1, f_2, f_3)$: a representation

For each point of the bi-objective front with $k > 0$ features, the L1 norm is capped on a grid $\varepsilon = f_3^{(k)} \cdot j / 8$, $j = 1..8$, and $\min f_1$ s.t. $f_2 \le k$, $f_3 \le \varepsilon$ is solved. This gives a **representation** of the non-dominated set, not the exact set: with two continuous objectives the non-dominated set of a multi-objective MILP is a union of curve pieces (here, for a fixed support, a convex piecewise linear curve in $(f_3, f_1)$), and a finite grid only samples it. Computing it exactly is an open question for three objectives or more.

![milp fronts](figures/milp_fronts.png)

## 4. Exact versus approximate: NSGA-II on feature masks

The same bi-objective problem $(f_1, f_2)$ is solved approximately with NSGA-II (`pymoo`): each individual is a binary mask of features, evaluated by the hinge-loss LP with the excluded features fixed to 0 (40 individuals, 60 generations, seed 0). Both fronts are compared with the hypervolume for the common reference point $(246.4, 31)$.

![exact vs NSGA-II](figures/exact_vs_nsga2.png)

## Why weighted sums are not enough in the mixed-integer case

* **Convex continuous case (part 1).** The objectives are convex and the feasible set is convex, so the image of the feasible set, extended by the non-negative orthant, is convex. Every Pareto-optimal point then minimises some weighted sum (with non-negative weights), and the weighted sum and the ε-constraint methods describe the same front: in the figure of part 1, the three sets of points lie on the same curve.
* **Mixed-integer case (part 3).** The integer variables make the image non-convex. A weighted sum only reaches the **supported** points, on the boundary of the convex hull of the front; the **non-supported** points, inside the hull, are missed whatever the weights. In the figure of part 3, the point with 4 features (red square) lies above the segment that joins its neighbours, so no weighted sum can find it, while the ε-constraint method does. Exact methods for multi-objective MILPs (ε-constraint, two-phase methods, multi-objective branch-and-bound) are needed to obtain the complete non-dominated set.

## Results

All numbers below are written by `experiments/run_all.py` into `figures/results.json`. The MILP parts use the same train/test split of the breast cancer data as part 2 (426 training, 143 test points); **the training set is subsampled to 300 points** (stratified, seed 0), because on the full training set the exact sweep did not finish in reasonable time in preliminary runs (the MILP time grows quickly with $k$).

| Quantity | Value |
|---|---|
| training points (subsample) / features | 300 / 30 |
| non-dominated points $(f_1, f_2)$ | 6 |
| supported (all extreme) / non-supported | 5 / 1 |
| weighted-sum MILPs in the dichotomic search | 7 |
| big-M: initial, final | 59.9, 5986 (2 increases, at $k = 5$) |
| time: exact front (ε-constraint, 6 MILPs) | 269 s |
| time: dichotomic search | 200 s |
| time: 3-objective representation (39 points) | 822 s |
| time: NSGA-II (2400 evaluations, 2044 distinct LPs) | 51 s |
| hypervolume: exact / NSGA-II | 7309.70 / 7309.70 |
| relative hypervolume gap | 3.5e-14 |
| exact points recovered by NSGA-II | 6 / 6 |

Models of the exact front (errors are classification error rates):

| features $k$ | selected features | hinge loss $f_1$ | $\|w\|_1$ | supported | train error | test error |
|---|---|---|---|---|---|---|
| 0 | none (constant classifier) | 224.00 | 0.00 | yes | 37.3% | 37.1% |
| 1 | worst perimeter | 56.60 | 3.61 | yes | 9.3% | 9.1% |
| 2 | worst area, worst smoothness | 28.38 | 11.24 | yes | 3.7% | 4.9% |
| 3 | worst texture, worst area, worst concave points | 11.99 | 17.16 | yes | 2.0% | 5.6% |
| 4 | mean concave points, worst texture, worst area, worst smoothness | 7.72 | 52.62 | **no** | 0.7% | 3.5% |
| 5 | mean perimeter, mean concavity, mean concave points, worst texture, worst area | 0.00 | 8822.42 | yes | 0.0% | 4.9% |

Observations:

* The test error does not decrease monotonically along the front. The lowest test error (3.5%) is reached by the model with 4 features, which is non-supported: a weighted-sum method would never propose it. With 143 test points, however, the differences between the models with 2 to 5 features amount to a few misclassified points only.
* The last point has zero hinge loss (the 300 training points are linearly separable with 5 features), but only with $\|w\|_1 \approx 8822$: this nearly degenerate model is what triggered the big-M increases, and it shows why the norm $f_3$ is a useful third objective.
* On this small instance NSGA-II recovers the whole exact front. The exact method still brings what the heuristic cannot: a certificate that no better trade-off exists, and the non-supported point with the same guarantee.

## Julia port

The folder `julia/` rewrites part 3a in Julia with JuMP and HiGHS: same formulation, same choice of M and big-M checks, same ε-constraint sweep on $k$. The data are read from the CSV file exported by `run_all.py`, and a second script checks that both fronts have the same values of $k$ and the same hinge losses (absolute tolerance $10^{-5}$ plus relative tolerance $10^{-6}$).

```bash
python experiments/run_all.py                      # writes julia/data/*.csv
julia --project=julia -e "using Pkg; Pkg.instantiate()"
julia --project=julia julia/sparse_svm_front.jl    # writes julia/data/front_julia.csv
julia --project=julia julia/compare_fronts.jl      # exit code 0 if the fronts coincide
```

Tested with Julia 1.13.5, JuMP 1.33 and HiGHS.jl 1.29.

## Limitations and next steps

* **Instance size.** The exact front is computed on 300 training points and 30 features. The MILP time grows quickly with $k$, because the big-M relaxation is weak; NSGA-II is fast here but gives no guarantee.
* **Big-M.** The a posteriori checks are necessary conditions; a valid bound on $|w_j|$ for all supports, or an indicator or perspective formulation, would remove the need for M.
* **Three objectives.** Part c is a representation obtained by an ε grid, not the exact non-dominated set. With two continuous objectives the non-dominated set contains curve pieces, and computing it exactly for three objectives or more is an open problem.
* **Next step: multi-objective branch-and-bound.** The ε-constraint method solves one MILP per value of $k$ and repeats much of the same enumeration. A multi-objective branch-and-bound (or branch-and-cut) explores a single tree with lower and upper bound sets, and is the natural way to scale this experiment to more features and to three objectives.

## Repository layout

```
mosvm/pareto.py      Pareto filtering, 2-D hypervolume, dichotomic search, supported points
mosvm/primal.py      bi-objective linear SVM (weighted sum, epsilon-constraint, dichotomic search)
mosvm/milp.py        sparse linear SVM as a multi-objective MILP (scipy milp / HiGHS)
mosvm/hyper.py       NSGA-II: RBF SVM model selection, and feature masks for the MILP problem
experiments/run_all.py   reproduces every figure and figures/results.json
julia/               JuMP + HiGHS port of the exact (f1, f2) front
tests/               unit tests (pytest)
```

## Usage

```bash
pip install -r requirements.txt
pytest -q
python experiments/run_all.py   # about 24 minutes here, most of it in the MILPs
```

## Author

Ossama Sabti, [ossamasabti.me](https://ossamasabti.me)
