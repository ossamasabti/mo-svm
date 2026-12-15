# Exact (f1, f2) front of the sparse linear SVM MILP, with JuMP and HiGHS.
# Port of SparseSVMMILP.exact_front (mosvm/milp.py), same formulation:
#
#   min f1 = sum(xi)  s.t.  y_i (w . x_i + b) >= 1 - xi_i,  w = wp - wm,
#                           wp_j + wm_j <= M z_j,  sum(z) <= k,
#                           wp, wm, xi >= 0,  z binary,
#
# for k = 0, 1, ..., p; the point of value k is non-dominated iff
# f1*(k) < f1*(k - 1), and the sweep stops once f1*(k) = 0.
#
# Usage (from the repository root, after `python experiments/run_all.py`):
#   julia --project=julia -e "using Pkg; Pkg.instantiate()"
#   julia --project=julia julia/sparse_svm_front.jl
# Reads  julia/data/train_std.csv  (standardised features, labels in {-1, 1}),
# writes julia/data/front_julia.csv.

using JuMP, HiGHS, DelimitedFiles, Printf

const RTOL = 1e-7

function load(path)
    data, header = readdlm(path, ',', Float64; header=true)
    return data[:, 1:end-1], data[:, end]
end

"""Builds the model; `integer=false` drops z and big-M (the LP on a support)."""
function build(X, y; integer=true, M=Inf, k=nothing, support=nothing)
    n, p = size(X)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    set_attribute(m, "mip_rel_gap", 1e-9)
    @variable(m, wp[1:p] >= 0)
    @variable(m, wm[1:p] >= 0)
    @variable(m, b)
    @variable(m, xi[1:n] >= 0)
    @constraint(m, [i = 1:n], y[i] * (sum(X[i, j] * (wp[j] - wm[j]) for j in 1:p) + b) + xi[i] >= 1)
    if integer
        @variable(m, z[1:p], Bin)
        @constraint(m, [j = 1:p], wp[j] + wm[j] <= M * z[j])
        k === nothing || @constraint(m, sum(z) <= k)
    end
    if support !== nothing
        for j in 1:p
            support[j] || (fix(wp[j], 0.0; force=true); fix(wm[j], 0.0; force=true))
        end
    end
    return m
end

function optimize_checked!(m)
    optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("HiGHS: $(termination_status(m))")
end

"""LP on a support: min f1, then min f3 s.t. f1 <= f1* (1 + RTOL). Returns (f1*, |w|)."""
function lp_on_support(X, y, support)
    m = build(X, y; integer=false, support=support)
    @objective(m, Min, sum(m[:xi]))
    optimize_checked!(m)
    f1 = objective_value(m)
    @constraint(m, sum(m[:xi]) <= f1 + RTOL * max(1.0, f1))
    @objective(m, Min, sum(m[:wp]) + sum(m[:wm]))
    optimize_checked!(m)
    return f1, value.(m[:wp]) .+ value.(m[:wm])
end

function exact_front(X, y; M_factor=10.0)
    n, p = size(X)
    _, absw = lp_on_support(X, y, trues(p))
    M = M_factor * max(maximum(absw), 1e-3)
    @printf("n = %d, p = %d, initial M = %.4g\n", n, p, M)
    front, prev = Tuple{Int,Float64}[], Inf
    for k in 0:p
        local f1
        while true
            m = build(X, y; M=M, k=k)
            @objective(m, Min, sum(m[:xi]))
            t = @elapsed optimize_checked!(m)
            support = k >= p ? trues(p) : value.(m[:z]) .> 0.5
            f1, absw = lp_on_support(X, y, support)
            gap = objective_value(m) - f1
            saturated = findall(absw .>= M * (1 - 1e-6))
            if isempty(saturated) && gap <= 1e-5 * max(1.0, objective_value(m))
                @printf("k = %2d  f1 = %.6f  (%.1f s)\n", k, f1, t)
                break
            end
            @printf("k = %2d  big-M too small (M = %.4g, saturated %s); M -> %.4g\n", k, M, saturated, 10M)
            M *= 10
        end
        if f1 < prev - 1e-6 * max(1.0, f1)
            push!(front, (k, f1))
            prev = f1
        end
        f1 <= 1e-6 && break
    end
    return front
end

function main()
    dir = joinpath(@__DIR__, "data")
    X, y = load(joinpath(dir, "train_std.csv"))
    t = @elapsed front = exact_front(X, y)
    @printf("%d non-dominated points in %.1f s\n", length(front), t)
    open(joinpath(dir, "front_julia.csv"), "w") do io
        println(io, "k,hinge_loss")
        for (k, f1) in front
            println(io, k, ",", repr(f1))
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
