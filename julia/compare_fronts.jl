# Checks that the Julia front coincides with the Python one.
# Usage: julia --project=julia julia/compare_fronts.jl
using DelimitedFiles, Printf

const ATOL, RTOL = 1e-5, 1e-6

read_front(f) = readdlm(joinpath(@__DIR__, "data", f), ',', Float64; header=true)[1]

py, jl = read_front("front_python.csv"), read_front("front_julia.csv")
ok = size(py) == size(jl) && py[:, 1] == jl[:, 1]
println("  k   hinge (Python)      hinge (Julia)       |diff|")
for i in 1:max(size(py, 1), size(jl, 1))
    if i <= size(py, 1) && i <= size(jl, 1)
        d = abs(py[i, 2] - jl[i, 2])
        global ok &= d <= ATOL + RTOL * abs(py[i, 2])
        @printf("%3d   %-18.10g  %-18.10g  %.2e\n", py[i, 1], py[i, 2], jl[i, 2], d)
    end
end
println(ok ? "OK: the two fronts coincide (atol = $ATOL, rtol = $RTOL)" : "MISMATCH")
exit(ok ? 0 : 1)
