# Native SQP for AnyTO

`NLP.solver(opts)` defaults to the C++ solver in `third-party/MultiShootSqpMpcSolver/offline`. CasADi evaluates the original objective, constraints, sparse Jacobian and exact Lagrangian Hessian. The C++ driver owns the outer iteration, multiplier updates, filter line search, second-order corrections, regularization, restoration and termination. HPIPM solves the structured quadratic subproblems by default. The ADMM backend has its own affine LQR recursion. There is no IPOPT dependency in the shared library and no solver fallback. The original CasADi/IPOPT path remains available via `ANYTO_SOLVER=ipopt` or `backend='ipopt'` for comparison.

## Build

Use the AnyMotion Python environment, CMake 3.18+, a C++17 compiler, Eigen 3.4, LP64 BLAS/LAPACK and OpenMP. Build on the target CPU.

```bash
# From the AnyMotion checkout, initialize only the required submodules.
sqp=third-party/MultiShootSqpMpcSolver
git submodule update --init "$sqp"
git -C "$sqp" submodule update --init ThirdLib/HpipmOcpQp ThirdLib/AdmmPlusLqrMpcSolver
git -C "$sqp/ThirdLib/HpipmOcpQp" submodule update --init blasfeo hpipm

export PY="$(command -v python)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
scripts/anyto.sh build-ocp
scripts/anyto.sh demo
ANYTO_JIT=0 "$PY" -m unittest -v tests.test_anyto_structured tests.test_unified_to
```

The build copies HPIPM and BLASFEO to the build directory to contain generated headers. Set `ANYTO_OCP_LIB` to load another build. The standalone library exports `solve_sqp_v1` and `solve_admm_v1` from `offline/sqp.hpp`. Its inputs are bounds, stage labels, sparse indices, primal and dual initial guesses and five numeric callbacks. The Python binding checks the ABI version and passes the structure sizes. Restart long-lived Python processes after rebuilding.

## Solver interface

```python
solver = nlp.solver({"sqp.max_iter": 500, "sqp.tol": 1e-6}, backend="sqp")
result = nlp.solve(solver, x0)
print(solver.stats())
```

The unified compiler and examples set stage labels. For a custom NLP, assign a one-dimensional integer array to `nlp.stages` in original flat order. Without labels the variables occupy one stage, which can be expensive. Register new compiler variable types in `phase_order`. Use `sqp.warm_start_init_point="yes"` with `lam_x0` and `lam_g0` for dual initialization. Legacy `hpipm` selects the same native solver. The existing `default_ipopt_opts` and `run_ipopt_nlp` names are retained for callers. SQP reads common stopping, barrier, verbosity and warm-start options from that dictionary. Explicit `sqp.*` options take precedence. IPOPT linear solver settings have no effect on native SQP.

## Quadratic subproblem

For an iterate $x$, let $H$ be the Lagrangian Hessian, $c$ the equality residual, and $g$ the two-sided constraints including identity rows for boxes. The SQP model with primal shift $\delta$ is

$$
\begin{aligned}
\min_p \quad & \nabla f(x)^T p + \tfrac12 p^T(H+\delta I)p \\
\text{subject to}\quad & E p=-c(x), \qquad l-g(x) \le Jp \le u-g(x).
\end{aligned}
$$

The solver uses inexact primal-dual SQP. On early iterations it eliminates the bound multiplier directions of one interior-point step algebraically. HPIPM applies the Riccati recursion to this reduced problem. Both sides of every finite bound contribute to the step. Near convergence, unregularized subproblems can pass all sides explicitly to HPIPM and take up to `sqp.qp_max_iter` IPM iterations (default 4). A positive `sqp.qp_tol` enables this earlier and sets the target for the complementarity remainder. The outer filter tests the resulting direction against the nonlinear functions. A singular equality system or negative curvature triggers regularization. Restoration requires a decrease in the nonlinear feasibility residual.

The solver uses a small numerical interior for finite bounds and eliminates fixed variables when the equality count permits. It projects the returned point onto the original variable bounds, then recomputes the objective, constraint violation, stationarity and complementarity in the original coordinates. `Solved_To_Acceptable_Level` uses separate tolerances. Set `sqp.acceptable_iter=0` to require strict convergence. Inspect the status before using a result.

`step_calls` counts attempted directions including retries and corrections. `explicit_qps` counts the subset with explicit inequalities. These are different from outer iterations and from inner IPM iterations. `step_s` measures time in the QP layer.

## ADMM for the OCP subproblem

Set `ANYTO_SOLVER=admm` or pass `backend="admm"`. The interface, stage labels, derivative functions, nonlinear filter and final KKT checks are shared. The offline implementation in `ThirdLib/AdmmPlusLqrMpcSolver/offline` supports changing dimensions, lifted state coordinates, affine offsets and terminal controls.

Write $p$ for the full direction and $z$ for a separate copy of $Jp$. For the unregularized split, $L=l-g(x)$ and $U=u-g(x)$. With a diagonal metric $R$, signed multiplier $y$, and current barrier parameter $\mu$, the updates are

$$
\begin{aligned}
p^{j+1} &= \arg\min_{Ep=-c} \tfrac12 p^T H p + \nabla f^T p
 + (y^j)^T Jp + \tfrac12 \lVert Jp-z^j\rVert_R^2, \\
z^{j+1} &= \arg\min_z \tfrac12 \lVert z-Jp^{j+1}-R^{-1}y^j\rVert_R^2
 - \mu \sum_i \bigl(\log(z_i-L_i)+\log(U_i-z_i)\bigr), \\
y^{j+1} &= y^j+R(Jp^{j+1}-z^{j+1}).
\end{aligned}
$$

Only finite sides contribute to the logarithms. At zero barrier the second update is interval projection. The initial split comes from the current slacks. The diagonal metric comes from the same bound curvature used in the interior step, including any diagonal shifts. The first primal update therefore agrees with the condensed interior predictor up to roundoff. Later projections change the linear term. All inner updates reuse the same stage QR factorizations and LQR factors. The classical LQR pass uses BLAS and LAPACK directly and never invokes HPIPM.

The default is an inexact solve. Far from feasibility the outer filter often receives only the first predictor. A one-sweep direction has no feedback from its final projection. Near feasibility the budget increases, up to `sqp.qp_max_iter` (4 by default). A positive `sqp.qp_tol` requests the full budget earlier. The inner stopping test uses the infinity norms of the splitting residual and the metric-weighted change in the projected vector. The outer solver reconstructs the stationary multiplier of the last primal update and globalizes the direction. `admm_iters` counts executed sweeps, including sweeps in rejected attempts. It excludes directions that failed the factorization.
## Scaling, initialization and recovery

The gradient at the input sets a positive scalar objective weight so its free-coordinate infinity norm is at most 100, subject to a floor of `1e-8` on the weight. Large Jacobian rows are scaled independently. Multipliers are transformed back for the original stationarity check. A cold start normally initializes constraint multipliers to zero. With `sqp.constr_mult_init_max=1000` the solver instead projects the initial stationarity residual onto the range of the transposed constraint Jacobian. It uses the same OCP system with identity curvature in the free coordinates and inequality slacks. The initial bound multipliers are held fixed. The estimate is discarded on a singular solve or if its infinity norm exceeds the requested limit. This option leaves user-supplied warm starts intact.

For stalled infeasible iterates with very large multipliers the driver can temporarily represent each residual as the difference of two nonnegative elastic variables. Inner restoration steps count against the iteration budget. The solver must improve feasibility on the original residuals before resuming the original objective. The line-search failure path also has a proximal least-squares repair. `sqp.proactive_repair` lowers the trigger for elastic restoration. This can change the local solution.


## Exact OCP transformation

Let $p$ be the primal direction, $s$ the slack direction and $y,z$ the multiplier directions. With equality and inequality Jacobians $E,J$ and diagonal barrier or regularization terms $D$, the step solves

$$
\begin{bmatrix}
H+D_x & 0 & E^T & J^T \\
0 & D_s & 0 & -I \\
E & 0 & -D_c & 0 \\
J & -I & 0 & -D_d
\end{bmatrix}
\begin{bmatrix}p\\s\\y\\z\end{bmatrix}
=
\begin{bmatrix}r_x\\r_s\\r_c\\r_d\end{bmatrix}.
$$

Define $W=(I+D_sD_d)^{-1}D_s$ and $b=-(I+D_sD_d)^{-1}(D_s r_d+r_s)$. Then $z=WJp+b$ and $s=Jp-D_dz-r_d$. Substitution adds $J^TWJ$ to the Hessian and $J^Tb$ to the linear cost. For positive diagonal $D_c$, substitute $y=D_c^{-1}(Ep-r_c)$. With $D_c=0$, retain every equality and eliminate by pivoted QR. The standalone implementation supports these two regularization modes.

Each row is evaluated at the last stage of its structurally nonzero columns. Each Hessian entry belongs to the later of its two stages. Carry an earlier variable through identity transitions until its last use. This accounts for phase durations, impact variables, multiple bodies, contact forces, periodic endpoints, off-grid variables and nonlocal costs. An end pose shared by rolling bounds can be introduced at the beginning of its phase. Its original index and all original dependencies remain intact.

At stage $k$, write the local and deferred equations as $E_u u_k+E_x x_k=r_k$ with incoming copies $x_k$ and newly introduced variables $u_k$. The factorization $E_u^T P=QR$ gives an affine substitution

$$
u_k=a_k+A_k x_k+N_k v_k,\qquad
x_{k+1}=S_k\begin{bmatrix}u_k\\x_k\end{bmatrix}.
$$

Here $N_k$ spans the free directions, $v_k$ is the reduced control and $S_k$ selects the variables needed later. Rows left after eliminating $u_k$ become equations on the preceding stage. For weak pivots, lift the corresponding QR coordinates into the incoming state and propagate their coefficients with the equations. A singular system requests regularization from the outer driver. QR rank decisions are subject to floating-point precision.

Apply the same affine substitution to the entire local quadratic, solve the resulting chain in HPIPM, then reconstruct the original primal, slack and dual directions. The native test evaluates all four **original** KKT block residuals, including a weak pivot, changes of diagonal shift, repeated right-hand sides and a distant Hessian coupling.

The default weak-pivot threshold is `1e-3` for problems with more than 2,500 variables. `sqp.compact=True` uses `1e-5`, limits iterative refinement to regularized solves and changes the restoration cooldown. Small problems use this setting by default. Neither setting drops a constraint. `sqp.reuse_factors=True` reuses HPIPM factors for new right-hand sides when the reduced matrix is unchanged and the previous factorization succeeded. With `sqp.polish=True`, strict convergence can trigger a final centered correction using the same barrier, provided an iteration remains. The solver retains that correction only if it passes the line search, improves the centered residual and satisfies the stopping tolerances. All these switches are optional.

## CppAD derivative kernels

The optional generator in `third-party/CppAD_Interface/offline` uses the existing CppAD_Interface, CppADCodeGen, Boost.Filesystem, Eigen, a C++17 compiler and a C compiler. The generated libraries use the local CPU architecture. Run from the repository root in the same environment as the SQP build.

```bash
git submodule update --init third-party/CppAD_Interface
CXX=clang++ scripts/anyto.sh build-cppad
export ANYTO_JIT=1 ANYTO_THREADS=2 OMP_NUM_THREADS=2 ANYTO_JIT_MAX_OPS=480000
scripts/anyto.sh bench-derivatives g1/all4_back360_twist180 --blocks 50 55 43 58 25 46
ANYTO_CPPAD=fast scripts/anyto.sh bench-derivatives --profile --repeat 13
ANYTO_CPPAD=fast scripts/anyto.sh bench-large g1/all4_back360_twist180 sqp --reuse-factors --out outputs/anyto/fast
"$PY" -m unittest -v tests.test_anyto_cppad
```

The block numbers select expressions from a full transcription of this task and may change when the compiler changes. The serializer exports only scalar primal operations. CppAD records them, generates the sparse Jacobian and the weighted Hessian with respect to decision variables, and compiles a shared library per graph. The adapter requires identical sparsity and reorders nonzeros before assembly. Unsupported instructions stop generation. The benchmark compares values and both derivatives at the original point and two perturbed batches, including random Lagrange multipliers. Validation requires absolute and relative tolerances of `1e-8`. Generation of a large Hessian may take many minutes. Keep `outputs/anyto/cppad` between runs.

`ANYTO_CPPAD=1` replaces validated derivatives for matching graphs only. `ANYTO_CPPAD=fast` independently selects a Jacobian or Hessian when its measured median time is below 90% of the original time. Objective and constraint values, unmatched derivatives and all IPOPT evaluations remain on the original path. Check `solver.stats()['cppad_blocks']` per stage. Profiling also compares the fully assembled functions at the same primal and dual inputs. The JIT cache state affects the baseline. On a cold cache the block benchmark uses the CasADi interpreter if the corresponding compiled function is unavailable.

## Compare on the same input

```bash
export ANYTO_JIT=0
scripts/anyto.sh compare g1/stand_jump
scripts/anyto.sh compare l2/Q2Q_back360
scripts/anyto.sh compare webster --max-iter 500
```

AnyFlip cases use the ordinary multi-stage solve and the 250 Hz audit. The AnyTask commands (`webster`, `thomas`, `tosscatch`) compare a single full compiled NLP with its original initial guess. They bypass task-specific restarts and report setup separately. The MUMPS memory reserve is set to 100 percent for the raw comparison. The tolerances, initialization and compiled model are shared. The script evaluates every original symbolic block and variable bound independently. Webster also runs its existing 250 Hz audit. Continuous-time checks can expose between-knot issues even for two matching, converged discrete solutions.

Results go to `outputs/anyto/comparison/<task>/`. Each backend writes JSON and NPZ files. When both run, `delta.json` contains maximum absolute differences and the ratio of solve times. For Webster, the raw audit is always retained. If an optimizer returns a value outside a box, a second audit also evaluates the bound-projected point. This matters when a phase boundary coincides with a sample.

## Multi-stage benchmark

The [v0.1.0 AnyFlip timings](https://github.com/fan-ziqi/anymotion/releases/download/v0.1.0/anyflip_to_tasks.csv) select the suite. Historical seconds are used only for selection. By default this selects 49 cases reported at 120 seconds or longer. The suite executes all three solvers locally with a fresh process per backend, a shared JIT cache, the original adaptive compilation policy and up to 5000 iterations. For a controlled run, pin the batch to one CPU set and warm the cache first.

```bash
mkdir -p outputs/anyto/large
curl -fL https://github.com/fan-ziqi/anymotion/releases/download/v0.1.0/anyflip_to_tasks.csv -o outputs/anyto/large/anyflip_to_tasks.csv
scripts/anyto.sh bench-large g1/stand_back360_twist180
scripts/anyto.sh bench-large suite --min-seconds 120
scripts/anyto.sh audit-large suite
scripts/anyto.sh replay-large suite sqp
scripts/anyto.sh replay-large suite admm
scripts/anyto.sh report-large
```

An explicit mode after the task runs just one solver. Batch mode resumes completed results. Use a fresh `--out` directory including the CSV when changing options or binaries. The suite finishes all selected runs and exits with a nonzero status if any failed. Continue with the audit and report commands to include those failures in the summary. Each task directory contains per-stage vectors, phase arrays and JSON. Batch jobs also save the solver log. Repeating an explicit single-backend job overwrites its stage vectors, so use a new output directory when comparing options. `solve_s` sums every solver call, including unsuccessful attempts. `end_to_end_s` includes compilation and retries and excludes independent checks. The summary compares the same cold start, constraint violation, objective and all returned trajectory blocks. It reports the ratio of local IPOPT to native solver time even when the solutions differ. A ratio alone is insufficient to claim equal accuracy.

The conservative match criterion requires the same starting vector, equal final NLP dimensions, original violation at most `1e-6`, objective and configuration differences at most `1e-5` and maximum absolute difference across exported phase arrays at most `2e-4`. These are reporting thresholds only. Adaptive grid selection depends on prior solutions. Equal dimensions alone cannot establish that two adaptive grids selected the same rows. Use a fixed transcription such as `scripts/anyto.sh compare webster` to compare one identical NLP.

The benchmark accepts `--compact`, `--dual-init`, `--polish` and `--reuse-factors` for separate experiments. Use a separate output tree per experiment. The independent audit rebuilds the selected IPOPT mesh from the saved sequence of decisions. It verifies the original dimensions, objective, violations and exported trajectory, transfers all physical variables including impulses and recomputes the grid-dependent residuals and minimum clearance slacks. This is an evaluation only. A match also requires a reconstructed cost difference at most `1e-5`, a maximum difference from the saved IPOPT vector at most `2e-4` and both reconstructed violations at most `1e-6`. The 250 Hz diagnostics are additional physical checks. Between-knot force or clearance excursions can occur with a feasible discretized NLP.

`replay-large` selects only the retained IPOPT stage. It re-solves that NLP with the archived input vector and any archived initial duals. Missing warm-start duals are reported explicitly. To repeat a missing warm start, run `bench-large TASK ipopt --out outputs/anyto/large/recovery`, then run `replay-large` for both native solvers with that output directory. The report accepts the repeated experiment only if the IPOPT selected stage index, input vector and returned vector match exactly. Such rows carry `recovered=True` and both baseline timings. `report-large` writes both `summary.csv` for the full workflow and `replay.csv` for this separate experiment. See [large case results](LARGE_RESULTS.md) for coverage and limitations.

## Earlier two-backend validation

Local measurements on an Intel i9-14900HX with JIT disabled and single-threaded BLAS. Times exclude setup. The AnyFlip pairs ran sequentially on the same CPU set. Webster reused a stored IPOPT/MUMPS solve with the identical model and initial vector. CPU affinity changed early in the baseline run, and background load varied. These timings are indicative.

| Task | IPOPT/MUMPS | Native SQP | Speedup | Iterations (IPOPT / SQP) | Max absolute Q difference |
|---|---:|---:|---:|---:|---:|
| G1 stand jump | 12.48 s | 8.69 s | 1.44× | 78 / 78 | 1.22e-12 |
| L2 backflip | 3.80 s | 1.75 s | 2.18× | 62 / 46 | 1.74e-9 |
| G1 Webster | 924.03 s | 245.32 s | 3.77× | 212 / 284 | 1.23e-8 |

Webster used 14,796 decision variables and 63,590 constraints. An earlier 250.42 s native run returned the identical decision vector. Of 637 direction attempts in the measured run, two used the explicit multi-iteration IPM path. The remaining attempts used the reduced Riccati path. The absolute objective difference was 1.13e-8. Maximum original constraint violations were 5.67e-9 for IPOPT and 1.67e-8 for SQP. Across the 570 dense samples the maximum absolute configuration difference was below 1e-7. The original IPOPT duration exceeded the 0.88 s upper bound by 5.67 ns, changing the contact mode at one sample. Raw MuJoCo floor penetration peaked at 5.04 mm for IPOPT and 6.72 mm for SQP. After projection both peaked at 6.72 mm. Both trajectories also had a peak dense base wrench residual of about 0.291 body weights. Discrete feasibility does not guarantee continuous feasibility.

The small hopper and coupled toss examples were slower with SQP in local JIT runs. Both solvers reached the configured acceptable tolerances on these cases. The regression tests compare the original variables and the coupled toss poses separately. These samples do not establish convergence or speedup for the full task registry.
