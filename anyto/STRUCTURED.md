# Native SQP for AnyTO

`NLP.solver(opts)` defaults to the C++ solver in `third-party/MultiShootSqpMpcSolver/offline`. CasADi evaluates the original objective, constraints, sparse Jacobian and exact Lagrangian Hessian. The C++ driver owns the outer iteration, multiplier updates, filter line search, second-order corrections, regularization, restoration and termination. HPIPM solves the structured quadratic subproblems. There is no IPOPT dependency in the shared library and no solver fallback. The original CasADi/IPOPT path remains available via `ANYTO_SOLVER=ipopt` or `backend='ipopt'` for comparison.

## Build

Use the AnyMotion Python environment, CMake 3.18+, a C++17 compiler, Eigen 3.4, LP64 BLAS/LAPACK and OpenMP. Build on the target CPU.

```bash
# From the AnyMotion checkout, initialize only the required submodules.
sqp=third-party/MultiShootSqpMpcSolver
git submodule update --init "$sqp"
git -C "$sqp" submodule update --init ThirdLib/HpipmOcpQp
git -C "$sqp/ThirdLib/HpipmOcpQp" submodule update --init blasfeo hpipm

export PY="$(command -v python)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
scripts/anyto.sh build-ocp
scripts/anyto.sh demo
ANYTO_JIT=0 "$PY" -m unittest -v tests.test_anyto_structured tests.test_unified_to
```

The build copies HPIPM and BLASFEO to the build directory to contain generated headers. Set `ANYTO_OCP_LIB` to load another build. The standalone library exports `solve_sqp_v1` from `offline/sqp.hpp`. Its inputs are bounds, stage labels, sparse indices, primal and dual initial guesses and five numeric callbacks. The Python binding checks the ABI version and passes the structure sizes. Restart long-lived Python processes after rebuilding.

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

## Compare on the same input

```bash
export ANYTO_JIT=0
scripts/anyto.sh compare g1/stand_jump
scripts/anyto.sh compare l2/Q2Q_back360
scripts/anyto.sh compare webster --max-iter 500
```

The two AnyFlip cases use the ordinary multi-stage solve and the 250 Hz audit. The AnyTask commands (`webster`, `thomas`, `tosscatch`) compare a single full compiled NLP with its original initial guess. They bypass task-specific restarts and report setup separately. The MUMPS memory reserve is set to 100 percent for the raw comparison. The tolerances, initialization and compiled model are shared. The script evaluates every original symbolic block and variable bound independently. Webster also runs its existing 250 Hz audit. Continuous-time checks can expose between-knot issues even for two matching, converged discrete solutions.

Results go to `outputs/anyto/comparison/<task>/`. Each backend writes JSON and NPZ files. When both run, `delta.json` contains maximum absolute differences and the ratio of solve times. For Webster, the raw audit is always retained. If an optimizer returns a value outside a box, a second audit also evaluates the bound-projected point. This matters when a phase boundary coincides with a sample.

## Local validation

Local measurements on an Intel i9-14900HX with JIT disabled and single-threaded BLAS. Times exclude setup. The AnyFlip pairs ran sequentially on the same CPU set. Webster reused a stored IPOPT/MUMPS solve with the identical model and initial vector. CPU affinity changed early in the baseline run, and background load varied. These timings are indicative.

| Task | IPOPT/MUMPS | Native SQP | Speedup | Iterations (IPOPT / SQP) | Max absolute Q difference |
|---|---:|---:|---:|---:|---:|
| G1 stand jump | 12.48 s | 8.69 s | 1.44× | 78 / 78 | 1.22e-12 |
| L2 backflip | 3.80 s | 1.75 s | 2.18× | 62 / 46 | 1.74e-9 |
| G1 Webster | 924.03 s | 245.32 s | 3.77× | 212 / 284 | 1.23e-8 |

Webster used 14,796 decision variables and 63,590 constraints. An earlier 250.42 s native run returned the identical decision vector. Of 637 direction attempts in the measured run, two used the explicit multi-iteration IPM path. The remaining attempts used the reduced Riccati path. The absolute objective difference was 1.13e-8. Maximum original constraint violations were 5.67e-9 for IPOPT and 1.67e-8 for SQP. Across the 570 dense samples the maximum absolute configuration difference was below 1e-7. The original IPOPT duration exceeded the 0.88 s upper bound by 5.67 ns, changing the contact mode at one sample. Raw MuJoCo floor penetration peaked at 5.04 mm for IPOPT and 6.72 mm for SQP. After projection both peaked at 6.72 mm. Both trajectories also had a peak dense base wrench residual of about 0.291 body weights. Discrete feasibility does not guarantee continuous feasibility.

The small hopper and coupled toss examples were slower with SQP in local JIT runs. Both solvers reached the configured acceptable tolerances on these cases. The regression tests compare the original variables and the coupled toss poses separately. These samples do not establish convergence or speedup for the full task registry.
