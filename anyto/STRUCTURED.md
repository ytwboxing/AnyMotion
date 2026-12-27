# Structured HPIPM backend for AnyTO

The default remains CasADi/IPOPT. Set `ANYTO_SOLVER=hpipm` to use the new trajectory backend anywhere that calls `NLP.solver`, including the unified compiler, warm starts and adaptive solves. Individual calls can use `nlp.solver(opts, backend='hpipm')`.

## Build

Use a Python environment with the AnyMotion dependencies, CasADi, and a compatible double-precision IPOPT installation with 32-bit indices and C++ development headers. The adapter uses the IPOPT C++ algorithm API. The tested environment has Python 3.10, CasADi 3.7.0, IPOPT 3.14.17, MuJoCo 3.3.4, Eigen 3.4, OpenBLAS/LAPACK, OpenMP, CMake and a C++17 compiler. Use LP64 LAPACK. When Python and IPOPT are in separate prefixes, set `IPOPT_PREFIX` to the latter. Keep both backends on the same IPOPT build.

```bash
# From the AnyMotion checkout, initialize only the required submodules.
sqp=third-party/MultiShootSqpMpcSolver
git submodule update --init "$sqp"
git -C "$sqp" submodule update --init ThirdLib/HpipmOcpQp
git -C "$sqp/ThirdLib/HpipmOcpQp" submodule update --init blasfeo hpipm

export PY="$(command -v python)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
scripts/anyto.sh build-ocp
ANYTO_SOLVER=hpipm scripts/anyto.sh demo
ANYTO_SOLVER=hpipm ANYTO_JIT=0 "$PY" -m unittest -v tests.test_anyto_structured tests.test_unified_to
```

The build copies upstream HPIPM and BLASFEO into the build directory to contain generated headers. The ADMM submodule is unnecessary. Set `ANYTO_OCP_LIB` to load an alternative build of `libstructured_sqp.so`. The standalone `ocp_step` library and KKT test can be built from `$sqp/offline` with `-DBUILD_IPOPT_ADAPTER=OFF`. The adapter is required for the AnyTO Python interface.

## Solver boundary

AnyTO constructs the same objective, variable bounds, constraints, exact Jacobian and Lagrangian Hessian for both paths. The structured path retains IPOPT's nonlinear interior-point iteration, scaling, filter, restoration, regularization and convergence checks. A custom augmented-system solver sends the reduced quadratic problem to HPIPM's classical Riccati routine. This is a primal-dual Newton step at the current barrier parameter. It does not run a second interior-point loop inside each iteration. Neither MUMPS nor ADMM supplies an alternative step on failure.

The independent C++ entry point is `structured::Step` in `offline/step.hpp`. Supply one stage label per free variable and sparse triplets with a fixed pattern for each instance. For a manual AnyTO NLP, use a one-dimensional integer array `nlp.stages` in original flat order. Without labels, all variables start at the same stage and the speed advantage can disappear. A new compiler variable needs a label in `phase_order`. The labels affect cost of elimination, never the value of a variable.

## Exact transcription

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

Results go to `outputs/anyto/comparison/<task>/` as JSON and NPZ files. The speed ratio is baseline solve time divided by structured solve time. Use `--backend ipopt` or `--backend hpipm` for one run. Use the same CPU affinity, JIT settings and thread count for comparisons. Small dense problems and strongly coupled distant constraints may see little benefit. Nonconvex problems can follow different iterations or converge to different solutions. Check both residuals and trajectory differences.

## Local validation

Single-run observations on an Intel i9-14900HX with JIT disabled and single-threaded BLAS. Times exclude solver construction. The two AnyFlip runs used the same CPU set in sequence. The full Webster runs had different background loads and the baseline's CPU affinity changed early in the run. Its ratio is indicative. These are local checks, not a general performance guarantee.

| Task | IPOPT/MUMPS | Structured HPIPM | Ratio | Iterations, baseline / structured | Max absolute Q difference |
|---|---:|---:|---:|---:|---:|
| G1 stand jump | 13.73 s | 9.21 s | 1.49× | 78 / 78 | 4.67e-15 |
| L2 backflip | 4.00 s | 2.65 s | 1.51× | 62 / 62 | 2.85e-13 |
| G1 Webster | 924.03 s | 297.73 s | 3.10× | 212 / 325 | 1.46e-10 |

Webster had 14,796 original decision variables. The initial vectors matched exactly. The final objective difference was 1.50e-12 or less, the largest absolute difference across the flat decisions was 2.23e-9 or less, and the independently recomputed maximum violation was 5.67e-9 on both paths. Both 570-sample audits measured about 5.04 mm of MuJoCo environment penetration and a peak base wrench residual of 0.291 body weights. Those discrepancies remain in the original discretization. Neither backend guarantees continuous-time feasibility.

The small coupled toss example was slower on the structured path. Both solvers stopped at the original acceptable tolerance after 84 iterations. The largest pose difference was below 7e-6 and the largest acceleration difference was about 1.4e-4. The original overconstrained-NLP warning from CasADi remains visible.
