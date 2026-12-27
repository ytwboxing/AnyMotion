"""Native adapter regressions. Build with scripts/anyto.sh build-ocp first."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import casadi as ca
import numpy as np

from anyto.collocation import default_ipopt_opts
from anyto.nlp import NLP
from scripts.compare_anyto import evaluate


LIBRARY = Path(os.getenv('ANYTO_OCP_LIB', 'outputs/anyto/exp/build/libstructured_sqp.so'))


@unittest.skipUnless(LIBRARY.exists(), 'Run scripts/anyto.sh build-ocp first')
class StructuredTests(unittest.TestCase):
    def solve(self, nlp, x0, backend):
        opts = default_ipopt_opts(verbose=False)
        solver = nlp.solver(opts, backend=backend)
        result = nlp.solve(solver, x0)
        stats = solver.stats()
        self.assertEqual(stats['return_status'], 'Solve_Succeeded')
        if backend in ('hpipm', 'admm'):
            self.assertGreater(stats['step_calls'], 0)
        x = np.array(result['x']).ravel()
        objective, violation = evaluate(nlp, x)
        self.assertAlmostEqual(objective, float(result['f']), places=8)
        self.assertLess(violation, 1e-7)
        return result

    def test_default_runs_native_qp_without_nlpsol(self):
        nlp = NLP()
        x = nlp.var(1, 3, lb=0., ub=4.)
        nlp.stages = np.arange(3)
        nlp.minimize(lambda a: (a - 3)**2, [x])
        nlp.subject_to(lambda a, b, c: [(a+b+c, -np.inf, 3.), (a-b, 0., 0.)],
                       [x[:, i] for i in range(3)])
        with patch.dict(os.environ, ANYTO_JIT='0'), patch.object(ca, 'nlpsol', side_effect=AssertionError):
            os.environ.pop('ANYTO_SOLVER', None)
            solver = nlp.solver({'sqp.qp_tol': 1e-10, 'sqp.qp_max_iter': 8})
            result = nlp.solve(solver, np.full(3, .15))
            stats = solver.stats()
            self.assertEqual(stats['backend'], 'sqp')
            self.assertEqual(stats['return_status'], 'Solve_Succeeded')
            self.assertGreater(stats['explicit_qps'], 0)
            self.assertLess(max(stats['iterations']['inf_pr'][-1], stats['inf_du'], stats['complementarity']), 1e-6)
            np.testing.assert_allclose(result['x'], np.ones((3, 1)), atol=1e-7, rtol=0.)
            np.testing.assert_allclose(result['lam_g'], [[4.], [0.]], atol=1e-6, rtol=0.)

            limited = nlp.solver({'sqp.max_iter': 0})
            nlp.solve(limited, np.full(3, 2.))
            self.assertEqual(limited.stats()['return_status'], 'Maximum_Iterations_Exceeded')
            self.assertEqual(limited.stats()['step_calls'], 0)

    def test_cold_dual_projection(self):
        # With no primal iterations, the projected multiplier solves min ||g + J' y||.
        nlp = NLP()
        x = nlp.var(2)
        nlp.minimize(lambda a: 2*a[0] + 3*a[1], [x])
        nlp.subject_to(lambda a: [(a[0]+a[1], 0., 0.)], [x])
        for mode in ('sqp', 'admm'):
            for cap, expected in ((1000., -2.5), (2., 0.)):
                solver = nlp.solver({'sqp.constr_mult_init_max': cap, 'sqp.max_iter': 0,
                                     'sqp.reuse_factors': True}, backend=mode)
                result = nlp.solve(solver, np.zeros(2))
                self.assertAlmostEqual(float(result['lam_g']), expected)

    def test_admm_active_sides_and_terminal_controls(self):
        # Lower, upper, two-sided and free variables in a variable-width chain.
        nlp = NLP()
        x = nlp.var(1, 4)
        nlp.stages = np.array([0, 1, 1, 2])
        nlp.minimize(lambda a: (a-3)**2, [x])
        nlp.subject_to(lambda a, b, c, d: [(a+b+c, -np.inf, 3.), (a-b, 0., 0.),
                                          (d, 4., np.inf), (a+c, -.5, 3.5)],
                       [x[:, i] for i in range(4)])
        with patch.dict(os.environ, ANYTO_JIT='0'), patch.object(ca, 'nlpsol', side_effect=AssertionError):
            solver = nlp.solver({'sqp.qp_tol': 1e-10, 'sqp.qp_max_iter': 12}, backend='admm')
            result = nlp.solve(solver, np.array([.1, .2, .3, 4.5]))
        st = solver.stats()
        self.assertEqual(st['backend'], 'admm')
        self.assertEqual(st['return_status'], 'Solve_Succeeded')
        self.assertGreater(st['admm_iters'], st['step_calls'])
        self.assertLess(max(st['inf_du'], st['complementarity']), 1e-6)
        np.testing.assert_allclose(result['x'], [[1], [1], [1], [4]], rtol=0., atol=1e-6)
        np.testing.assert_allclose(result['lam_g'], [[4], [0], [-2], [0]], rtol=0., atol=1e-6)

    def test_fixed_and_shared_variables_with_endpoint_hessian(self):
        nlp = NLP()
        t = nlp.var(1, lb=0.1, ub=2.)
        q = nlp.var(1, 7)
        u = nlp.var(1, 6)
        nlp.bound(q[:, 0], 0., 0.)
        nlp.bound(q[:, -1], 1., 1.)
        nlp.stages = np.r_[0, np.arange(7), np.arange(1, 7)]
        nlp.subject_to(lambda a, b, v, dt: [(b-a-v*dt, 0., 0.), (v*v, 0., 0.48)],
                       [q[:, :-1], q[:, 1:], u, t])
        nlp.minimize(lambda v, dt: v*v + 0.5*dt*dt, [u, t])
        nlp.minimize(lambda a, b: (a + b - 0.9)**2, [q[:, 1], q[:, -2]])
        x0 = np.r_[0.6, np.linspace(0., 1., 7), np.full(6, 0.3)]
        with patch.dict(os.environ, ANYTO_JIT='0'):
            ref = self.solve(nlp, x0, 'ipopt')
            for backend in ('hpipm', 'admm'):
                with self.subTest(backend=backend):
                    native = self.solve(nlp, x0, backend)
                    for key in ('x', 'g', 'f', 'lam_x', 'lam_g'):
                        np.testing.assert_allclose(native[key], ref[key], atol=1e-7, rtol=1e-7)

    def test_objective_scaling_preserves_multipliers(self):
        nlp = NLP()
        x = nlp.var(1, 2)
        nlp.stages = np.arange(2)
        nlp.minimize(lambda a, b: 1000 * ((a-2)**2 + (b-1)**2), [x[:, 0], x[:, 1]])
        nlp.subject_to(lambda a, b: [(a+b, 1., 1.)], [x[:, 0], x[:, 1]])
        with patch.dict(os.environ, ANYTO_JIT='0'):
            for backend in ('hpipm', 'admm'):
                with self.subTest(backend=backend):
                    result = self.solve(nlp, np.zeros(2), backend)
                    np.testing.assert_allclose(result['x'], [[1.], [0.]], atol=1e-7)
                    np.testing.assert_allclose(result['lam_g'], [[2000.]], atol=1e-6, rtol=0.)
                    self.assertAlmostEqual(float(result['f']), 2000., places=6)

    def test_no_general_constraints(self):
        nlp = NLP()
        q = nlp.var(3, lb=-2., ub=2.)
        nlp.minimize(lambda x: ca.sumsqr(x - 1.), [q])
        result = self.solve(nlp, np.zeros(3), 'hpipm')
        np.testing.assert_allclose(result['x'], np.ones((3, 1)), atol=1e-6)

    def test_short_examples(self):
        from anyto.examples.minimal_coupled_toss import solve_coupled_toss
        from anyto.examples.minimal_hopper import solve_hopper_jump
        from anyto.examples.minimal_pendulum import solve_pendulum_swingup

        for example in (solve_pendulum_swingup, solve_hopper_jump, solve_coupled_toss):
            with self.subTest(example=example.__name__), patch.dict(os.environ, ANYTO_JIT='0'):
                os.environ['ANYTO_SOLVER'] = 'ipopt'
                x, ref = example(verbose=False)[:2]
                os.environ['ANYTO_SOLVER'] = 'hpipm'
                result = example(verbose=False)
                y, actual = result[:2]
                self.assertTrue(ref['ok'] and actual['ok'])
                self.assertGreater(actual['ocp_stages'], 1)
                self.assertGreater(actual['step_calls'], 0)
                if example is solve_coupled_toss:
                    # Check pose separately from the less tightly determined accelerations.
                    for phase in result[2]:
                        for key in ('Qa', 'Qam', 'Qb', 'Qbm'):
                            idx = phase[key]
                            np.testing.assert_allclose(x[idx], y[idx], rtol=0., atol=1e-5)
                    np.testing.assert_allclose(x, y, rtol=0., atol=2e-4)
                else:
                    np.testing.assert_allclose(x, y, rtol=0., atol=1e-6)
                self.assertLess(actual['inf_pr_last'], 1e-6)
                self.assertAlmostEqual(ref['objective'], actual['objective'], delta=1e-5)
