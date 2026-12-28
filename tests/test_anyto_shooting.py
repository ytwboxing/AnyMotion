"""Check causal stepping, physical rows, and the native shooting path."""
from pathlib import Path
import unittest
from unittest.mock import patch

import casadi as ca
import numpy as np

from anyflip.to.solve import initial_guess
from anyflip.to.unified import convert_initial_guess, problem_to_motion_spec
from anyto.collocation import default_ipopt_opts
from anyto.unified import compiler
from anyto_shooting import compile_motion, flow
from anyto_shooting.run import problem
from scripts.compare_anyto import evaluate


class ShootingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pb = problem('g1/stand2handstand')
        cls.spec = problem_to_motion_spec(cls.pb, task_id='stand2handstand')
        cls.model = compile_motion(cls.spec)
        cls.guess = convert_initial_guess(cls.pb, initial_guess(cls.pb))

    def test_final_spin_restores_motor_constraints(self):
        from anyto_shooting import continuation as cont

        result = dict(ok=False)
        with patch.object(cont, 'path_model', return_value=self.model) as build, \
                patch.object(compiler, 'pack_initial_guess', return_value=np.zeros(1)), \
                patch.object(compiler, 'unpack_motion', return_value=[]), \
                patch.object(cont, 'run_nlp', side_effect=[(1, {'ok': True})] * 2 + [(2, result)]):
            _, final, _ = cont.spin_motion(self.spec, self.guess, record=None, options={},
                                           max_iter=10, verbose=False)
        self.assertIs(final, result)
        for field in ('tau_margin', 'vel_margin', 'env_margin'):
            margins = [getattr(call.args[0].cost, field) for call in build.call_args_list]
            np.testing.assert_allclose(margins, getattr(self.spec.cost, field) * np.array([1.45, 1.12, 1.]))

    def test_causal_step(self):
        q, v, a, u = (ca.DM([x]) for x in (2., -1., 4., 7.))
        out = flow.step(q, v, a, u, .1, lambda q, dq: q + dq, floating_base=False)
        np.testing.assert_allclose([float(x) for x in out], [1.925, -.45, 7.])
        # A later command cannot affect the first step.
        for later in (-30., 23.):
            for f in (.25, .5):
                values = flow.sample(q, v, a, u, later, .2, f, lambda q, dq: q + dq,
                                     floating_base=False)
                ref = flow.step(q, v, a, a + (u - a) * (2*f), .2*f,
                                lambda q, dq: q + dq, floating_base=False)
                np.testing.assert_allclose(np.array(values), np.array(ref))
        np.testing.assert_allclose(flow.force(1., 2., -1., np.array([0., .5, .75, 1.])),
                                   [1., 2., .5, -1.])

    def test_numeric_export_matches_symbolic_flow(self):
        rng = np.random.default_rng(5)
        r = self.pb.robot
        n = 19
        q = rng.normal(size=(n, r.nq))
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        vs = [rng.normal(size=(n, r.nv)) for _ in range(4)]
        h, f = rng.uniform(.01, .1, n), np.linspace(0., 1., n)
        z = [ca.SX.sym('v', size) for size in (r.nq, *([r.nv] * 4), 1, 1)]
        integ = self.model.body_syms['robot']['integ']
        fn = ca.Function('sample', z, flow.sample(*z, integ, floating_base=True))
        inputs = [q, *vs, h, f]
        expected = fn.map(n)(*(a.T for a in inputs))
        for value, ref in zip(flow.batch(*inputs), expected):
            np.testing.assert_allclose(value, np.asarray(ref).T, atol=2e-13)

    def test_physics_and_order(self):
        ref = compiler.compile_motion(self.spec)
        shot = self.model.nlp
        def bounds(nlp):
            return [np.concatenate([b[i].reshape(-1) for b in nlp.blocks if not b[4]])
                    for i in (2, 3)]
        for a, b in zip(bounds(ref.nlp), bounds(shot)):
            np.testing.assert_array_equal(np.sort(a), np.sort(b))
        for key in ('lbx', 'ubx'):
            np.testing.assert_array_equal(np.concatenate(getattr(shot, key)),
                                          np.concatenate(getattr(ref.nlp, key)))
        for phase in self.model.phases:
            fields = phase['bodies']['robot']
            np.testing.assert_array_equal(shot.stages[fields['Qm']], shot.stages[fields['Q'][:, :-1]] + 1)
            np.testing.assert_array_equal(shot.stages[fields['Qm']], shot.stages[fields['Q'][:, 1:]] - 1)
        self.assertEqual(sum(b[4] for b in ref.nlp.blocks), sum(b[4] for b in shot.blocks))

    def test_no_collocation_in_shooting(self):
        with patch.object(compiler, 'poly', side_effect=AssertionError), \
                patch.object(compiler, 'eval_hermite_batch', side_effect=AssertionError), \
                patch.object(compiler, 'jerk_sq', side_effect=AssertionError):
            model = compile_motion(self.spec)
            x = compiler.pack_initial_guess(model, self.guess)
            compiler._audit_intervals_fast(model, compiler.unpack_motion(model, x))

    @unittest.skipUnless(Path('outputs/anyto/exp/build/libstructured_sqp.so').exists(), 'build-ocp first')
    def test_native_sqp(self):
        nlp = self.model.nlp
        x0 = compiler.pack_initial_guess(self.model, self.guess)
        solver = nlp.solver(default_ipopt_opts(max_iter=1, verbose=False))
        self.assertFalse(solver.admm)
        result = nlp.solve(solver, x0)
        x = np.asarray(result['x']).ravel()
        self.assertAlmostEqual(float(result['f']), evaluate(nlp, x)[0], places=7)
        self.assertEqual(solver.stats()['iter_count'], 1)

    @unittest.skipUnless(Path('outputs/anyto/exp/build/libstructured_sqp.so').exists(), 'build-ocp first')
    def test_predict_shift_avoids_repeated_rejections(self):
        nlp = self.model.nlp
        x0 = compiler.pack_initial_guess(self.model, self.guess)
        rejected = []
        for flag in ('no', 'yes'):
            opts = default_ipopt_opts(max_iter=12, verbose=False, extra={'sqp.predict_shift': flag})
            solver = nlp.solver(opts)
            sol = nlp.solve(solver, x0.copy())
            self.assertTrue(np.all(np.isfinite(sol['x'])))
            rejected.append(solver.stats()['rejected'])
        self.assertLess(rejected[1], rejected[0])

    @unittest.skipUnless(Path('outputs/anyto/exp/build/libstructured_sqp.so').exists(), 'build-ocp first')
    def test_condensed_derivatives_and_multipliers(self):
        model = compile_motion(self.spec, condense=True)
        nlp = model.nlp
        x0 = compiler.pack_initial_guess(model, self.guess)
        solver = nlp.solver(default_ipopt_opts(max_iter=1, verbose=False))
        reduced = nlp.condensed
        rng = np.random.default_rng(8)
        y = x0[reduced.keep]
        direction = rng.standard_normal(len(y)) * .03
        lam = rng.standard_normal(len(reduced.nlp.lbg))
        value, path, grad, jac, hess = solver.fn
        x, g, dual = reduced.recover(y, lam)
        x = np.asarray(x).ravel()
        dropped = np.setdiff1d(np.arange(len(nlp.lbg)), reduced.rows)
        np.testing.assert_allclose(np.asarray(g).ravel()[dropped], 0., atol=1e-12)
        self.assertAlmostEqual(float(value(y)), evaluate(nlp, x)[0], places=8)
        # Adaptive continuation can rebuild the solver on the very same grid.
        again = nlp.solver(default_ipopt_opts(max_iter=1, verbose=False))
        self.assertEqual(len(again.stages), len(y))
        gf = nlp.callbacks['grad_f'](x, [])[1]
        J = nlp.callbacks['jac_g'](x, [])[1]
        stationary = np.asarray(gf + J.T @ dual).ravel()
        stationary[reduced.boxes] += lam[len(reduced.rows):]
        np.testing.assert_allclose(stationary[reduced.keep], np.asarray(grad(y) + jac(y).T @ lam).ravel(),
                                   rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(np.delete(stationary, reduced.keep), 0., atol=1e-9)
        eps = 1e-6
        l, r = y - eps * direction, y + eps * direction
        np.testing.assert_allclose(jac(y) @ direction, (path(r) - path(l)) / (2 * eps),
                                   rtol=2e-5, atol=2e-6)
        for sigma, multipliers in [(1., lam), (.2, -lam)]:
            def gradient(point):
                return sigma * grad(point) + jac(point).T @ multipliers

            H = hess(y, [], sigma, multipliers)
            cache = np.empty(H.nnz())
            solver.derivatives(4, y, sigma, multipliers, cache)
            np.testing.assert_allclose(cache, H.nonzeros(), atol=1e-11)
            np.testing.assert_allclose(ca.triu2symm(H) @ direction, (gradient(r) - gradient(l)) / (2 * eps),
                                       rtol=2e-4, atol=2e-5)

    def test_coarse_mesh_preserves_phases(self):
        from anyto_shooting.mesh import align, resize
        from anyflip.to.unified import unpack_to_anyflip

        pb = resize(self.pb, .6)
        self.assertLess(sum(p.n for p in pb.phases), sum(p.n for p in self.pb.phases))
        for original, smaller in zip(self.pb.phases, pb.phases):
            self.assertEqual((original.T, original.contact, original.pt_only),
                             (smaller.T, smaller.contact, smaller.pt_only))
        model = compile_motion(problem_to_motion_spec(pb))
        x = compiler.pack_initial_guess(model, convert_initial_guess(pb, initial_guess(pb)))
        phases = unpack_to_anyflip(pb, compiler.unpack_motion(model, x))
        for aligned, phase in zip(align(phases, pb, self.pb), self.pb.phases):
            self.assertEqual(aligned['Q'].shape[1], phase.n + 1)
            self.assertEqual(aligned['Lm'].shape[1], phase.n)
        with self.assertRaises(ValueError):
            resize(pb, 0.)


class PipelineTests(unittest.TestCase):
    def test_restart_and_repair(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from anyto_shooting import pipeline

        seed = [{'T': .5}]

        def fake_run(task, directory, **opts):
            opts['capture'].append({'T': .5})
            return dict(status='Solve_Succeeded', solve_s=2., ok=True, audit={},
                        intervals=[4], objective=1.)

        for reason, path in [('base residual', 'repair'), ('nonfinite', 'restart')]:
            with self.subTest(reason=reason), TemporaryDirectory() as out, \
                    patch.object(pipeline, 'problem', return_value=SimpleNamespace(theta=1., robot=None, mirror=None)), \
                    patch.object(pipeline, 'run', side_effect=fake_run) as solve, \
                    patch.object(pipeline, 'resize'), patch.object(pipeline, 'refine_guess', return_value=seed), \
                    patch.object(pipeline, 'issues', side_effect=[[reason], []]):
                report = pipeline.pipeline('robot/task', Path(out))
                self.assertTrue(report['accepted'])
                self.assertEqual(report['selected'], path)
                self.assertEqual(report['solve_s'], 4.)
                self.assertIsNone(solve.call_args_list[0].kwargs['guess'])
                self.assertIs(solve.call_args_list[1].kwargs['guess'], seed if path == 'repair' else None)

    def test_refine_converged_restart_uses_restart_mesh(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from anyto_shooting import pipeline

        pb = SimpleNamespace(theta=12., robot=None, mirror=None)
        result = dict(status='Solve_Succeeded', solve_s=2., ok=True,
                      audit={}, intervals=[4], objective=1.)
        failed = dict(result, ok=False, status='Maximum_Iterations_Exceeded')
        with TemporaryDirectory() as out, patch.object(pipeline, 'problem', return_value=pb), \
                patch.object(pipeline, 'run', side_effect=[failed, result, result]) as solve, \
                patch.object(pipeline, 'resize', side_effect=lambda pb, scale: scale), \
                patch.object(pipeline, 'refine_guess', return_value=[]) as refine, \
                patch.object(pipeline, 'issues', side_effect=[['solver'], ['clearance'], []]):
            report = pipeline.pipeline('robot/task', Path(out))
            self.assertEqual(report['selected'], 'repair')
            self.assertEqual(report['solve_s'], 6.)
            self.assertEqual([c.kwargs['grid_scale'] for c in solve.call_args_list], [.9, .8, 1.])
            refine.assert_called_once_with([], .8, 1.)

    def test_mirrored_recovery_accounts_for_failed_attempt(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from anyto_shooting import pipeline

        pb = SimpleNamespace(theta=1., robot=None, mirror=[])
        result = dict(status='Solve_Succeeded', solve_s=2., ok=True,
                      audit={}, intervals=[4], objective=1.)
        failed = dict(result, ok=False, status='Maximum_Iterations_Exceeded',
                      stages=[dict(violation=.5)])
        seed = [{'T': .5}]
        with TemporaryDirectory() as out, patch.object(pipeline, 'problem', return_value=pb), \
                patch.object(pipeline, 'run', side_effect=[failed, result, result]) as solve, \
                patch.object(pipeline, 'resize'), patch.object(pipeline, 'refine_guess', return_value=seed), \
                patch.object(pipeline, 'issues', side_effect=[['solver'], ['base residual'], []]):
            report = pipeline.pipeline('robot/task', Path(out))
            self.assertTrue(report['accepted'])
            self.assertEqual(report['selected'], 'direct')
            self.assertEqual([a['mesh'] for a in report['attempts']], ['shooting', 'adaptive', 'direct'])
            self.assertEqual(report['solve_s'], 6.)
            self.assertIsNone(solve.call_args_list[1].kwargs['guess'])
            self.assertIs(solve.call_args_list[2].kwargs['guess'], seed)
            self.assertTrue(solve.call_args_list[2].kwargs['direct'])

    def test_reject_failed_high_spin(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from anyto_shooting import pipeline

        failed = dict(status='Maximum_Iterations_Exceeded', solve_s=2., ok=False,
                      audit={}, intervals=[4], objective=1.)
        with TemporaryDirectory() as out, patch.object(pipeline, 'problem', return_value=SimpleNamespace(theta=12., robot=None)), \
                patch.object(pipeline, 'run', return_value=failed) as solve:
            report = pipeline.pipeline('robot/task', Path(out))
            self.assertFalse(report['accepted'])
            self.assertIsNone(report['trajectory'])
            self.assertIsNone(report['selected'])
            self.assertEqual([c.kwargs['grid_scale'] for c in solve.call_args_list], [.9, .8])
            self.assertTrue(all(c.kwargs['guess'] is None for c in solve.call_args_list))

    def test_active_clearance_union(self):
        from anyto_shooting.continuation import add_clearance
        grid = dict(clearance=[])
        add_clearance(grid, {(0, 1): (np.array([4, 2]), np.array([1, 3]))})
        add_clearance(grid, {(0, 1): (np.array([3, 4]), np.array([2]))})
        self.assertEqual(grid['clearance'], [[0, 1, [2, 3, 4], [1, 2, 3]]])

    def test_physical_screen(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from anyto_shooting.pipeline import issues

        robot = SimpleNamespace(mu=.8)
        stage = dict(status='Solve_Succeeded', objective=1., violation=1e-7)
        audit = dict(tau_ratio_max=.9, vel_ratio_max=.9, motor_env_max=.9, base_resid_mg=.05)
        report = dict(ok=True, stages=[stage], audit=audit, **stage)
        with TemporaryDirectory() as out:
            arrays = {k: np.zeros((1, 3)) for k in ('root_position', 'root_quaternion_wxyz',
                      'joint_position', 'joint_velocity', 'joint_torque_ff', 'gen_acc', 'contact_force')}
            np.savez(Path(out) / 'dense.npz', **arrays)
            self.assertEqual(issues(report, Path(out), robot), [])
            audit.update(base_resid_mg=.12, selfcol_margin=-.04)
            arrays['contact_force'][0, 2] = -3.
            np.savez(Path(out) / 'dense.npz', **arrays)
            self.assertEqual(issues(report, Path(out), robot), ['base residual', 'clearance', 'contact'])
