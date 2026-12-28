"""Stage labels, exact CasADi derivatives and the HPIPM trajectory solver ABI."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import casadi as ca
import numpy as np


def phase_order(n, phases):
    """Label introduced variables. Dependencies, including periodic ones, come from AD."""
    time = np.full(n, -1, dtype=np.int32)
    start = 0
    for phase in phases:
        steps = phase['p'].n
        nodes = start + np.arange(steps + 1)
        time[phase['T']] = start
        for body in phase['bodies'].values():
            for key in ('Q', 'Vs', 'As', 'Un', 'W'):
                if key in body:
                    time[body[key]] = nodes
            for key in ('Qm', 'Vms', 'Ams', 'Um'):
                if key in body:
                    time[body[key]] = nodes[1:]
            # A terminal wheel hub used by every rolling bound is a shared parameter.
            if 'roll_anchor' in body:
                time[body['roll_anchor']] = start
            if 'R_int' in body:
                idx = body['R_int_iv']
                time[body['R_int']] = np.resize(nodes[idx + 1], body['R_int'].shape[1])
        for contact in phase['contacts'].values():
            time[contact['F']] = nodes
            time[contact['Fm']] = nodes[1:]
            if contact['P_imp'] is not None:
                time[contact['P_imp']] = start
        for slack in phase['clr_slacks'].values():
            time[slack['var']] = np.resize(nodes[slack['idx_clr'] + 1], slack['var'].shape[1])
        start += steps
    if np.any(time < 0):
        raise ValueError('A trajectory variable has no stage')
    return time


_PTR = ct.POINTER(ct.c_double)
_EVAL = ct.CFUNCTYPE(ct.c_int, ct.c_int, _PTR, ct.c_double, _PTR, _PTR)


class _Problem(ct.Structure):
    _fields_ = ([(key, ct.c_int) for key in ('n', 'm', 'nj', 'nh')]
                + [(key, ct.c_void_p) for key in 'time ji jj hi hj xl xu gl gu x lam z g'.split()]
                + [('evaluate', _EVAL)])


class _Report(ct.Structure):
    _fields_ = ([(key, ct.c_double) for key in ('objective', 'mu', 'primal', 'dual', 'seconds')]
                + [(key, ct.c_int) for key in ('iterations', 'calls', 'stages')]
                + [('complementarity', ct.c_double), ('accepted', ct.c_int), ('rejected', ct.c_int),
                   ('explicit_qps', ct.c_int), ('corrections', ct.c_int), ('restorations', ct.c_int)])


class NativeSQP:
    def __init__(self, nlp, options, x, f, g, grad, jac, *, admm=False, derivatives=None):
        self.admm = admm
        self.derivatives = derivatives
        self.cppad_blocks = nlp.cppad_blocks
        root = Path(__file__).resolve().parents[1]
        path = root / 'outputs/anyto/exp/build/libstructured_sqp.so'
        library = os.environ.get('ANYTO_OCP_LIB', path)
        try:
            self.api = ct.CDLL(str(library))
            self.solve = self.api.solve_admm_v1 if admm else self.api.solve_sqp_v1
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f'Cannot load {library}. Run scripts/anyto.sh build-ocp. {exc}') from exc
        self.solve.argtypes = [ct.POINTER(_Problem), ct.POINTER(_Report), ct.c_char_p, ct.c_size_t, ct.c_size_t]
        if admm:
            self.solve.argtypes += [ct.POINTER(ct.c_int)]
        self.solve.restype = ct.c_int
        # The compiler also uses these options for its explicit reference run.
        # SQP-specific overrides have priority over legacy option names.
        keys = ('max_iter', 'tol', 'print_level', 'mu_init', 'warm_start_init_point',
                'warm_start_bound_push', 'acceptable_iter', 'acceptable_constr_viol_tol',
                'acceptable_dual_inf_tol', 'acceptable_compl_inf_tol', 'acceptable_obj_change_tol')
        native = {key: options['ipopt.' + key] for key in keys if 'ipopt.' + key in options}
        for key, value in options.items():
            if key.startswith('sqp.'):
                if key[4:] not in (*keys, 'qp_tol', 'qp_max_iter', 'proactive_repair', 'compact', 'reuse_factors',
                                   'constr_mult_init_max', 'polish', 'predict_shift'):
                    raise ValueError(f'Unknown SQP option {key}')
                native[key[4:]] = value
        self.options = ''.join(f'{key} {value}\n' for key, value in native.items()).encode()
        self.stages = np.ascontiguousarray(getattr(nlp, 'stages', np.zeros(nlp.nx)), dtype=np.int32)
        if self.stages.shape != (nlp.nx,) or self.stages.min() < 0 or self.stages.max() > nlp.nx:
            raise ValueError('Invalid stage assignment')
        # The driver has already evaluated f and g at accepted iterates.
        # Give it derivative-only kernels while retaining the public callbacks.
        self.fn = [ca.Function('value_f', [x], [f]), ca.Function('value_g', [x], [ca.densify(g)]),
                   ca.Function('gradient', [x], [grad]), ca.Function('jacobian', [x], [jac]),
                   nlp.callbacks['hess_lag']]
        self.buffers = [fn.buffer() for fn in self.fn]
        ji, jj = self.fn[3].sparsity_out(0).get_triplet()
        hj, hi = self.fn[4].sparsity_out(0).get_triplet()
        self.indices = [np.asarray(a, dtype=np.int32) for a in (ji, jj, hi, hj)]
        self.stats_data = {}

    def stats(self):
        return self.stats_data

    def __call__(self, *, x0, lbx, ubx, lbg, ubg, lam_x0=None, lam_g0=None):
        n, m = self.stages.size, self.fn[1].numel_out(0)
        x = np.array(x0, dtype=float, copy=True, order='C')
        lam = np.zeros(m) if lam_g0 is None else np.array(lam_g0, dtype=float, copy=True)
        z = np.zeros(n) if lam_x0 is None else np.array(lam_x0, dtype=float, copy=True)
        values = np.full(m, np.nan)
        bounds = [np.ascontiguousarray(v, dtype=float) for v in (lbx, ubx, lbg, ubg)]
        arrays = [self.stages, *self.indices, *bounds, x, lam, z, values]
        if [a.shape for a in arrays[5:]] != [(k,) for k in (n, n, m, m, n, m, n, m)]:
            raise ValueError('Invalid vector sizes')
        lengths = [1, m, n, len(self.indices[0]), len(self.indices[2])]
        errors = []

        @_EVAL
        def evaluate(kind, point, scale, multipliers, output):
            if errors:
                return 0
            try:
                if not lengths[kind]:
                    return 1
                out = np.ctypeslib.as_array(output, shape=(lengths[kind],))
                if self.derivatives is not None and kind >= 2:
                    dual = np.ctypeslib.as_array(multipliers, shape=(m,)) if kind == 4 and m else None
                    self.derivatives(kind, np.ctypeslib.as_array(point, shape=(n,)), scale, dual, out)
                    return int(np.isfinite(out).all())
                buf, run = self.buffers[kind]
                buf.set_arg(0, memoryview(np.ctypeslib.as_array(point, shape=(n,))))
                if kind == 4:
                    factor = np.array([scale])
                    buf.set_arg(2, memoryview(factor))
                    if m:
                        buf.set_arg(3, memoryview(np.ctypeslib.as_array(multipliers, shape=(m,))))
                buf.set_res(0, memoryview(out))
                run()
                return int(np.isfinite(out).all())
            except BaseException as error:
                errors.append(error)
                return 0

        problem = _Problem(n, m, lengths[3], lengths[4], *(a.ctypes.data for a in arrays), evaluate)
        report = _Report()
        inner = ct.c_int()
        extra = [ct.byref(inner)] if self.admm else []
        status = self.solve(ct.byref(problem), ct.byref(report), self.options, ct.sizeof(problem), ct.sizeof(report), *extra)
        if status == -1002:
            raise RuntimeError("SQP ABI mismatch. Rebuild with scripts/anyto.sh build-ocp.")
        if errors:
            raise errors[0]
        if status <= -10:
            raise RuntimeError(f'Native OCP solver failed with status {status}')
        names = {0: 'Solve_Succeeded', 1: 'Solved_To_Acceptable_Level', -1: 'Maximum_Iterations_Exceeded',
                 -2: 'SQP_Step_Rejected', -3: 'Error_In_Step_Computation'}
        self.stats_data = dict(cppad_blocks=self.cppad_blocks, backend='admm' if self.admm else 'sqp', admm_iters=inner.value,
                               return_status=names.get(status, f'Exit_{status}'), iter_count=report.iterations,
                               iterations=dict(mu=[report.mu], inf_pr=[report.primal], inf_du=[report.dual]),
                               inf_du=report.dual, complementarity=report.complementarity,
                               accepted=report.accepted, rejected=report.rejected,
                               explicit_qps=report.explicit_qps, corrections=report.corrections, restorations=report.restorations,
                               ocp_stages=report.stages, step_calls=report.calls, step_s=report.seconds)
        return dict(x=ca.DM(x), f=report.objective, lam_x=ca.DM(z), lam_g=ca.DM(lam), g=ca.DM(values))


def sample_order(n, phases):
    """Time labels for the standalone examples with node and midpoint arrays."""
    order = np.full(n, -1, dtype=np.int32)
    start = 0
    for phase in phases:
        steps = phase['n']
        order[phase['T']] = start
        for idx in phase.values():
            if isinstance(idx, np.ndarray) and idx.ndim == 2:
                order[idx] = start + np.arange(steps + 1 - idx.shape[1], steps + 1)
        start += steps
    return order
