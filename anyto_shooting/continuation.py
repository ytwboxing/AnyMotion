"""Warm-start the path constraints from a less expensive shooting problem."""
from dataclasses import replace

import numpy as np

from anyto.collocation import default_ipopt_opts, run_nlp
from anyto.unified import compiler
from .transcription import compile_motion


def path_model(spec, grid, record=None):
    """Recreate the exact path constraints from the per-attempt manifest."""
    cost = replace(spec.cost, res_box=grid['box'], int_nodes=tuple(grid['nodes']))
    active = {(p, c): (np.array(iv, int), np.array(rows, int) if rows is not None else None)
              for p, c, iv, rows in grid['clearance']}
    return compile_motion(replace(spec, cost=cost), record=record, group_steps=True,
                          clr_intervals=active, clr_nodes=grid.get('clr_nodes', (.25, .75)))


def add_clearance(grid, detected):
    active = {(p, c): (iv, rows) for p, c, iv, rows in grid['clearance']}
    for key, (iv, rows) in detected.items():
        before, components = active.get(key, ([], []))
        indices = np.union1d(before, iv).astype(int).tolist()
        union = (None if components is None or rows is None
                 else np.union1d(components, rows).astype(int).tolist())
        active[key] = indices, union
    grid['clearance'] = [[p, c, iv, rows] for (p, c), (iv, rows) in sorted(active.items())]


def continue_motion(spec, guess, *, record, options, max_iter, verbose):
    # The first pass supplies an initial guess only. It cannot be exported as
    # a successful result, even if the SQP accepts its looser tolerances.
    seed = replace(spec, cost=replace(spec.cost, int_nodes=()))
    model = compile_motion(seed, record=record, group_steps=True)
    common = {**options, 'sqp.acceptable_iter': 1, 'sqp.qp_max_iter': 1}
    start = {**common, 'sqp.acceptable_dual_inf_tol': .3,
             'sqp.acceptable_constr_viol_tol': 5e-4}
    x, meta = run_nlp(model.nlp, compiler.pack_initial_guess(model, guess), tag='seed',
                      max_iter=min(245, max_iter), tol=1e-4, verbose=verbose, ipopt=start,
                      return_duals=True)
    sol = compiler.unpack_motion(model, x)
    grid = dict(nodes=[.25, .75], box=.08, clearance=[])
    target = path_model(spec, grid, record)
    _, clearance, _, _ = compiler._audit_intervals_fast(target, sol)
    for k in range(2):
        if clearance:
            add_clearance(grid, clearance)
            target = path_model(spec, grid, record)
        warm = {**common, 'sqp.acceptable_dual_inf_tol': .05,
                'ipopt.warm_start_init_point': 'yes', 'ipopt.warm_start_bound_push': 1e-5,
                'ipopt.mu_init': 1e-4 if k == 0 else 1e-5}
        limit = min(max_iter, 240 if k == 0 else 100)
        opts = default_ipopt_opts(max_iter=limit, tol=1e-5, verbose=verbose, extra=warm)
        solver = target.nlp.solver(opts)
        x0, lx, lg = compiler._map_primal_dual(model, x, meta['lam_x'], meta['lam_g'], target, sol)
        x, meta = run_nlp(target.nlp, x0, tag='path', verbose=verbose, solver=solver,
                          lam_x0=lx, lam_g0=lg, return_duals=True)
        sol = compiler.unpack_motion(target, x)
        if not meta['ok'] or k:
            break
        _, clearance, _, depth = compiler._audit_intervals_fast(target, sol)
        if depth <= .009:
            break
        model = target
    return sol, meta, grid


def repair(spec, guess, *, record, options, max_iter, verbose):
    """Recheck collision pairs and torque extrema on a denser time grid."""
    grid = dict(nodes=[1/6, 1/3, 2/3, 5/6], box=.072, clearance=[],
                clr_nodes=[i/8 for i in range(1, 8)])
    model = path_model(spec, grid, record)
    x = compiler.pack_initial_guess(model, guess)
    meta = dict(lam_x=np.zeros_like(x), lam_g=np.zeros(0))
    for k in range(3):
        sol = compiler.unpack_motion(model, x)
        _, clearance, _, depth = compiler._audit_intervals_fast(model, sol, check_ground=True)
        if k and depth <= .009:
            break
        add_clearance(grid, clearance)
        target = path_model(spec, grid, record)
        start = {**options, 'sqp.qp_max_iter': 1,
                 'sqp.acceptable_iter': 1, 'sqp.acceptable_dual_inf_tol': .05,
                 'ipopt.mu_init': 1e-4 if not k else 1e-5}
        if k:
            start.update({'ipopt.warm_start_init_point': 'yes', 'ipopt.warm_start_bound_push': 1e-5})
        opts = default_ipopt_opts(max_iter=min(max_iter, 160 if not k else 75),
                                  tol=1e-5, verbose=verbose, extra=start)
        solver = target.nlp.solver(opts)
        x0, lx, lg = compiler._map_primal_dual(model, x, meta['lam_x'], meta['lam_g'], target, sol)
        x, meta = run_nlp(target.nlp, x0, tag='repair', verbose=verbose, solver=solver,
                          lam_x0=lx if k else None, lam_g0=lg if k else None, return_duals=True)
        model = target
        if not meta['ok']:
            break
    return compiler.unpack_motion(model, x), meta, grid


def spin_guess(pb):
    """Seed short flights with part of the rotation before takeoff/after landing."""
    from scipy.spatial.transform import Rotation
    from anyflip.to.solve import initial_guess
    from anyflip.to.unified import convert_initial_guess

    phases = [replace(p, T=(p.T[0], min(p.T[1], p.T[0] + .4))) if not p.contact else p
              for p in pb.phases]
    guess = initial_guess(replace(pb, phases=phases))
    for phase, sample in zip(phases, guess):
        if phase.contact:
            continue
        fraction = np.linspace(0., 1., phase.n + 1)
        shift = (.73 - 1.17 * fraction) * np.sign(pb.theta)
        q = sample['Q']
        q[3:7] = (Rotation.from_rotvec(pb.axis * shift[:, None])
                  * Rotation.from_quat(q[3:7].T)).as_quat().T
        sample['W'] += shift
        sample['V'][3:6] *= 1 - 1.17 / abs(pb.theta)
    return convert_initial_guess(pb, guess)


def spin_motion(spec, guess, *, record, options, max_iter, verbose):
    """For high-spin jumps, restore the motor limits before accepting any result."""
    grid = dict(nodes=[.25, .75], box=.075, clearance=[])
    common = {**options, 'sqp.acceptable_iter': 1, 'sqp.qp_max_iter': 1}
    x = None
    for scale in (1.45, 1.12, 1.):
        final = scale == 1.
        base = spec.cost
        cost = replace(base, tau_margin=scale * base.tau_margin, vel_margin=scale * base.vel_margin,
                       env_margin=scale * base.env_margin)
        model = path_model(replace(spec, cost=cost), grid, record)
        opts = {**common, 'sqp.acceptable_dual_inf_tol': .05 if final else .3,
                'sqp.acceptable_constr_viol_tol': 1e-5 if final else 5e-4,
                'ipopt.mu_init': .01 if x is None else .001}
        if x is None:
            x = compiler.pack_initial_guess(model, guess)
        x, meta = run_nlp(model.nlp, x, tag=f'motor-{scale:g}', max_iter=min(max_iter, 320 if final else 135),
                          tol=1e-5 if final else 1e-4, verbose=verbose, ipopt=opts)
    return compiler.unpack_motion(model, x), meta, grid
