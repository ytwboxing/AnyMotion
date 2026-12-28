"""Compare IPOPT and native SQP with HPIPM or ADMM on the same unmodified NLP and initial point."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from anyto.collocation import default_ipopt_opts, sample_multiphase_250hz
from anyto.unified import compile_motion, pack_initial_guess, unpack_motion


def problem(task, *, build=compile_motion):
    from anytask.apparatus import to_unified_guess
    from anytask.registry import load_task_module

    module = load_task_module(task)
    pb = module.make_problem()
    compiled = build(module.build_motion_spec(pb))
    raw = module.initial_guess(pb)
    if task == 'tosscatch':
        guess = module._to_unified_guess(pb, raw)
    else:
        mapping = module.CMAP if task == 'webster' else module._CMAP_G
        guess = to_unified_guess(pb.phases, raw, 'g1', mapping)
    return pb, compiled, pack_initial_guess(compiled, guess)


def evaluate(nlp, x):
    """Independent check using the original symbolic blocks, before the AD scatter."""
    def violation(v, lo, hi):
        return float(max(np.max(lo - v, initial=0.), np.max(v - hi, initial=0.)))

    if not np.isfinite(x).all():
        raise ValueError('Nonfinite solution')
    worst = violation(x, np.concatenate(nlp.lbx), np.concatenate(nlp.ubx))
    objective = 0.
    for fn, idx, lb, ub, cost, params in nlp.blocks:
        args = (x[idx],) if params is None else (x[idx], params)
        value = np.asarray(fn.map(idx.shape[1])(*args))
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite value in original block')
        if cost:
            objective += float(value.sum())
        else:
            worst = max(worst, violation(value, lb, ub))
    return objective, worst


def audit_webster(pb, sol, folder, **sampling):
    from anytask.apparatus.builder import from_unified_sol
    from anytask.tasks.parkour import webster

    mapping = {**webster.CMAP, 'hero_3pt': ['feet', 'rh_fist']}
    phases = from_unified_sol(sol, 'g1', mapping, phases=pb.phases)
    forces = {'left_foot': 'F_lf', 'both_feet': 'F_both', 'hero_3pt': 'F_hero'}

    def assign(out, gi, mode, values):
        out[forces[mode]][gi] = values

    traj = sample_multiphase_250hz(pb.robot, phases, force_channels={'F_lf': 9, 'F_both': 18, 'F_hero': 21},
                                  assign_force_fn=assign, **sampling)
    scene = pb.arena.build_mujoco_scene(pb.robot.mjcf_path, folder / 'webster.xml')
    audit, _ = webster.audit_trajectory(pb, traj, scene)
    return audit


def check(task, pb, compiled, x, folder, **sampling):
    objective, violation = evaluate(compiled.nlp, x)
    info = dict(objective=objective, max_violation=violation)
    if task == 'webster':
        info['audit'] = audit_webster(pb, unpack_motion(compiled, x), folder, **sampling)
        # Keep the raw audit. Even a nanosecond beyond a phase duration
        # bound can change the contact mode at a 250 Hz sample.
        nlp = compiled.nlp
        projected = np.clip(x, np.concatenate(nlp.lbx), np.concatenate(nlp.ubx))
        if not np.array_equal(projected, x):
            info['projection_max'] = float(np.max(np.abs(projected - x)))
            info['projected_audit'] = audit_webster(pb, unpack_motion(compiled, projected), folder, **sampling)
    return info


def compare(compiled, original, candidate):
    diff = np.abs(original - candidate)
    result = dict(max_variable=float(diff.max()))
    for key in ('Q', 'Qm', 'Vs', 'Vms', 'As', 'Ams', 'Un', 'Um', 'W', 'R_int', 'T', 'F', 'Fm', 'P_imp'):
        groups = []
        for ph in compiled.phases:
            for block in (ph, *ph['bodies'].values(), *ph['contacts'].values()):
                if block.get(key) is not None:
                    groups.append(np.max(diff[block[key]], initial=0.))
        if groups:
            result[key] = float(max(groups))
    return result


def compare_flip(args, modes, folder):
    """Run the regular AnyFlip pipeline including both stages and the dense audit."""
    from anyflip import load_robot
    from anyflip.to import tasks
    from anyflip.to.solve import export, initial_guess, solve
    from anyto import dense_check

    robot, task = args.task.split('/', 1)
    r = load_robot(robot)
    row = next(x for x in r.spec['targets'] if x['id'] == task)
    pb = tasks.make_problem(tasks.parse(row, r), r)
    guess = initial_guess(pb)
    solutions = []
    for mode in modes:
        os.environ['ANYTO_SOLVER'] = mode
        start = perf_counter()
        result = solve(pb, guess, max_iter=args.max_iter, verbose=False, task_id=task,
                       ipopt={'ipopt.mumps_mem_percent': 100})
        elapsed = perf_counter() - start
        if not result['ok']:
            raise RuntimeError(f"{mode} failed: {result['status']}")
        audit = dense_check(r, export(pb, result, fps=250))
        info = dict(backend=mode, solve_s=result['wall'], setup_s=result['setup'],
                    end_to_end_s=elapsed, status=result['status'], iters=result['iters'],
                    objective=result['objective'], audit={key: float(audit[key]) for key in
                    ('base_resid_mg', 'tau_ratio_max', 'motor_env_max')})
        (folder / f'{mode}.json').write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2), flush=True)
        data = {f'{i}_{k}': v for i, ph in enumerate(result['phases']) for k, v in ph.items()}
        np.savez(folder / f'{mode}.npz', **data)
        solutions.append(result)
    for b, mode in zip(solutions[1:], modes[1:]):
        a = solutions[0]
        delta = {key: max(float(np.max(np.abs(x[key] - y[key]), initial=0.))
                          for x, y in zip(a['phases'], b['phases']))
                 for key in ('Q', 'V', 'A', 'Am', 'T', 'L', 'Lm')}
        delta.update(speedup=a['wall'] / b['wall'], objective=abs(a['objective'] - b['objective']))
        (folder / ('delta.json' if mode == 'sqp' else 'delta_admm.json')).write_text(json.dumps(delta, indent=2))
        print(mode, json.dumps(delta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or webster, thomas, tosscatch')
    parser.add_argument('--backend', choices=['ipopt', 'sqp', 'admm', 'both', 'all'], default='all')
    parser.add_argument('--output', type=Path, default=Path('outputs/anyto/comparison'))
    parser.add_argument('--max-iter', type=int, default=1200)
    args = parser.parse_args()
    if '/' in args.task:
        if args.task.count('/') != 1 or not all(k.replace('_', '').replace('-', '').isalnum() for k in args.task.split('/')):
            parser.error('Expected robot/id')
    elif args.task not in ('webster', 'thomas', 'tosscatch'):
        parser.error('Unknown task')
    folder = (args.output / args.task).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    modes = {'both': ('ipopt', 'sqp'), 'all': ('ipopt', 'sqp', 'admm')}.get(args.backend, (args.backend,))
    if '/' in args.task:
        return compare_flip(args, modes, folder)
    pb, compiled, x0 = problem(args.task)
    nlp = compiled.nlp
    results = {}
    for mode in modes:
        opts = default_ipopt_opts(max_iter=args.max_iter, verbose=False, extra={'ipopt.mumps_mem_percent': 100})
        start = perf_counter()
        solver = nlp.solver(opts, backend=mode)
        setup = perf_counter() - start
        start = perf_counter()
        result = nlp.solve(solver, x0.copy())
        seconds = perf_counter() - start
        stats = solver.stats()
        x = np.asarray(result['x']).ravel()
        np.savez(folder / f'{mode}.npz', x=x, x0=x0)
        info = dict(backend=mode, status=stats['return_status'], iters=stats['iter_count'],
                    setup_s=setup, solve_s=seconds, **check(args.task, pb, compiled, x, folder))
        if mode in ('sqp', 'admm'):
            info.update({key: stats[key] for key in (
                'ocp_stages', 'step_calls', 'step_s', 'inf_du', 'complementarity',
                'admm_iters', 'explicit_qps', 'corrections', 'restorations', 'rejected')})
        (folder / f'{mode}.json').write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2), flush=True)
        if info['status'] not in ('Solve_Succeeded', 'Solved_To_Acceptable_Level'):
            raise RuntimeError(f"{mode} failed, see {folder}")
        results[mode] = (x, info)
        del solver
    for mode in modes[1:]:
        (ref, a), (candidate, b) = results['ipopt'], results[mode]
        delta = compare(compiled, ref, candidate)
        delta.update(speedup=a['solve_s'] / b['solve_s'], objective=abs(a['objective'] - b['objective']))
        (folder / ('delta.json' if mode == 'sqp' else 'delta_admm.json')).write_text(json.dumps(delta, indent=2))
        print(mode, json.dumps(delta, indent=2))


if __name__ == '__main__':
    main()
