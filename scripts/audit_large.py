"""Evaluate saved solutions on the actual final IPOPT transcription without optimizing."""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch
from weakref import WeakValueDictionary

import numpy as np

from anyflip import load_robot
from anyflip.to import tasks
from anyflip.to.solve import initial_guess, solve, export
from anyflip.to.unified import unpack_to_anyflip
from anyto import dense_check
from anyto.nlp import NLP
from anyto.unified import compiler
from scripts.compare_anyto import evaluate
from scripts.large_report import MODES, selected_stage


def replay(pb, directory, result, settings=None, *, build_motion=None):
    """Recover the exact promoted intervals, impact variables and slack layout.

    Only archived primal vectors are used. Stop at the stage retained by
    solve_motion. Refuse a mismatch in dimensions, cost, or exported trajectory.
    """
    class ReachedStage(Exception):
        pass

    index = selected_stage(result)
    if index is None:
        raise ValueError('Cannot identify selected stage')
    log = directory/'run.log'
    labels = re.findall(r'\[unified:[^\]]+:(\w+)\] compiled solver', log.read_text()) if log.exists() else []
    lookup = WeakValueDictionary()
    compile_motion = compiler.compile_motion
    count = 0
    selected = None

    def build(*args, **kw):
        motion = (build_motion or compile_motion)(*args, **kw)
        lookup[id(motion.nlp)] = motion
        return motion

    def read(nlp, x0, **kw):
        nonlocal count, selected
        step = result['stages'][count]
        n_g = sum((np.isfinite(lb) | np.isfinite(ub)).sum() for _, _, lb, ub, cost, _ in nlp.blocks if not cost)
        if (nlp.nx, n_g) != (step['n'], step['m']):
            raise ValueError(f'Grid replay mismatch at {count} in {directory}')
        with np.load(directory/f'stage{count}.npz') as data:
            x = data['x']
        if count == index:
            if settings is not None:
                for name in ('ipopt', 'max_iter', 'tol'):
                    settings[name] = kw[name]
                duals = [key for key in ('lam_x0', 'lam_g0') if kw.get(key) is not None]
                settings['dual_inputs'] = step.get('inputs', duals)
            selected = lookup[id(nlp)], x
            raise ReachedStage
        count += 1
        next_label = labels[count] if count < len(labels) else ''
        return x, dict(status=step['status'], iters=step['iterations'], wall_s=0., setup_s=0.,
                       objective=step['objective'], mu_last=step.get('mu_last', 1e-4 if next_label == 's1b' else .1),
                       inf_pr_last=step.get('inf_pr_last', step['violation']),
                       lam_x=np.zeros_like(x), lam_g=np.zeros(n_g),
                       ok=step['status'] in ('Solve_Succeeded', 'Solved_To_Acceptable_Level'))

    with patch.object(compiler, 'compile_motion', compile_motion if build_motion else build), \
            patch.object(compiler, 'run_nlp', read), \
            patch.object(NLP, 'solver', return_value=None):
        try:
            name = result['task'].split('/')[1]
            if build_motion is None:
                solve(pb, initial_guess(pb), task_id=name, verbose=False)
            else:
                from anyflip.to.unified import problem_to_motion_spec, convert_initial_guess
                spec = problem_to_motion_spec(pb, task_id=name)
                if result.get('path_grid'):
                    from anyto_shooting.continuation import path_model
                    model = path_model(spec, result['path_grid'])
                    with np.load(directory / f'stage{index}.npz') as archive:
                        selected = model, archive['x']
                    raise ReachedStage
                if result.get('direct'):
                    from dataclasses import replace
                    spec = replace(spec, cost=replace(spec.cost, res_box=.08))
                model = build(spec)
                guess = convert_initial_guess(pb, initial_guess(pb))
                compiler.solve_motion(model, guess, recompile=build, max_iter=5000,
                                      adaptive_int=not result.get('direct'), verbose=False)
        except ReachedStage:
            pass
    if selected is None:
        raise ValueError(f'Selected stage was never reached in {directory}')
    motion, x = selected
    f, violation = evaluate(motion.nlp, x)
    step = result['stages'][index]
    np.testing.assert_allclose([f, violation], [step['objective'], step['violation']], rtol=1e-9, atol=1e-9)
    solution = compiler.unpack_motion(motion, x)
    phases = unpack_to_anyflip(pb, solution)
    with np.load(directory/'trajectory.npz') as trajectory:
        for i, phase in enumerate(phases):
            for key, value in phase.items():
                np.testing.assert_array_equal(value, trajectory[f'{i}_{key}'])
    return motion, x, solution, phases


def transfer(source, reference):
    """Copy all physical variables and recompute only grid-dependent auxiliaries."""
    model, x, solution, _ = source
    y, _, _ = compiler._map_primal_dual(model, x, np.zeros_like(x), np.zeros(0), reference, solution)
    # The warm-start helper clips the RNEA residual and offsets the clearance
    # slack. For evaluation instead use the required residual and minimum slack.
    kind = np.zeros(len(y), dtype=int)
    for phase in reference.phases:
        for body in phase['bodies'].values():
            if 'R_int' in body:
                kind[body['R_int']] = 1
        for info in phase.get('clr_slacks', {}).values():
            kind[info['var']] = 2
    y[kind != 0] = 0.
    for fn, idx, lower, _, cost, params in reference.nlp.blocks:
        if cost or not kind[idx].any():
            continue
        val = np.asarray(fn.map(idx.shape[1])(y[idx], params))
        for code in (1, 2):
            rows = kind[idx[:, 0]] == code
            if not rows.any():
                continue
            cols = idx[rows]
            assert np.all(kind[cols] == code)
            z = val[-len(cols):]
            y[cols] = z if code == 1 else np.maximum(0., lower - z)
    return y


def audit(folder, modes):
    record = json.loads((folder/'ipopt/result.json').read_text())
    robot, name = record['task'].split('/')
    r = load_robot(robot)
    row = next(x for x in r.spec['targets'] if x['id'] == name)
    pb = tasks.make_problem(tasks.parse(row, r), r)
    ref = replay(pb, folder/'ipopt', record)
    grid = ref[0]
    for mode in modes:
        directory = folder/mode
        if not (directory/'result.json').exists():
            continue
        run = json.loads((directory/'result.json').read_text())
        if not run['ok']:
            continue
        src = ref if mode == 'ipopt' else replay(pb, directory, run)
        y = transfer(src, grid)
        objective, violation = evaluate(grid.nlp, y)
        dense = export(pb, dict(phases=src[3]), fps=250)
        f = dense['contact_force'].reshape(len(dense['time_s']), -1, 3)
        cone = np.linalg.norm(f[:, :, :2], axis=2) - r.mu * f[:, :, 2]
        audit = dict(on_ipopt_objective=objective, on_ipopt_violation=violation,
                     on_ipopt_dx=float(np.max(np.abs(y-ref[1]))),
                     peak_force_n=float(np.linalg.norm(f, axis=2).max()),
                     cone_excess_n=float(np.maximum(0., cone).max()),
                     min_normal_n=float(f[:, :, 2].min()), **dense_check(r, dense))
        print(record['task'], mode, audit, flush=True)
        temp = directory/'reference_grid.json.tmp'
        temp.write_text(json.dumps(audit, indent=2))
        temp.replace(directory/'reference_grid.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or suite')
    parser.add_argument('--min-seconds', type=float, default=120.)
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto/large'))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    args = parser.parse_args()
    if args.task == 'suite':
        from scripts.large_report import cases
        for task, _ in cases(args.out/'anyflip_to_tasks.csv', args.min_seconds):
            if (args.out/task/'ipopt/result.json').exists():
                audit(args.out/task, args.modes)
    else:
        audit(args.out/args.task, args.modes)
