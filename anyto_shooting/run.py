"""Run an AnyFlip task with multiple shooting and save the original physical trajectory."""
import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from anyflip import load_robot
from anyflip.to import tasks
from anyflip.to.solve import export, initial_guess
from anyflip.to.unified import convert_initial_guess, problem_to_motion_spec, unpack_to_anyflip
from anyto import dense_check
from . import flow, solve_motion
from .mesh import resize


def problem(task):
    robot, name = task.split('/')
    r = load_robot(robot)
    row = next((x for x in r.spec['targets'] if x['id'] == name), None)
    if row is None:
        raise ValueError(f'Unknown task {task}')
    return tasks.make_problem(tasks.parse(row, r), r)


def run(task, out, *, max_iter=5000, verbose=False, group_steps=False, condense=False,
        fast=False, grid_scale=None, guess=None, capture=None, direct=False, continuation=False,
        predict_shift=False):
    if grid_scale is None:
        grid_scale = 0.5 if fast else 1.
    pb = resize(problem(task), grid_scale)
    options = {}
    if fast:
        group_steps = True
        options = {
            'sqp.reuse_factors': 'yes',
            'sqp.acceptable_iter': 4,
            'sqp.acceptable_dual_inf_tol': .03,
            'sqp.acceptable_constr_viol_tol': 1e-5,
            'sqp.proactive_repair': 'yes',
            'sqp.constr_mult_init_max': 1000,
            'ipopt.mu_init': .01,
        }
    if predict_shift:
        options['sqp.predict_shift'] = 'yes'
    spec = problem_to_motion_spec(pb, task_id=task.split('/')[1])
    warm = guess is not None
    if direct:
        spec = replace(spec, cost=replace(spec.cost, res_box=.08))
    spin = continuation and not warm and abs(pb.theta) > 3 * np.pi
    if spin:
        from .continuation import spin_guess
        guess = spin_guess(pb)
    elif guess is None:
        guess = convert_initial_guess(pb, initial_guess(pb))
    else:
        options['ipopt.mu_init'] = 1e-4
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    stages = []

    def save(x0, x, info):
        np.savez(folder / f'stage{len(stages)}.npz', x0=x0, x=x)
        stages.append(info)
        if verbose:
            print('Stage', json.dumps(info), flush=True)

    start = perf_counter()
    grid = None
    if continuation:
        from .continuation import continue_motion, repair, spin_motion
        solve = spin_motion if spin else continue_motion
        if warm:
            solve = repair
        sol, meta, grid = solve(spec, guess, record=save, options=options,
                                max_iter=max_iter, verbose=verbose)
    else:
        sol, meta = solve_motion(spec, guess, record=save, verbose=verbose, group_steps=group_steps,
                                 condense=condense, max_iter=max_iter, ipopt=options, adaptive_int=not direct,
                                 tol=1e-5 if fast else 1e-6)
    elapsed = perf_counter() - start
    if capture is not None:
        capture.extend(sol)
    phases = unpack_to_anyflip(pb, sol)
    np.savez(folder / 'trajectory.npz', **{f'{i}_{k}': v for i, ph in enumerate(phases)
                                        for k, v in ph.items() if v is not None})
    trajectory = export(pb, dict(phases=phases), fps=250, sample=flow.batch, force=flow.sample_force)
    np.savez(folder / 'dense.npz', **{k: v for k, v in trajectory.items() if isinstance(v, np.ndarray)})
    audit = dense_check(pb.robot, trajectory)
    report = dict(task=task, backend='shooting', group_steps=group_steps, condense=condense,
                  status=meta['status'], ok=meta['ok'], predict_shift=predict_shift,
                  objective=meta['objective'], stages=stages, fast=fast, grid_scale=grid_scale,
                  intervals=[p.n for p in pb.phases], direct=direct, warm=warm, path_grid=grid,
                  solve_s=sum(s['seconds'] for s in stages), end_to_end_s=elapsed,
                  cpus=sorted(os.sched_getaffinity(0)), audit=audit)
    tmp = folder / 'result.json.tmp'
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(folder / 'result.json')
    return report


def suite_tasks():
    suite = Path(__file__).resolve().parents[1] / 'anyto/LARGE_RESULTS.csv'
    with suite.open(newline='') as f:
        return [row['task'] for row in csv.DictReader(f) if row['backend'] == 'ipopt']


def run_suite(args):
    failures = []
    for task in suite_tasks():
        folder = args.out / task
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / 'result.json').exists():
            command = [sys.executable, '-u', '-m', 'anyto_shooting.run', task, '--verbose',
                       '--out', str(args.out), '--max-iter', str(args.max_iter)]
            if args.fast:
                command.append('--fast')
            if args.grid_scale is not None:
                command.extend(['--grid-scale', str(args.grid_scale)])
            if args.condense:
                command.append('--condense')
            if args.group_steps:
                command.append('--group-steps')
            with (folder / 'run.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        report = folder / 'result.json'
        result = json.loads(report.read_text()) if report.exists() else {}
        print(task, result.get('status', 'error'), flush=True)
        if not result.get('ok'):
            failures.append(task)
    return bool(failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or suite')
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto_shooting/results'))
    parser.add_argument('--max-iter', type=int, default=5000)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--fast', action='store_true', help='Coarser grid, paired stages and earlier acceptable stop')
    parser.add_argument('--grid-scale', type=float, help='Interval count multiplier in (0, 1]')
    parser.add_argument('--condense', action='store_true', help='Simulate odd nodes inside paired steps')
    parser.add_argument('--group-steps', action='store_true',
                        help='Factor consecutive pairs of shooting steps as a single QP stage')
    args = parser.parse_args()
    if args.task == 'suite':
        raise SystemExit(run_suite(args))
    result = run(args.task, args.out, max_iter=args.max_iter, verbose=args.verbose,
                 group_steps=args.group_steps, condense=args.condense,
                 fast=args.fast, grid_scale=args.grid_scale)
    print(args.task, result['status'], round(result['solve_s'], 3), 's')
    raise SystemExit(0 if result['ok'] else 1)
