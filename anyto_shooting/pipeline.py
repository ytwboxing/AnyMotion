"""Solve from scratch, refine only if the dense physical checks request it."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.large_report import selected_stage
from .mesh import refine_guess, resize
from .run import problem, run, suite_tasks


VERSION = 3


def issues(report, folder, robot):
    if not report['ok']:
        return ['solver']
    reasons = []
    idx = selected_stage(report)
    if idx is None or not report['stages'][idx]['violation'] <= 1e-5:
        reasons.append('constraints')
    audit = report['audit']
    if any(audit[key] > 1. for key in ('tau_ratio_max', 'vel_ratio_max', 'motor_env_max')):
        reasons.append('actuator')
    if audit['base_resid_mg'] > .10:
        reasons.append('base residual')
    if min(audit.get('clear_margin_m', 0.), audit.get('selfcol_margin', 0.)) < -.01:
        reasons.append('clearance')
    with np.load(folder / 'dense.npz') as data:
        f = data['contact_force'].reshape(-1, 3)
        numeric = ('root_position', 'root_quaternion_wxyz', 'joint_position',
                   'joint_velocity', 'joint_torque_ff', 'gen_acc', 'contact_force')
        if (not all(np.isfinite(data[key]).all() for key in numeric)
                or not all(np.isfinite(v) for v in audit.values())):
            reasons.append('nonfinite')
        elif f[:, 2].min() < -1. or (np.linalg.norm(f[:, :2], axis=1) - robot.mu * f[:, 2]).max() > 1.:
            reasons.append('contact')
    return reasons


def pipeline(task, out, *, max_iter=700, verbose=False, predict_shift=False):
    start = perf_counter()
    pb = problem(task)
    attempts = []
    high_spin = abs(pb.theta) > 3 * np.pi
    scale = .9 if high_spin else .5

    def attempt(name, scale, guess=None, *, adaptive=False, direct=False):
        directory = out / name
        solution = []
        result = run(task, directory, max_iter=min(max_iter, 180) if direct else max_iter,
                     verbose=verbose, fast=True, continuation=not (adaptive or direct),
                     grid_scale=scale, capture=solution, guess=guess, direct=direct,
                     predict_shift=predict_shift)
        reasons = issues(result, directory / task, pb.robot)
        attempts.append(dict(mesh=name, status=result['status'], solve_s=result['solve_s'],
                             grid_scale=scale, intervals=result['intervals'], objective=result['objective'],
                             issues=reasons, audit=result['audit']))
        return result, solution, reasons

    result, solution, reasons = attempt('shooting', scale)
    if reasons and (not result['ok'] or 'nonfinite' in reasons):
        # A large infeasibility after activating path constraints needs a
        # gentler transition. Reduced models can afford adaptive promotion.
        violation = result['stages'][-1]['violation'] if result.get('stages') else 0.
        if not high_spin and pb.mirror is not None and violation > .1:
            result, solution, reasons = attempt('adaptive', scale, adaptive=True)
        else:
            scale = .8
            result, solution, reasons = attempt('restart', scale)

    # A successful restart can still violate constraints between nodes.
    # Prolongate only a finite, converged trajectory, using its actual mesh.
    if reasons and result['ok'] and 'nonfinite' not in reasons:
        direct = attempts[-1]['mesh'] == 'adaptive'
        finer = 1. if direct or high_spin or scale >= .8 else .8
        guess = refine_guess(solution, resize(pb, scale), resize(pb, finer))
        _, _, reasons = attempt('direct' if direct else 'repair', finer, guess, direct=direct)
    name = attempts[-1]['mesh']
    directory = out / name
    report = dict(task=task, version=VERSION, max_iter=max_iter, predict_shift=predict_shift,
                  accepted=not reasons, selected=name if not reasons else None,
                  trajectory=str(directory / task / 'dense.npz') if not reasons else None,
                  solve_s=sum(a['solve_s'] for a in attempts),
                  total_s=perf_counter() - start, attempts=attempts)
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'pipeline.json.tmp'
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(folder / 'pipeline.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or suite')
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto_shooting/auto'))
    parser.add_argument('--max-iter', type=int, default=700)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--predict-shift', action='store_true',
                        help='Experiment with predicting repeated SQP Hessian shifts')
    args = parser.parse_args()
    if args.task == 'suite':
        failed = []
        for task in suite_tasks():
            folder = args.out / task
            folder.mkdir(parents=True, exist_ok=True)
            summary = folder / 'pipeline.json'
            cached = json.loads(summary.read_text()) if summary.exists() else {}
            if (cached.get('version') != VERSION or cached.get('max_iter') != args.max_iter
                    or cached.get('predict_shift') != args.predict_shift):
                cmd = [sys.executable, '-u', '-m', 'anyto_shooting.pipeline', task, '--out', str(args.out),
                       '--max-iter', str(args.max_iter), '--verbose']
                if args.predict_shift:
                    cmd.append('--predict-shift')
                old_timestamp = summary.stat().st_mtime_ns if summary.exists() else None
                with (folder / 'run.log').open('w') as log:
                    proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
                if proc.returncode != 0 and (not summary.exists() or
                                             summary.stat().st_mtime_ns == old_timestamp or
                                             json.loads(summary.read_text()).get('accepted')):
                    print(task, 'error', flush=True)
                    failed.append(task)
                    continue
            report = json.loads(summary.read_text()) if summary.exists() else {}
            print(task, report.get('selected') or 'review', report.get('solve_s'), flush=True)
            if not report.get('accepted'):
                failed.append(task)
        raise SystemExit(bool(failed))
    info = pipeline(**vars(args))
    print(json.dumps(info, indent=2))
    raise SystemExit(0 if info['accepted'] else 1)
