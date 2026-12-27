"""Run one original multi-stage trajectory and record each NLP for comparison."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from anyto import dense_check
from anyto.nlp import NLP
from scripts.compare_anyto import evaluate
from scripts.large_report import MODES, cases, report


def run(task, mode, target, *, compact=False, reuse_factors=False, dual_init=False, polish=False):
    from anyflip import load_robot
    from anyflip.to import tasks
    from anyflip.to.solve import export, initial_guess, solve

    robot, name = task.split('/')
    os.environ['ANYTO_SOLVER'] = mode
    r = load_robot(robot)
    row = next(x for x in r.spec['targets'] if x['id'] == name)
    pb = tasks.make_problem(tasks.parse(row, r), r)
    guess = initial_guess(pb)
    target.mkdir(parents=True, exist_ok=True)
    # Never let a previous audit certify a newly generated solution.
    (target / 'reference_grid.json').unlink(missing_ok=True)
    if mode == 'ipopt':
        for other in ('sqp', 'admm'):
            (target.parent / other / 'reference_grid.json').unlink(missing_ok=True)
    stages = []
    original = NLP.solve
    construct = NLP.solver
    setup = 0.
    checks = 0.
    solver_options = {}

    def build(nlp, *args, **kw):
        nonlocal setup
        options = dict(args[0] if args else kw.get("opts", {}))
        start = time.monotonic()
        solver = construct(nlp, *args, **kw)
        setup += time.monotonic() - start
        solver_options[id(solver)] = options
        return solver

    def timed(nlp, solver, x0, **kw):
        nonlocal checks
        start = time.monotonic()
        result = original(nlp, solver, x0, **kw)
        seconds = time.monotonic() - start
        verify = time.monotonic()
        st = solver.stats()
        x = np.array(result['x']).ravel()
        objective, violation = evaluate(nlp, x)
        rec = dict(n=nlp.nx, m=len(nlp.lbg), status=st['return_status'], iterations=st['iter_count'],
                   seconds=seconds, objective=objective, violation=violation,
                   **{k: st[k] for k in ('cppad_blocks', 'step_s', 'step_calls', 'explicit_qps', 'inf_du',
                                          'complementarity', 'rejected', 'admm_iters') if k in st})
        rec['solver_options'] = solver_options[id(solver)]
        history = st.get('iterations') or {}
        for field in ('mu', 'inf_pr'):
            values = history.get(field, [])
            if len(values):
                rec[field + '_last'] = float(values[-1])
        initial = {k: v for k, v in kw.items() if v is not None}
        rec['inputs'] = list(initial)
        np.savez(target / f'stage{len(stages)}.npz', x0=x0, x=x, **initial)
        checks += time.monotonic() - verify
        stages.append(rec)
        print('NLP', json.dumps(rec), flush=True)
        return result

    options = {'ipopt.mumps_mem_percent': 100}
    if polish and mode != 'ipopt':
        options['sqp.polish'] = True
    if dual_init and mode != 'ipopt':
        options['sqp.constr_mult_init_max'] = 1000.
    if compact and mode != 'ipopt':
        options['sqp.compact'] = True
    if reuse_factors and mode == 'sqp':
        options['sqp.reuse_factors'] = True
    start = time.monotonic()
    with patch.object(NLP, 'solver', build), patch.object(NLP, 'solve', timed):
        result = solve(pb, guess, task_id=name, verbose=True, max_iter=5000,
                       ipopt=options)
    elapsed = time.monotonic() - start - checks
    np.savez(target / 'trajectory.npz', **{f'{i}_{k}': v for i, phase in enumerate(result['phases'])
                                          for k, v in phase.items() if v is not None})
    audit = dense_check(r, export(pb, result, fps=250))
    record = dict(task=task, backend=mode, dual_init=dual_init and mode != 'ipopt',
                  polish=polish and mode != 'ipopt', compact=compact and mode != 'ipopt',
                  reuse_factors=reuse_factors and mode == 'sqp', ok=result['ok'], status=result['status'],
                  objective=result['objective'], stages=stages, solve_s=sum(s['seconds'] for s in stages),
                  end_to_end_s=elapsed, setup_s=setup, checks_s=checks,
                  cpus=sorted(os.sched_getaffinity(0)), library=os.getenv('ANYTO_OCP_LIB'), jit=os.getenv('ANYTO_JIT', '1'),
                  audit={k: float(audit[k]) for k in ('base_resid_mg', 'tau_ratio_max', 'motor_env_max')})
    print('Result', json.dumps(record), flush=True)
    temp = target / 'result.json.tmp'
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(target / 'result.json')
    return result['ok']


def batch(args):
    """Isolate caches and failures by process. Never drop a failed backend."""
    jobs = cases(args.out/'anyflip_to_tasks.csv', args.min_seconds) if args.task == 'suite' else [(args.task, 0)]
    modes = MODES if args.mode == 'all' else (args.mode,)
    failed = []
    for task, _ in jobs:
        for mode in modes:
            target = args.out/task/mode
            if (target/'result.json').exists():
                if not json.loads((target/'result.json').read_text())['ok']:
                    failed.append((task, mode))
                continue
            target.mkdir(parents=True, exist_ok=True)
            print(task, mode, flush=True)
            cmd = [sys.executable, '-u', '-X', 'faulthandler', '-m', 'scripts.bench_large',
                   task, mode, '--out', str(args.out)]
            if args.polish:
                cmd.append('--polish')
            if args.dual_init:
                cmd.append('--dual-init')
            if args.compact:
                cmd.append('--compact')
            if args.reuse_factors:
                cmd.append('--reuse-factors')
            with (target/'run.log').open('w') as stream:
                code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
            (target/'exit').write_text(str(code))
            if code:
                failed.append((task, mode))
        if args.task == 'suite':
            report(args.out, args.min_seconds)
    if failed:
        raise SystemExit(f'Failed jobs {failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or suite')
    parser.add_argument('mode', choices=(*MODES, 'all'), nargs='?', default='all')
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto/large'))
    parser.add_argument('--reuse-factors', action='store_true', help='Reuse HPIPM factors for right-hand side changes')
    parser.add_argument('--polish', action='store_true', help='Try a final centered correction')
    parser.add_argument('--dual-init', action='store_true', help='Initialize constraint multipliers by least squares')
    parser.add_argument('--compact', action='store_true', help='Use compact elimination for native solvers')
    parser.add_argument('--min-seconds', type=float, default=120.)
    args = parser.parse_args()
    if args.task != 'suite' and (args.task.count('/') != 1 or not all(
            k.replace('_', '').replace('-', '').isalnum() for k in args.task.split('/'))):
        parser.error('Expected robot/id')
    if args.task == 'suite' or args.mode == 'all':
        batch(args)
    elif not run(args.task, args.mode, args.out / args.task / args.mode,
                 compact=args.compact, reuse_factors=args.reuse_factors, dual_init=args.dual_init,
                 polish=args.polish):
        raise SystemExit(1)
