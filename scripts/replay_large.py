"""Isolate solver differences by replaying only IPOPT's selected NLP and inputs."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from anyflip import load_robot
from anyflip.to import tasks
from anyflip.to.unified import unpack_to_anyflip
from anyto.collocation import default_ipopt_opts
from anyto.unified.compiler import unpack_motion
from scripts.audit_large import replay
from scripts.compare_anyto import evaluate
from scripts.large_report import cases, selected_stage


def run(folder, mode):
    source = folder/'ipopt'
    baseline = json.loads((source/'result.json').read_text())
    robot, name = baseline['task'].split('/')
    r = load_robot(robot)
    row = next(x for x in r.spec['targets'] if x['id'] == name)
    pb = tasks.make_problem(tasks.parse(row, r), r)
    settings = {}
    model, reference, _, phases = replay(pb, source, baseline, settings)
    i = selected_stage(baseline)
    stage = baseline['stages'][i]
    with np.load(source/f'stage{i}.npz') as data:
        x0 = data['x0']
        if not set(settings['dual_inputs']).issubset(data.files):
            return dict(status='Missing_Initial_Dual', stage=i)
        warm = {k: data[k] for k in settings['dual_inputs']}
    opts = default_ipopt_opts(max_iter=settings['max_iter'], tol=settings['tol'],
                              verbose=True, extra=settings['ipopt'])
    solver = model.nlp.solver(stage.get('solver_options', opts), backend=mode)
    start = time.monotonic()
    res = model.nlp.solve(solver, x0, **warm)
    elapsed = time.monotonic() - start
    x = np.asarray(res['x']).ravel()
    f, violation = evaluate(model.nlp, x)
    st = solver.stats()
    out = unpack_to_anyflip(pb, unpack_motion(model, x))
    target = folder/'replay'
    np.savez(target/f'{mode}.npz', x=x, x0=x0, **warm)
    return dict(status=st['return_status'], stage=i, iterations=st['iter_count'],
                solve_s=elapsed, reference_s=stage['seconds'], reference_status=stage['status'],
                warm=bool(warm), reference_objective=stage['objective'], objective=f,
                violation=violation, reference_violation=stage['violation'],
                dx=float(np.max(np.abs(x-reference))), df=f-stage['objective'],
                dQ=float(max(np.max(np.abs(a['Q']-b['Q'])) for a, b in zip(out, phases))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='AnyFlip robot/id or suite')
    parser.add_argument('--min-seconds', type=float, default=120.)
    parser.add_argument('backend', choices=('sqp', 'admm'))
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto/large'))
    args = parser.parse_args()
    if args.task == 'suite':
        for task, _ in cases(args.out/'anyflip_to_tasks.csv', args.min_seconds):
            directory = args.out/task
            dest = directory/'replay'
            if not (directory/'ipopt/result.json').exists() or (dest/f'{args.backend}.json').exists():
                continue
            dest.mkdir(exist_ok=True)
            with (dest/f'{args.backend}.log').open('w') as stream:
                subprocess.run([sys.executable, '-m', 'scripts.replay_large', task, args.backend,
                                '--out', str(args.out)], stdout=stream, stderr=subprocess.STDOUT, check=True)
        sys.exit(0)
    path = args.out/args.task
    (path/'replay').mkdir(parents=True, exist_ok=True)
    data = run(path, args.backend)
    print(json.dumps(data))
    tmp = path/'replay'/f'{args.backend}.json.tmp'
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(tmp.with_suffix(''))
