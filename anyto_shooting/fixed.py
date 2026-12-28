"""One full AnyTask solve, independent of the adaptive AnyFlip benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np

from anyto.collocation import default_ipopt_opts
from scripts.compare_anyto import check, compare, problem
from . import compile_motion, flow


def run(task, out, reference, max_iter=500, group_steps=False):
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    stages = []
    pb, model, x0 = problem(task, build=lambda spec: compile_motion(
        spec, group_steps=group_steps, record=lambda x0, x, info: stages.append(info)))
    if reference:
        with np.load(reference / task / 'ipopt.npz') as data:
            # State predictions at odd samples and corresponding inverse
            # dynamics depend on the integrator, even with the same raw guess.
            independent = np.ones(x0.size, dtype=bool)
            for phase in model.phases:
                for body in phase['bodies'].values():
                    for key in ('Qm', 'Vms', 'Um'):
                        if key in body:
                            independent[body[key]] = False
            np.testing.assert_array_equal(data['x0'][independent], x0[independent])
    shot = model.nlp
    solver = shot.solver(default_ipopt_opts(max_iter=max_iter, verbose=True))
    x = np.asarray(shot.solve(solver, x0)['x']).ravel()
    np.savez(folder / 'shooting.npz', x=x, x0=x0)
    info = dict(task=task, group_steps=group_steps, **stages[-1])
    info.update(check(task, pb, model, x, folder, sample=flow.batch, force=flow.sample_force))
    if reference:
        ref = json.loads((reference / task / 'ipopt.json').read_text())
        with np.load(reference / task / 'ipopt.npz') as data:
            info['delta'] = compare(model, data['x'], x)
        info['delta']['objective'] = info['objective'] - ref['objective']
        info['speedup'] = ref['solve_s'] / info['seconds']
    (folder / 'shooting.json').write_text(json.dumps(info, indent=2))
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['webster', 'thomas', 'tosscatch'])
    parser.add_argument('--reference', type=Path, help='Directory containing the archived task subdirectories')
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto_shooting/fixed'))
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument("--group-steps", action="store_true")
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] in ('Solve_Succeeded', 'Solved_To_Acceptable_Level') else 1)
