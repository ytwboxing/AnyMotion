"""Cross-initialize two archived grids, for diagnostics only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from anyflip.to.solve import export
from anyflip.to.unified import unpack_to_anyflip
from anyto import dense_check
from anyto.collocation import default_ipopt_opts
from anyto.unified import unpack_motion
from scripts.audit_large import replay, transfer
from scripts.compare_anyto import evaluate
from . import compile_motion, flow
from .compare import distances, load
from .run import problem


def verify(task, reference, results, max_iter=300, reverse=False):
    pb = problem(task)
    src = reference / task / 'ipopt'
    dst = results / task
    if load(dst / 'result.json').get('grid_scale', 1.) != 1.:
        raise ValueError('Cross-initialization requires the same phase grid')
    ref = replay(pb, src, load(src / 'result.json'))
    shot = replay(pb, dst, load(dst / 'result.json'), build_motion=compile_motion)
    initial, target = (ref, shot) if reverse else (shot, ref)
    model, ref_x = target[:2]
    x0 = transfer(initial, model)
    f0, v0 = evaluate(model.nlp, x0)
    f_ref, v_ref = evaluate(model.nlp, ref_x)
    extra = {'sqp.reuse_factors': 'yes', 'sqp.mu_init': 1e-4} if reverse else {}
    opts = default_ipopt_opts(max_iter=max_iter, verbose=False, extra=extra)
    solver = model.nlp.solver(opts) if reverse else model.nlp.solver(opts, backend='hpipm')
    start = perf_counter()
    x = np.asarray(model.nlp.solve(solver, x0)['x']).ravel()
    seconds = perf_counter() - start
    f, v = evaluate(model.nlp, x)
    phases = unpack_to_anyflip(pb, unpack_motion(model, x))
    sampling = dict(sample=flow.batch, force=flow.sample_force) if reverse else {}
    trajectory = export(pb, dict(phases=phases), fps=250, **sampling)
    report = dict(task=task, status=solver.stats()['return_status'], seconds=seconds,
                  target='shooting' if reverse else 'original',
                  archived_cost=f_ref, archived_violation=v_ref, initial_cost=f0, initial_violation=v0,
                  cost=f, violation=v, delta_from_start=distances(initial[3], phases, pb.robot.iq),
                  audit=dense_check(pb.robot, trajectory))
    name = 'verify_reverse' if reverse else 'verify'
    np.savez(dst / f'{name}.npz', x0=x0, x=x)
    (dst / f'{name}.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('--reference', type=Path, default=Path('outputs/anyto/large'))
    parser.add_argument('--results', type=Path, default=Path('outputs/anyto_shooting/results'))
    parser.add_argument('--max-iter', type=int, default=300)
    parser.add_argument('--reverse', action='store_true', help='Seed shooting with the IPOPT archive')
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
