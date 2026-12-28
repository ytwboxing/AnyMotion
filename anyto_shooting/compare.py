"""Audit a new solution on both transcriptions, without any optimization."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from anyflip.to.solve import export
from anyto import dense_check
from scripts.audit_large import replay, transfer
from scripts.compare_anyto import evaluate
from scripts.large_report import selected_stage
from . import compile_motion, flow
from .run import problem, suite_tasks
from .mesh import align, resize


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def distances(a, b, iq):
    """Compare corresponding phase nodes. Time drift is reported separately."""
    qa, qb = (np.concatenate([p['Q'] for p in phases], axis=1) for phases in (a, b))
    ra, rb = qa[3:7], qb[3:7]
    cosine = np.sum(ra * rb, axis=0) / (np.linalg.norm(ra, axis=0) * np.linalg.norm(rb, axis=0))
    angle = 2 * np.arccos(np.clip(np.abs(cosine), 0., 1.))
    row = dict(root_rmse_m=rms(np.linalg.norm(qa[:3] - qb[:3], axis=0)),
               rotation_rmse_deg=rms(np.rad2deg(angle)),
               joint_rmse_deg=rms(np.rad2deg(qa[iq] - qb[iq])))
    for key in ('T', 'Q', 'V', 'A', 'Am', 'L', 'Lm'):
        row['d' + key] = float(max(np.max(np.abs(p[key] - q[key])) for p, q in zip(a, b)))
    return row


def load(path):
    return json.loads(path.read_text())


def compare(task, reference, results):
    src = reference / task / 'ipopt'
    dst = results / task
    old = load(src / 'result.json')
    new = load(dst / 'result.json')
    previous = reference / task / 'sqp/result.json'
    row = dict(task=task, status=new['status'], ok=new['ok'], ipopt_s=old['solve_s'],
               shooting_s=new['solve_s'], ipopt_total_s=old['end_to_end_s'],
               shooting_total_s=new['end_to_end_s'], ipopt_cost=old['objective'],
               shooting_cost=new['objective'], iterations=sum(s['iterations'] for s in new['stages']),
               qp_s=sum(s['step_s'] for s in new['stages']))
    from .report import screen
    ipopt_audit = src / 'reference_grid.json'
    if old['ok'] and ipopt_audit.exists():
        stage = old['stages'][selected_stage(old)]
        row['ipopt_screen'] = screen(dict(load(ipopt_audit), ok=True, violation=stage['violation']))
    if previous.exists():
        prev = load(previous)
        row.update(previous_s=prev['solve_s'], previous_ok=prev['ok'])
        audit_path = previous.with_name('reference_grid.json')
        if not prev['ok']:
            row['previous_screen'] = 'failed'
        elif audit_path.exists():
            stage = prev['stages'][selected_stage(prev)]
            row['previous_screen'] = screen(dict(load(audit_path), ok=True, violation=stage['violation']))
    if not new['ok']:
        return row
    pb = problem(task)
    ref = replay(pb, src, old)
    mesh = resize(pb, new.get('grid_scale', 1.))
    trial = replay(mesh, dst, new, build_motion=compile_motion)
    trajectory = trial[3] if mesh is pb else align(trial[3], mesh, pb)
    idx = selected_stage(new)
    row.update(speedup=old['solve_s'] / new['solve_s'], violation=new['stages'][idx]['violation'],
               **distances(ref[3], trajectory, pb.robot.iq))
    if mesh is not pb:
        row['same_inputs'] = False
    else:
        # Check the non-derived part of the raw initial guess. Odd q,v and
        # associated torques are simulated, and differ between integrators.
        with np.load(src / 'stage0.npz') as a, np.load(dst / 'stage0.npz') as b:
            from anyflip.to.unified import problem_to_motion_spec
            from dataclasses import replace
            spec = problem_to_motion_spec(pb, task_id=task.split('/')[1])
            first = compile_motion(replace(spec, cost=replace(spec.cost, int_nodes=()),
                                           phases=tuple(replace(p, int_nodes=()) for p in spec.phases)))
            if new.get('direct') or new.get('path_grid'):
                first = trial[0]
            mask = np.ones(first.nlp.nx, dtype=bool)
            for phase in first.phases:
                for body in phase['bodies'].values():
                    for key in ('Qm', 'Vms', 'Um'):
                        if key in body:
                            mask[body[key]] = False
            row['same_inputs'] = (not new.get('path_grid') and a['x0'].shape == b['x0'].shape == mask.shape
                                  and np.array_equal(a['x0'][mask], b['x0'][mask]))
        # Both objectives in the *same* original model. Cross-grid gaps are
        # expected when the time integration rules differ.
        original = ref[0].nlp
        f0, v0 = evaluate(original, transfer(ref, ref[0]))
        f, v = evaluate(original, transfer(trial, ref[0]))
        row.update(grid_cost=f, grid_delta=f - f0, grid_violation=v, ipopt_violation=v0)
    for prefix, data, sampling in [('ipopt_', ref, {}), ('', trial, dict(sample=flow.batch, force=flow.sample_force))]:
        dense = export(pb if prefix else mesh, dict(phases=data[3]), fps=250, **sampling)
        if not prefix:
            with np.load(dst / 'dense.npz') as archive:
                for key in ('root_position', 'root_quaternion_wxyz', 'joint_position',
                            'joint_torque_ff', 'contact_force', 'time_s'):
                    np.testing.assert_allclose(dense[key], archive[key], rtol=1e-9, atol=1e-9)
        force = dense['contact_force'].reshape(len(dense['time_s']), -1, 3)
        cone = np.linalg.norm(force[..., :2], axis=2) - pb.robot.mu * force[..., 2]
        audit = dict(peak_force_n=float(np.linalg.norm(force, axis=2).max()),
                     cone_excess_n=float(np.maximum(0., cone).max()),
                     min_normal_n=float(force[..., 2].min()), **dense_check(pb.robot, dense))
        row.update({prefix + key: value for key, value in audit.items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', help='robot/id or suite')
    parser.add_argument('--reference', type=Path, default=Path('outputs/anyto/large'))
    parser.add_argument('--results', type=Path)
    parser.add_argument('--pipeline', action='store_true', help='Use selected automatic trajectories and total solve times')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if args.results is None:
        args.results = Path('outputs/anyto_shooting') / ('auto' if args.pipeline else 'results')
    tasks = suite_tasks() if args.task == 'suite' else [args.task]
    rows = []
    for task in tasks:
        if args.pipeline:
            report = load(args.results / task / 'pipeline.json')
            selected = report['selected'] or report['attempts'][-1]['mesh']
            row = compare(task, args.reference, args.results / selected)
            row.update(shooting_s=report['solve_s'], shooting_total_s=report['total_s'],
                       selected=report['selected'] or 'review', ok=report['accepted'])
            attempts = {a['mesh']: a for a in report['attempts']}
            first = report['attempts'][0]
            row.update(attempts=len(attempts), iterations=0, qp_s=0.)
            for mesh, attempt in attempts.items():
                stage_data = load(args.results / mesh / task / 'result.json')['stages']
                seconds = sum(s['seconds'] for s in stage_data)
                np.testing.assert_allclose(seconds, attempt['solve_s'])
                row[mesh + '_solve_s'] = seconds
                row['iterations'] += sum(s['iterations'] for s in stage_data)
                row['qp_s'] += sum(s['step_s'] for s in stage_data)
            np.testing.assert_allclose(sum(a['solve_s'] for a in attempts.values()), report['solve_s'])
            row['first_issues'] = ', '.join(first['issues'])
            row['remaining_issues'] = ', '.join(attempts[selected]['issues'])
            if report['accepted']:
                row['speedup'] = row['ipopt_s'] / row['shooting_s']
            else:
                row.pop('speedup', None)
        else:
            row = compare(task, args.reference, args.results)
        if row['ok'] and row.get('previous_s'):
            row['previous_speedup'] = row['previous_s'] / row['shooting_s']
        print(row, flush=True)
        rows.append(row)
    if args.csv:
        from .report import assess
        for row in rows:
            row["assessment"] = assess(row)
        with args.csv.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                    lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
