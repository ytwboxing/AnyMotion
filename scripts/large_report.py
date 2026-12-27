"""Compare and audit the multi-stage runs collected by scripts.bench_large."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODES = ('ipopt', 'sqp', 'admm')


def cases(filename, minimum=120.):
    with filename.open(newline='') as stream:
        data = sorted(csv.DictReader(stream), key=lambda x: -float(x['solve_s']))
    for row in data:
        if float(row['solve_s']) >= minimum:
            yield row['robot'] + '/' + row['id'], float(row['solve_s'])


def selected_stage(run):
    """The adaptive solver may keep a previous stage after a rejected retry."""
    for index, step in reversed(list(enumerate(run['stages']))):
        if (step['status'] == run['status'] and
                np.isclose(step['objective'], run['objective'], atol=1e-8, rtol=1e-10)):
            return index
    return None


def check_pair(folder, name, ref, trial):
    """Compare all phases, including mid-interval acceleration and force."""
    with np.load(folder/'ipopt/stage0.npz') as a, np.load(folder/name/'stage0.npz') as b:
        same_guess = np.array_equal(a['x0'], b['x0'])
        first_dx = float(np.max(np.abs(a['x'] - b['x']))) if same_guess else None
    with np.load(folder/'ipopt/trajectory.npz') as a, np.load(folder/name/'trajectory.npz') as b:
        if set(a.files) != set(b.files) or not a.files:
            return dict(comparison='different-layout')
        diffs = {}
        for key in a.files:
            if a[key].shape != b[key].shape:
                return dict(comparison='different-layout')
            kind = key.split('_', 1)[1]
            value = float(np.max(np.abs(a[key] - b[key]), initial=0.))
            if not np.isfinite(value):
                return dict(comparison='nonfinite')
            diffs[kind] = max(diffs.get(kind, 0.), value)
    obj = abs(ref['objective'] - trial['objective'])
    exact = (same_guess and obj <= 1e-5 and max(diffs.values()) <= 2e-4 and diffs['Q'] <= 1e-5)
    i, j = selected_stage(ref), selected_stage(trial)
    if i is None or j is None:
        return dict(comparison='unidentified-stage')
    ref_step, trial_step = ref['stages'][i], trial['stages'][j]
    same_dims = all(ref_step[k] == trial_step[k] for k in ('n', 'm'))
    pairing = 'matched' if exact else 'different-solution'
    if not same_dims:
        pairing = 'different-grid-size'
    if not same_guess:
        pairing = 'different-start'
    if max(ref_step['violation'], trial_step['violation']) > 1e-6:
        pairing = 'constraint-violation'
    return dict(comparison=pairing, objective_delta=obj, **{'d'+k: v for k, v in diffs.items()},
                same_start=same_guess, initial_stage_dx=first_dx,
                initial_stage_df=abs(ref['stages'][0]['objective'] - trial['stages'][0]['objective']),
                end_to_end_ratio=ref['end_to_end_s']/trial['end_to_end_s'],
                ratio=ref['solve_s']/trial['solve_s'])


def collect(root, minimum=120.):
    for task, historical in cases(root/'anyflip_to_tasks.csv', minimum):
        folder = root/task
        runs = {}
        for mode in MODES:
            f = folder/mode
            row = dict(task=task, published_seconds=historical, backend=mode)
            if not (f/'result.json').exists():
                state = 'error' if (f/'exit').exists() else 'started' if (f/'start').exists() else 'pending'
                yield dict(**row, status=state)
                continue
            r = json.loads((f/'result.json').read_text())
            if (f/'reference_grid.json').exists():
                r['grid'] = json.loads((f/'reference_grid.json').read_text())
            runs[mode] = r
            steps = r['stages']
            index = selected_stage(r)
            chosen = steps[index] if index is not None else {}
            cpus = r.get('cpus', [])
            if not cpus and (f/'machine').exists():
                cpus = (f/'machine').read_text().split()[0].split(',')
            row.update(status=r['status'], ok=r['ok'], seconds=r['solve_s'], objective=r['objective'],
                       end_to_end_s=r['end_to_end_s'], passes=len(steps), iters=sum(s['iterations'] for s in steps),
                       selected_stage=index, violation=chosen.get('violation'), nx=chosen.get('n'),
                       ng=chosen.get('m'), cpus=' '.join(map(str, cpus)), **r['audit'],
                       initial_status=steps[0]['status'], initial_seconds=steps[0]['seconds'],
                       initial_violation=steps[0]['violation'], initial_objective=steps[0]['objective'])
            row.update(r.get('grid', {}))
            if mode != 'ipopt':
                for key in ('step_calls', 'step_s', 'admm_iters', 'rejected'):
                    row[key] = sum(s.get(key, 0) for s in steps)
                for key in ('inf_du', 'complementarity'):
                    row[key] = chosen.get(key)
            if mode != 'ipopt' and r['ok'] and runs.get('ipopt', {}).get('ok'):
                row.update(check_pair(folder, mode, runs['ipopt'], r))
                if 'grid' not in r or 'grid' not in runs['ipopt']:
                    if row['comparison'] == 'matched':
                        row['comparison'] = 'pending-audit'
                else:
                    baseline = runs['ipopt']['grid']
                    row['grid_df'] = r['grid']['on_ipopt_objective'] - baseline['on_ipopt_objective']
                    if row['comparison'] == 'matched' and (
                            abs(row['grid_df']) > 1e-5 or r['grid']['on_ipopt_dx'] > 2e-4 or
                            max(baseline['on_ipopt_violation'], r['grid']['on_ipopt_violation']) > 1e-6):
                        row['comparison'] = 'different-on-ipopt-grid'
            yield row


def collect_replays(root, minimum):
    for task, _ in cases(root/'anyflip_to_tasks.csv', minimum):
        for backend in ('sqp', 'admm'):
            directory = root/task/'replay'
            path = directory/f'{backend}.json'
            row = dict(task=task, backend=backend)
            if not path.is_file():
                row['status'] = 'error' if path.with_suffix('.fail').exists() else 'pending'
            else:
                row.update(json.loads(path.read_text()))
            if row['status'] == 'Missing_Initial_Dual':
                # Accept a separately repeated baseline only if both selected
                # stage inputs and outputs are bit-identical to the original.
                repeat = root/'recovery'/task
                saved = repeat/'replay'/path.name
                if saved.exists():
                    alt = json.loads(saved.read_text())
                    i = row['stage']
                    if i == alt['stage'] and 'dx' in alt:
                        original = root/task/'ipopt'
                        with np.load(original/f'stage{i}.npz') as a, np.load(repeat/'ipopt'/f'stage{i}.npz') as b:
                            same = all(np.array_equal(a[k], b[k]) for k in ('x0', 'x'))
                        if same:
                            row.update(alt, recovered=True)
                            row['repeated_reference_s'] = alt['reference_s']
                            r = json.loads((original/'result.json').read_text())
                            row['reference_s'] = r['stages'][i]['seconds']
            if 'dx' in row:
                row['ratio'] = row['reference_s']/row['solve_s']
                row['matched'] = (row['status'] in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
                                  and row['dx'] <= 2e-4 and row['dQ'] <= 1e-5 and abs(row['df']) <= 1e-5
                                  and max(row['reference_violation'], row['violation']) <= 1e-6)
            yield row


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(root, minimum):
    rows = list(collect(root, minimum))
    write_csv(root/'summary.csv', rows)
    write_csv(root/'replay.csv', list(collect_replays(root, minimum)))
    for mode in MODES:
        subset = [r for r in rows if r['backend'] == mode]
        good = [r for r in subset if r.get('ok')]
        failed = [r for r in subset if r.get('ok') is False or r['status'] == 'error']
        matched = [r for r in good if r.get('comparison') == 'matched']
        print(mode, 'successful', len(good), 'failed', len(failed), 'total', len(subset),
              'matched', len(matched), 'matched faster', sum(r['ratio'] > 1 for r in matched))
    for row in rows:
        if 'ratio' in row:
            print(row['task'], row['backend'], row['comparison'], round(row['ratio'], 2),
                  'dQ', format(row['dQ'], '.3g'), 'df', format(row['objective_delta'], '.3g'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/anyto/large'))
    parser.add_argument('--min-seconds', type=float, default=120.)
    args = parser.parse_args()
    report(args.out, args.min_seconds)
