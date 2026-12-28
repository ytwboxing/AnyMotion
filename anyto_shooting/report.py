"""Summarize saved comparisons, keeping failed and physically suspect runs visible."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import median

from .run import suite_tasks


def screen(row):
    """A reporting convention only. These cutoffs never enter the optimizer."""
    if row.get('selected') == 'review':
        return 'review'
    if str(row['ok']) != 'True':
        return 'failed'
    required = ('violation', 'tau_ratio_max', 'vel_ratio_max', 'motor_env_max',
                'base_resid_mg', 'min_normal_n', 'cone_excess_n')
    if not all(isfinite(float(row[k])) for k in required):
        return 'nonfinite'
    if float(row['violation']) > 1e-5:
        return 'infeasible'
    if any(float(row[k]) > 1 for k in ('tau_ratio_max', 'vel_ratio_max', 'motor_env_max')):
        return 'actuator'
    if (float(row['base_resid_mg']) > .10 or float(row['min_normal_n']) < -1.
            or float(row['cone_excess_n']) > 1.):
        return 'dynamics'
    if any(float(row.get(k) or 0.) < -.01 for k in ('clear_margin_m', 'selfcol_margin')):
        return 'clearance'
    return 'pass'


def assess(row):
    gate = screen(row)
    if gate != 'pass':
        return gate
    if (float(row['root_rmse_m']) > .05 or float(row['joint_rmse_deg']) > 10
            or float(row['rotation_rmse_deg']) > 10):
        return 'different-motion'
    return 'close'


def summarize(rows):
    def total(data, key):
        return sum(float(r[key]) for r in data)

    good = [r for r in rows if r['ok'] == 'True']
    close = [r for r in rows if r['assessment'] == 'close']
    label = 'accepted' if rows and 'selected' in rows[0] else 'solved'
    print(f"{len(rows)} runs, {len(good)} {label}, {len(close)} close")
    if rows:
        print(f"All attempts including failures    {total(rows, 'shooting_s'):.2f} s")
    for source, prefix in [('IPOPT', 'ipopt'), ('SQP', 'previous')]:
        key = prefix + '_s'
        shared = [r for r in good if r.get(prefix + '_screen') == 'pass' and screen(r) == 'pass']
        for title, group in [(label, good), ('both pass screening', shared), ('close', close)]:
            if not group or not all(row.get(key) for row in group):
                continue
            ratio = total(group, key) / total(group, 'shooting_s')
            speed = [float(r[key]) / float(r['shooting_s']) for r in group]
            print(f"{title} vs {source}    pooled {ratio:.2f}x    median {median(speed):.2f}x    "
                  f"faster {sum(s > 1. for s in speed)}/{len(group)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='+', help='One or more comparison CSVs')
    args = parser.parse_args()
    for path in args.csv:
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if 'selected' in row:
                row['ok'] = str(row['selected'] != 'review')
            row['assessment'] = assess(row)
        print(path)
        print(f"{len(set(suite_tasks()) - {r['task'] for r in rows})} missing from the large suite")
        summarize(rows)


if __name__ == '__main__':
    main()
