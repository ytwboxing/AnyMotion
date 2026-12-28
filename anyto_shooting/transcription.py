"""Multiple shooting with separate state and control samples at every half interval."""
from functools import partial
from time import perf_counter

import numpy as np

from anyto.nlp import NLP
from anyto.unified import compiler
from . import flow
from .condense import Condensation


class ShootingNLP(NLP):
    """Use native SQP/HPIPM for every grid, including adaptive retries."""

    def __init__(self, record, condense):
        super().__init__()
        self.record = record
        self.internal = {}
        self.condensed = Condensation(self) if condense else None

    def solver(self, opts):
        start = perf_counter()
        solver = super().solver(opts, backend=self.condensed.build if self.condensed else 'hpipm')
        self.setup_s = perf_counter() - start
        return solver

    def solve(self, solver, x0, **warm_start):
        start = perf_counter()
        solve = self.condensed.solve if self.condensed else super().solve
        result = solve(solver, x0, **warm_start)
        elapsed = perf_counter() - start
        if self.record is not None:
            x, g = (np.asarray(result[key]).ravel() for key in ('x', 'g'))
            violation = max(0., np.max(self.lbg - g), np.max(g - self.ubg),
                            np.max(np.concatenate(self.lbx) - x), np.max(x - np.concatenate(self.ubx)))
            stats = solver.stats()
            info = dict(n=self.nx, m=len(g), nx=solver.stages.size, ng=solver.fn[1].numel_out(0),
                        seconds=elapsed, setup_s=self.setup_s,
                        status=stats['return_status'], iterations=stats['iter_count'],
                        step_s=stats['step_s'], rejected=stats['rejected'],
                        violation=float(violation), objective=float(result['f']),
                        mu_last=stats['iterations']['mu'][-1],
                        inf_pr_last=stats['iterations']['inf_pr'][-1])
            self.record(x0, x, info)
        self.setup_s = 0.
        return result


def compile_motion(spec, *, record=None, group_steps=False, condense=False, **grid):
    model = compiler.compile_motion(spec, discretization=flow,
                                    nlp_factory=partial(ShootingNLP, record, condense), **grid)
    if group_steps or condense:
        # Keep the two explicit transitions but factor their QP rows together.
        return model
    # Split the node sets kept separate by the physical cost/constraint API.
    # Each odd node is a full shooting state with its own control.
    stages = model.nlp.stages
    stages *= 2
    for phase in model.phases:
        for fields in phase['bodies'].values():
            for key in ('Qm', 'Vms', 'Ams', 'Um'):
                if key in fields:
                    stages[fields[key]] -= 1
        for fields in phase['contacts'].values():
            stages[fields['Fm']] -= 1
    return model


def solve_motion(spec, guess, *, record=None, group_steps=False, condense=False, **options):
    build = partial(compile_motion, record=record, group_steps=group_steps, condense=condense)
    return compiler.solve_motion(build(spec), guess, recompile=build, **options)
