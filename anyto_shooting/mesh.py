"""AnyFlip grid selection, preserving phase boundaries and time bounds."""
from dataclasses import replace
from math import ceil, pi


def resize(pb, scale):
    if not 0 < scale <= 1:
        raise ValueError('grid scale must be in (0, 1]')
    if scale == 1:
        return pb
    phases = []
    for phase in pb.phases:
        # Keep at least eight intervals per full revolution in flight.
        minimum = 5 if phase.contact else max(6, ceil(4 * abs(pb.theta) / pi))
        n = min(phase.n, max(minimum, round(phase.n * scale)))
        phases.append(replace(phase, n=n))
    return replace(pb, phases=phases)


def align(phases, source, reference):
    """Evaluate shooting at the original phase fractions, including odd controls."""
    import numpy as np
    from anyflip.to.problem import phase_weights
    from . import flow

    airborne = any(not p.contact for p in reference.phases)
    out = []
    for i, (ph, original, resized) in enumerate(zip(phases, reference.phases, source.phases)):
        def edges(phase):
            weights = phase_weights(phase, airborne, i, len(phases))
            return np.r_[0., np.cumsum(weights)]

        grid = edges(resized)
        knots = edges(original)
        times = np.r_[knots, (knots[:-1] + knots[1:]) / 2]
        k = np.clip(np.searchsorted(grid, times, side='right') - 1, 0, resized.n - 1)
        width = np.diff(grid)[k]
        f = np.clip((times - grid[k]) / width, 0., 1.)
        q, v, a = flow.batch(ph['Q'][:, k].T, ph['V'][:, k].T, ph['A'][:, k].T,
                             ph['Am'][:, k].T, ph['A'][:, k + 1].T, width * ph['T'], f)
        force = flow.sample_force(ph['L'], ph['Lm'], k, f)
        n = len(knots)
        out.append(dict(T=ph['T'], Q=q[:n].T, V=v[:n].T, A=a[:n].T, Am=a[n:].T,
                        L=force[:, :n], Lm=force[:, n:]))
    return out


def refine_guess(solution, source, target):
    """Prolongate a shooting solution, including impulses and accumulated spin."""
    import numpy as np
    from anyflip.to.problem import phase_weights
    from anyflip.to.unified import unpack_to_anyflip

    aligned = align(unpack_to_anyflip(source, solution), source, target)
    airborne = any(not phase.contact for phase in source.phases)
    guess = []
    for i, (old, new) in enumerate(zip(solution, aligned)):
        body = {key: new[key] for key in ('Q', 'V', 'A', 'Am')}
        old_body = old['bodies']['robot']
        if 'W' in old_body:
            def edges(pb):
                return np.r_[0., np.cumsum(phase_weights(pb.phases[i], airborne, i, len(pb.phases)))]

            body['W'] = np.interp(edges(target), edges(source), old_body['W'])
        contacts = {}
        for name, contact in old['contacts'].items():
            phase, robot = target.phases[i], target.robot
            points = []
            for e in phase.contact:
                sl = robot.fslice[e]
                points.extend([sl.start] if e in phase.pt_only else range(sl.start, sl.stop))
            channels = [3 * j + d for j in points for d in range(3)]
            contacts[name] = dict(F=new['L'][channels], Fm=new['Lm'][channels], P_imp=contact['P_imp'])
        guess.append(dict(T=new['T'], bodies={'robot': body}, contacts=contacts))
    return guess
