"""Explicit rate-controlled steps. State and new setpoint are the only inputs."""
import casadi as ca
import numpy as np

from anyto.math import integrate_batch


def step(q, v, a, command, dt, integrate, *, floating_base):
    """Advance (q, v, a) with a constant acceleration rate over one sample.

    The command is the new acceleration setpoint. The updated acceleration
    state aliases the command, so no separate copy equality is needed.
    """
    delta = command - a
    end_v = v + dt * (a + 0.5 * delta)
    displacement = dt * (v + dt * (0.5 * a + delta / 6))
    if floating_base:
        rotation = displacement[3:6] + dt**2 / 12 * ca.cross(v[3:6], end_v[3:6])
        displacement = ca.vertcat(displacement[:3], rotation, displacement[6:])
    return integrate(q, displacement), end_v, command


def connect(nlp, body, sym, fields, duration, weights, spin):
    """Bind two consecutive MPC steps per pair of original reporting knots."""
    sub = sym['sub']
    robot = body.robot
    free = getattr(robot.tree, 'has_free_base', robot.nq == robot.nv + 1 and robot.nv >= 6)

    def gap(q, v, a, command, t, next_q, next_v, w):
        pred_q, pred_v, _ = step(
            sub['Eq_op'](q), sub['Ev_op'](v * body.sv),
            sub['Ev_op'](a * body.sa), sub['Ev_op'](command * body.sa),
            t * w, sym['integ'], floating_base=free)
        return [(next_v - pred_v[sub['vk']] / body.sv, 0., 0.),
                (next_q - pred_q[sub['qk']], 0., 0.)]

    q, v, a = (fields[key] for key in ('Q', 'Vs', 'As'))
    odd_q, odd_v, odd_a = (fields[key] for key in ('Qm', 'Vms', 'Ams'))
    dt = [weights[None] * 0.5]
    # Row order matches the two components returned by gap.
    nlp.internal[sum(not block[4] for block in nlp.blocks)] = np.vstack([odd_v, odd_q])
    nlp.subject_to(gap, [q[:, :-1], v[:, :-1], a[:, :-1], odd_a, duration, odd_q, odd_v], params=dt)
    nlp.subject_to(gap, [odd_q, odd_v, odd_a, a[:, 1:], duration, q[:, 1:], v[:, 1:]], params=dt)
    if spin is None:
        return

    def angle(q, v, qm, vm, qn, vn, z, zn, t, w, axis):
        def rate(qi, vi):
            omega = sym['omega_world'](sub['Eq_op'](qi), sub['Ev_op'](vi * body.sv))
            return ca.dot(axis, omega)

        integral = t * w / 6 * (rate(q, v) + 4 * rate(qm, vm) + rate(qn, vn))
        return [(zn - z - integral, 0., 0.)]

    z = fields['W']
    nlp.subject_to(angle, [q[:, :-1], v[:, :-1], odd_q, odd_v, q[:, 1:], v[:, 1:],
                           z[:, :-1], z[:, 1:], duration],
                   params=[weights[None], np.asarray(spin.axis, float)])


def sample(q, v, a, first, second, h, fraction, integrate, *, floating_base):
    """Forward simulation to an interior check time. No right state input."""
    if isinstance(q, np.ndarray):
        values = batch(q.T, v.T, a.T, first.T, second.T, h, fraction, floating_base=floating_base)
        return tuple(value.T for value in values)

    def advance(q, v, a, target, ratio):
        return step(q, v, a, a + ratio * (target - a), h * ratio / 2,
                    integrate, floating_base=floating_base)

    q, v, a = advance(q, v, a, first, ca.fmin(2 * fraction, 1))
    return advance(q, v, a, second, ca.fmax(2 * fraction - 1, 0))


def batch(q, v, a, first, second, h, fraction, *, floating_base=None):
    """Numeric twin for adaptive path checks and dense playback."""
    dt = np.asarray(h).reshape(-1, 1) / 2
    f = np.asarray(fraction).reshape(-1, 1) * 2
    for target, ratio in ((first, np.minimum(f, 1)), (second, np.maximum(f - 1, 0))):
        delta = ratio * (target - a)
        duration = dt * ratio
        dq = duration * (v + duration * (0.5 * a + delta / 6))
        end_v = v + duration * (a + 0.5 * delta)
        q = integrate_batch(q, dq, v, end_v, duration**2, floating_base)
        v, a = end_v, a + delta
    return q, v, a


def force(start, first, second, f):
    """Integrate the two force-rate commands, in their own control periods."""
    minimum, maximum = (ca.fmin, ca.fmax) if isinstance(f, (ca.SX, ca.MX)) else (np.minimum, np.maximum)
    return start + minimum(2 * f, 1) * (first - start) + maximum(2 * f - 1, 0) * (second - first)


def sample_force(arr, mid, k, f):
    return force(arr[:, k], mid[:, k], arr[:, k + 1], f)


def jerk_energy(a, first, second, h):
    return 2 * (ca.sumsqr(first - a) + ca.sumsqr(second - first)) / h
