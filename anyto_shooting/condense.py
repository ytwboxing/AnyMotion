"""Eliminate the state between two consecutive control commands exactly."""
import casadi as ca
import numpy as np

from anyto.nlp import NLP
from anyto.structured import NativeSQP


class Condensation:
    """Keep even states and both inputs. Odd state bounds become path constraints."""

    def __init__(self, source):
        self.source = source

    def build(self, opts, x, f, g, grad, jac):
        self.nlp = NLP()
        src, dst = self.source, self.nlp
        blocks = [b for b in src.blocks if not b[4]]
        removed, pivots = [], []
        for i, ids in src.internal.items():
            _, start, stop = src.block_g_slices[i]
            if stop - start != ids.size or np.any(src.lbg[start:stop]) or np.any(src.ubg[start:stop]):
                raise ValueError('Expected a full block of shooting equalities')
            removed.extend(ids.T.ravel())
            pivots.extend(range(start, stop))
        removed = np.array(removed, dtype=int)
        pivots = np.array(pivots, dtype=int)
        keep = np.setdiff1d(np.arange(src.nx), removed)
        self.keep = keep = keep[np.argsort(src.stages[keep], kind='stable')]
        self.rows = rows = np.setdiff1d(np.arange(len(src.lbg)), pivots)
        lo, hi = np.concatenate(src.lbx), np.concatenate(src.ubx)
        self.boxes = boxes = removed[np.isfinite(lo[removed]) | np.isfinite(hi[removed])]
        dst.var(len(keep), lb=lo[keep], ub=hi[keep])
        dst.stages = src.stages[keep]
        dst.lbg = np.r_[src.lbg[rows], lo[boxes]]
        dst.ubg = np.r_[src.ubg[rows], hi[boxes]]
        dst.cppad_blocks = src.cppad_blocks

        y = ca.MX.sym('shoot', len(keep))
        lift = ca.MX.zeros(src.nx, 1)
        lift[keep] = y
        for i, ids in src.internal.items():
            # A gap is x_next - step(x, u). Setting x_next to zero returns -step.
            fn, idx, _, _, _, params = blocks[i]
            arg = ca.reshape(lift[idx.T.ravel()], *idx.shape)
            lift[ids.T.ravel()] = -ca.vec(fn.map(idx.shape[1])(arg, params))
        f, g, grad, jac = ca.substitute([f, g, grad, jac], [x], [lift])
        path = ca.vertcat(g[rows], lift[boxes])
        order = np.r_[keep, removed]
        P = ca.vertcat(ca.DM.eye(len(keep)), -jac[pivots, :][:, keep])[np.argsort(order), :]
        gradient = ca.densify(P.T @ grad)
        J = ca.vertcat(jac[rows, :] @ P, P[boxes, :])

        # The eliminated gap has an identity state Jacobian. Its multiplier
        # cancels the odd-state adjoint and retains the curvature of the flow.
        sigma = ca.MX.sym('sigma')
        lam = ca.MX.sym('lambda', len(dst.lbg))
        full = ca.MX.zeros(len(src.lbg), 1)
        full[rows] = lam[:len(rows)]
        adj = grad * sigma + jac.T @ full
        adj[boxes] += lam[len(rows):]
        full[pivots] = -adj[removed]
        self.recover = ca.Function('recover', [y, lam], [lift, g, ca.substitute(full, sigma, 1.)])
        H = src.callbacks['hess_lag'](lift, [], sigma, full)
        H = ca.triu(P.T @ ca.triu2symm(H) @ P)
        dst.callbacks = {'hess_lag': ca.Function('shoot_h', [y, ca.MX.sym('p', 0), sigma, lam], [H])}
        cache = Linearization(y, gradient, J, [lift, jac, grad, P], sigma, lam, H)
        return NativeSQP(dst, opts, y, f, path, gradient, J, derivatives=cache)

    def solve(self, solver, x0, *, lam_x0=None, lam_g0=None):
        lx = np.zeros(self.source.nx) if lam_x0 is None else np.asarray(lam_x0).ravel()
        lg = np.zeros(len(self.source.lbg)) if lam_g0 is None else np.asarray(lam_g0).ravel()
        result = self.nlp.solve(solver, x0[self.keep], lam_x0=lx[self.keep],
                                lam_g0=np.r_[lg[self.rows], lx[self.boxes]])
        x, g, dual = self.recover(result['x'], result['lam_g'])
        box = ca.DM.zeros(self.source.nx)
        box[self.keep] = result['lam_x']
        box[self.boxes] = result['lam_g'][len(self.rows):]
        return dict(result, x=x, g=g, lam_x=box, lam_g=dual)


class Linearization:
    """Share the linearization across three separate native SQP callbacks."""

    def __init__(self, y, gradient, J, values, sigma, lam, H):
        args = [ca.MX.sym('part', v.sparsity()) for v in values]
        first = ca.Function('linearize', [y], [gradient, J, *values])
        curvature = ca.graph_substitute(H, values, args)
        second = ca.Function('curvature', [sigma, lam, *args], [curvature])
        self.first, self.linearize = first.buffer()
        self.second, self.curvature = second.buffer()
        self.results = [np.empty(first.nnz_out(i)) for i in range(first.n_out())]
        self.point = np.full(y.numel(), np.nan)
        self.first.set_arg(0, memoryview(self.point))
        for i, value in enumerate(self.results):
            self.first.set_res(i, memoryview(value))
            if i >= 2:
                self.second.set_arg(i, memoryview(value))

    def __call__(self, kind, point, scale, dual, out):
        if not np.array_equal(self.point, point):
            np.copyto(self.point, point)
            self.linearize()
        if kind == 4:
            sigma = np.array([scale])
            self.second.set_arg(0, memoryview(sigma))
            if dual is not None:
                self.second.set_arg(1, memoryview(dual))
            self.second.set_res(0, memoryview(out))
            self.curvature()
        else:
            np.copyto(out, self.results[kind - 2])
