"""Validate and time generated kernels on the original AnyFlip expression blocks."""
import argparse
import hashlib
import json
import time

import casadi as ca
import numpy as np

from anyflip import load_robot
from anyflip.to import tasks
from anyflip.to.solve import initial_guess
from anyflip.to.unified import convert_initial_guess, problem_to_motion_spec
from anyto import cppad, nlp
from anyto.unified import compile_motion, pack_initial_guess


def problem(task):
    robot, name = task.split('/')
    r = load_robot(robot)
    row = next(x for x in r.spec['targets'] if x['id'] == name)
    pb = tasks.make_problem(tasks.parse(row, r), r)
    motion = compile_motion(problem_to_motion_spec(pb, task_id=name))
    return motion.nlp, pack_initial_guess(motion, convert_initial_guess(pb, initial_guess(pb)))


def key(fn):
    text = f'{nlp._CACHE_VER}:{nlp._JIT_CC}:{nlp._env("JIT_OPT", "auto")}:{fn.serialize()}'
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def reference(fn):
    cached = nlp._try_load_disk_cache(key(fn), nlp._jit_dir())
    if cached is not None:
        return cached
    args = fn.sx_in()
    y = fn(*args)
    x = args[0]
    lam = ca.SX.sym('lambda', y.size1())
    jac = ca.jacobian(y, x)
    hess = ca.triu(ca.hessian(ca.dot(lam, y), x)[0])
    jr, jc = jac.sparsity().get_triplet()
    hr, hc = hess.sparsity().get_triplet()
    return dict(f=fn, compiled=False, jr=jr, jc=jc, hr=hr, hc=hc,
                jv=ca.Function('jv', args, [ca.vertcat(*jac.nonzeros())]),
                hv=ca.Function('hv', [*args, lam], [ca.vertcat(*hess.nonzeros())]))


def prepare(fn, inputs, batch):
    f = fn.map(batch)
    buf, run = f.buffer()
    data = [np.asfortranarray(x).ravel(order='F') for x in inputs]
    for i, arg in enumerate(data):
        buf.set_arg(i, memoryview(arg))
    out = np.empty(f.nnz_out())
    buf.set_res(0, memoryview(out))
    run()
    return run, out, buf, data


def compare(block, x, repeat):
    fn, index, _, _, _, params = block
    original = reference(fn)
    start = time.monotonic()
    name, lib = cppad.generate(fn)
    generated = cppad.adapter(fn, original, name, lib)
    duration = time.monotonic() - start
    rng = np.random.default_rng(17)
    n = index.shape[1]
    info = dict(model=name, samples=n, setup_s=duration, casadi_jit=original['compiled'])
    for op in ('f', 'jv', 'hv'):
        error = 0.
        for scale in (0., 1.e-5, 1.e-3):
            args = [x[index] + scale * rng.standard_normal(index.shape)]
            if params is not None:
                args.append(params)
            if op == 'hv':
                args.append(rng.standard_normal((fn.nnz_out(), n)))
            a = prepare(original[op], args, n)
            b = prepare(generated[op], args, n)
            if not all(np.isfinite(f[1]).all() for f in (a, b)):
                raise ValueError(f'{name} nonfinite {op}')
            diff = np.abs(a[1] - b[1])
            error = max(error, float((diff / (1. + np.abs(a[1]))).max(initial=0.)))
            np.testing.assert_allclose(a[1], b[1], rtol=1.e-8, atol=1.e-8)
        times = [[], []]
        for j in range(repeat):
            for i in (j % 2, 1 - j % 2):
                start = time.perf_counter_ns()
                (a, b)[i][0]()
                times[i].append((time.perf_counter_ns() - start) / 1000.)
        info[op] = dict(nnz=len(a[1])//n, error=error, casadi_us=float(np.median(times[0])),
                        cppad_us=float(np.median(times[1])))
    stamp = lib.parent/'validated.tmp'
    stamp.write_text(json.dumps(info, indent=2))
    stamp.replace(lib.parent/'validated')
    return info


def profile(model, guess, repeat):
    """Time callbacks including mapping and scatter on one full transcription."""
    import gc
    from unittest.mock import patch
    from anyto.collocation import default_ipopt_opts

    values = {}
    rng = np.random.default_rng(281)
    lam = None
    import os
    for flag in ('0', 'fast' if os.getenv('ANYTO_CPPAD') == 'fast' else '1'):
        with patch.dict('os.environ', ANYTO_CPPAD=flag):
            solver = model.solver(default_ipopt_opts(verbose=False), backend='sqp')
        if not solver.cppad_blocks and flag != '0':
            raise ValueError('No verified CppAD kernels match this task')
        if lam is None:
            lam = rng.normal(size=len(model.lbg))
        times = {}
        for label, fun, (buffer, run) in zip(('f', 'g', 'grad', 'jac', 'hess'), solver.fn, solver.buffers):
            result = np.empty(fun.nnz_out(0))
            buffer.set_arg(0, memoryview(guess))
            if label == 'hess':
                factor = np.ones(1)
                buffer.set_arg(2, memoryview(factor))
                buffer.set_arg(3, memoryview(lam))
            buffer.set_res(0, memoryview(result))
            run()
            if not np.isfinite(result).all():
                raise ValueError(f'Nonfinite {label}')
            if flag == '0':
                values[label] = result
            else:
                np.testing.assert_allclose(result, values[label], rtol=1e-8, atol=1e-8)
            samples = []
            for _ in range(repeat):
                start = time.perf_counter_ns()
                run()
                samples.append((time.perf_counter_ns() - start) / 1.e6)
            times[label] = float(np.median(samples))
        print(json.dumps(dict(nx=model.nx, ng=len(model.lbg), cppad_blocks=solver.cppad_blocks,
                              median_ms=times)), flush=True)
        del solver, buffer, run, fun
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', default='g1/all4_back360_twist180')
    parser.add_argument('--blocks', nargs='+', type=int, default=[50, 55, 43, 58])
    parser.add_argument('--profile', action='store_true', help='Compare assembled callbacks using validated kernels')
    parser.add_argument('--repeat', type=int, default=31)
    args = parser.parse_args()
    model, guess = problem(args.task)
    if args.profile:
        return profile(model, guess, args.repeat)
    for index in args.blocks:
        info = compare(model.blocks[index], guess, args.repeat)
        print(index, json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
