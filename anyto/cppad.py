"""Optional block compiler using the local CppAD_Interface and CppADCodeGen."""
import hashlib
import json
import os
import subprocess
import sysconfig
from pathlib import Path

import casadi as ca


CACHE = Path(__file__).resolve().parents[1] / 'outputs/anyto/cppad'
OPS = {v: k[3:] for k, v in vars(ca).items() if k.startswith('OP_')}


def export_graph(fn, path):
    """Serialize the primal scalar operations, without any CasADi derivatives."""
    if fn.n_in() not in (1, 2) or fn.n_out() != 1 or fn.nnz_out() != fn.numel_out(0):
        raise ValueError('Expected one dense output and one variable plus optional parameter input')
    with path.open('w') as stream:
        np_ = fn.nnz_in(1) if fn.n_in() == 2 else 0
        print(fn.nnz_in(0), np_, fn.nnz_out(), fn.sz_w(), fn.n_instructions(), file=stream)
        for i in range(fn.n_instructions()):
            op = OPS[fn.instruction_id(i)]
            src = fn.instruction_input(i)
            dst = fn.instruction_output(i)
            if not dst or len(src) > 2:
                raise ValueError(f'Unsupported scalar operation {op}')
            a, b = (src + [0, 0])[:2]
            value = fn.instruction_constant(i) if op == 'CONST' else 0.
            print(op, dst[-1], a, b, value, file=stream)


def generate(fn, cache=CACHE):
    program = cache/'build/cppad_block'
    if not program.is_file():
        raise FileNotFoundError('Run scripts/anyto.sh build-cppad first')
    key = hashlib.sha256(fn.serialize().encode()).hexdigest()[:20]
    name = 'blk_' + key
    library = cache/name/'cppad_generated'/(name + '_lib.so')
    if not library.exists() or library.stat().st_mtime < program.stat().st_mtime:
        graph = cache/(name + '.graph')
        export_graph(fn, graph)
        env = os.environ.copy()
        # The host tool uses system C++ even when launched from a Conda Python.
        multiarch = sysconfig.get_config_var('MULTIARCH')
        if multiarch and Path('/usr/lib', multiarch).is_dir():
            env['LD_LIBRARY_PATH'] = str(Path('/usr/lib', multiarch))
        subprocess.run([str(program), str(graph), name, str(cache.resolve())], check=True, env=env)
    return name, library


def _coordinates(lib, symbol):
    import ctypes as ct

    rows = ct.POINTER(ct.c_ulong)()
    cols = ct.POINTER(ct.c_ulong)()
    n = ct.c_ulong()
    get = getattr(lib, symbol)
    get.restype = None
    get(ct.byref(rows), ct.byref(cols), ct.byref(n))
    return [(rows[k], cols[k]) for k in range(n.value)]


def _wrapper(symbol, kernel, inputs, order):
    """Wrap a generated, non-atomic model in CasADi's external function ABI."""
    n = len(order)
    dims = ','.join(f'{{{size},1,1}}' for size in inputs)
    permutation = ','.join(map(str, order))
    copies = '\n'.join(f'if(arg[{i}]) memcpy(x+{sum(inputs[:i])}, arg[{i}], {size}*sizeof(double));'
                        for i, size in enumerate(inputs))
    weights = f'arg[{len(inputs)-1}]' if kernel.endswith('_hessian') else 'NULL'
    return f"""
extern void {kernel}(const double* const*, double* const*, struct LangCAtomicFun);
long long {symbol}_n_in(void) {{return {len(inputs)};}}
long long {symbol}_n_out(void) {{return 1;}}
const long long* {symbol}_sparsity_in(long long i) {{
    static const long long dims[][3]={{{dims}}};
    return dims[i];
}}
const long long* {symbol}_sparsity_out(long long i) {{
    static const long long dims[3]={{{n},1,1}};
    return dims;
}}
int {symbol}(const double** arg, double** res, long long* iw, double* w, int mem) {{
    double x[{sum(inputs)}]={{0}}, y[{n}];
    static const int reorder[{n}]={{{permutation}}};
    {copies}
    const double *in[]={{x, {weights}}};
    double *out[]={{y}};
    {kernel}(in, out, (struct LangCAtomicFun){{0}});
    if(res[0]) for (int k=0;k<{n};k++) res[0][k]=y[reorder[k]];
    return 0;
}}
"""


def adapter(fn, entry, name, library):
    """Require identical sparsity and reorder CppAD's row-major nonzeros."""
    import ctypes as ct

    model = ct.CDLL(str(library))
    src = '#include <string.h>\nstruct LangCAtomicFun {void *model; void (*f)(void); void (*r)(void);};\n'
    sizes = [fn.nnz_in(i) for i in range(fn.n_in())]
    ny = fn.nnz_out()
    src += _wrapper(name+'_f', name+'_forward_zero', sizes, range(ny))
    for prefix, kind in [('j', 'jacobian'), ('h', 'hessian')]:
        expected = list(zip(entry[prefix+'r'], entry[prefix+'c']))
        coords = _coordinates(model, name+'_'+kind+'_sparsity')
        if len(coords) != len(expected) or set(coords) != set(expected):
            raise ValueError(f'{name} {kind} sparsity differs ({len(coords)} vs {len(expected)})')
        lookup = {coord: i for i, coord in enumerate(coords)}
        order = [lookup[rc] for rc in expected]
        args = sizes if prefix == 'j' else [*sizes, ny]
        src += _wrapper(name+'_'+prefix+'v', name+'_sparse_'+kind, args, order)
    target = library.parent/'adapter.so'
    source = library.parent/'adapter.c'
    source.write_text(src)
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    subprocess.run(['cc', '-shared', '-O3', '-fPIC', str(source), '-L'+str(library.parent),
                    '-Wl,-rpath,$ORIGIN', '-l:'+library.name, '-lm', '-o', str(temporary)], check=True)
    temporary.replace(target)
    return kernels(name, target)


def kernels(name, target):
    # CppAD_Interface renames its temporary library after linking. Load it
    # by path first so the dynamic loader resolves the embedded SONAME.
    import ctypes as ct
    ct.CDLL(str(target.parent / (name + "_lib.so")))
    return {key: ca.external(name+'_'+key, str(target)) for key in ('f', 'jv', 'hv')}


def attach(blocks, keys, unique, *, fastest=False):
    """Only substitute prevalidated, opt-in kernels for exactly the same graph."""
    used = set()
    seen = set()
    for (fn, *_), key in zip(blocks, keys):
        if key in seen:
            continue
        seen.add(key)
        name = 'blk_' + hashlib.sha256(fn.serialize().encode()).hexdigest()[:20]
        folder = CACHE/name/'cppad_generated'
        stamp = folder/'validated'
        target = folder/'adapter.so'
        library = folder/(name+'_lib.so')
        if stamp.is_file() and target.is_file() and library.is_file() and stamp.stat().st_mtime_ns >= max(
                target.stat().st_mtime_ns, library.stat().st_mtime_ns):
            model = kernels(name, target)
            timing = json.loads(stamp.read_text())
            for op in ('jv', 'hv'):
                if fastest and timing[op]['cppad_us'] >= .9 * timing[op]['casadi_us']:
                    continue
                unique[key][op] = model[op]
                unique[key]['compiled'] = True
                used.add(key)
    return len(used)
