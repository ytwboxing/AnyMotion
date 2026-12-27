"""Regression tests for sparse exact derivatives from CppAD_Interface."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import casadi as ca
import numpy as np

from anyto import cppad
from scripts.bench_derivatives import reference


class BlockTests(unittest.TestCase):
    def test_dense_output_required(self):
        x = ca.SX.sym('x', 2)
        f = ca.Function('multiple', [x], [x, x[0]])
        with self.assertRaises(ValueError):
            cppad.export_graph(f, None)

    @unittest.skipUnless((cppad.CACHE/'build/cppad_block').is_file(), 'Build cppad_block first')
    def test_parameterized_lagrangian_and_tie(self):
        x = ca.SX.sym('x', 2)
        p = ca.SX.sym('p')
        f = ca.Function('probe', [x, p], [ca.vertcat(ca.fmin(x[0], p)*x[1], ca.sin(x[1])*p + x[0]**2)])
        baseline = reference(f)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'build').symlink_to(cppad.CACHE/'build')
            name, model = cppad.generate(f, root)
            adapter = cppad.adapter(f, baseline, name, model)
            for t in (-.1, 0., .1):
                for op in ('f', 'jv', 'hv'):
                    args = [[1.+t, .3], 1.]
                    if op == 'hv':
                        args.append([.1, -.7])
                    np.testing.assert_allclose(adapter[op](*args), baseline[op](*args), atol=1e-12, rtol=1e-12)
            # A model without a validation receipt must not enter a solve.
            entry = dict(baseline)
            with patch.object(cppad, 'CACHE', root):
                self.assertEqual(cppad.attach([(f,)], ['k'], {'k': entry}), 0)
                timing = {op: {'cppad_us': t, 'casadi_us': 1.} for op, t in [('jv', .5), ('hv', 1.2)]}
                (model.parent/'validated').write_text(json.dumps(timing))
                self.assertEqual(cppad.attach([(f,)], ['k'], {'k': entry}, fastest=True), 1)
                self.assertIs(entry['hv'], baseline['hv'])
                self.assertIsNot(entry['jv'], baseline['jv'])
