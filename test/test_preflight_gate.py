"""Dependency-free tests of the actual preflight gate and failure-report path."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1]/'voxstudy/tests_gpu.py'

def function(name, namespace=None):
    node = next(n for n in ast.parse(SOURCE.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {} if namespace is None else namespace
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), ns)
    return ns[name]

class PreflightGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = function('cache_gate')
        self.bf = dict(finite=True, top1_agreement=True, max_abs=.4375)
        self.fp = dict(finite=True, top1_agreement=True, fp32_allclose=True)

    def test_large_bf16_needs_reference(self):
        self.assertFalse(self.gate(self.bf))
        self.assertTrue(self.gate(self.bf, self.fp))

    def test_failed_reference_blocks(self):
        for field in ('finite', 'top1_agreement', 'fp32_allclose'):
            self.assertFalse(self.gate(self.bf, dict(self.fp, **{field: False})))

    def test_bf16_token_disagreement_blocks_even_with_good_fp32(self):
        self.assertFalse(self.gate(dict(self.bf, top1_agreement=False), self.fp))

    def test_small_error_still_requires_finite_and_matching_tokens(self):
        small = dict(self.bf, max_abs=.01)
        self.assertTrue(self.gate(small))
        self.assertFalse(self.gate(dict(small, finite=False)))
        self.assertFalse(self.gate(dict(small, top1_agreement=False)))

    def test_initialization_failure_invalidates_previous_success(self):
        class BrokenHub:
            def model_info(self, *a, **kw):
                raise RuntimeError('network unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'preflight.json'
            dest.write_text('{"preflight_status":"passed"}')
            ns = dict(Path=Path, platform=SimpleNamespace(python_version=lambda: 'test'),
                torch=SimpleNamespace(__version__='test', version=SimpleNamespace(cuda=None)),
                transformers=SimpleNamespace(__version__='test'), code_fingerprint=lambda:'new-code',
                write_json=lambda p,r:Path(p).write_text(json.dumps(r)), HfApi=BrokenHub, MODEL='test')
            smoke = function('smoke_full', ns)
            with self.assertRaisesRegex(RuntimeError, 'network unavailable'):
                smoke(SimpleNamespace(output=dest, variant='V0', revision='test'))
            report = json.loads(dest.read_text())
            self.assertEqual(report['preflight_status'], 'failed')
            self.assertFalse(report['cache_check'])
            self.assertFalse(report['gradient_check'])
            self.assertIn('network unavailable', report['error'])

    def test_training_requires_explicit_success(self):
        source = (SOURCE.parent/'run.py').read_text()
        self.assertIn("check.get('preflight_status')!='passed'", source)
        self.assertIn("not check.get('cache_check')", source)

if __name__ == '__main__':
    unittest.main()
