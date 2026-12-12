"""安装后的结果 API、离线资源和依赖隔离回归测试。"""

import importlib.metadata
import importlib.resources
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from llm_tfp import CitationHandler, EvaluateResult, Result, Results


class LibraryTests(unittest.TestCase):
    def test_installed_distribution_contains_only_its_namespace_and_public_data(self):
        distribution = importlib.metadata.distribution('llm-tfp')
        namespaces = distribution.read_text('top_level.txt').splitlines()
        self.assertEqual(namespaces, ['llm_tfp'])
        resources = importlib.resources.files('llm_tfp.baselines')
        self.assertTrue(resources.joinpath('baselineResults.csv').is_file())
        self.assertTrue(resources.joinpath('papers.json').is_file())
        self.assertTrue(resources.joinpath('comparison.py').is_file())
        direct_url = json.loads(distribution.read_text('direct_url.json') or '{}')
        # 可编辑安装只登记源码映射，普通 wheel 才登记每个打包文件。
        if direct_url.get('dir_info', {}).get('editable'):
            return
        files = [str(path).replace(chr(92), '/') for path in distribution.files]
        self.assertTrue(any(path.endswith('llm_tfp/baselines/baselineResults.csv') for path in files))
        self.assertTrue(any(path.endswith('llm_tfp/baselines/papers.json') for path in files))
        self.assertTrue(any(path.endswith('llm_tfp/baselines/comparison.py') for path in files))
        self.assertFalse(any(path == 'llm_tfp/comparison.py' for path in files))
        self.assertFalse(any(path.startswith(('utils/', 'prompt/')) for path in files))
        self.assertFalse(any(path.endswith(('v3.csv', 'gwnet_rag.csv')) for path in files))

    def test_public_data_is_available_outside_source_directory(self):
        self.assertGreater(len(Results.get_baseline_results()), 0)
        self.assertEqual(CitationHandler.paper('STGCN').cite, 'T-28')
        self.assertEqual(CitationHandler.paper('STGCN').venue, 'IJCAI')

    def test_csv_roundtrip_accepts_empty_overall_horizon(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'result.csv'
            path.write_text('model,dataset,mae,mape,rmse,split,inLen,outLen,tags,horizon,source\n'
                            'Example,SD,2.5,12.5,4.5,,12,12,board,,source\n', encoding='utf-8')
            result, = Results.from_csv(path, keep_default_na=False)
            self.assertEqual(result.horizon, -1)
            self.assertEqual(result.split, '')
            self.assertEqual(result.evaluateResult.mape, 12.5)

    def test_offline_results_and_latex_do_not_import_optional_packages(self):
        script = """
import builtins
original = builtins.__import__
blocked = {'torch', 'matplotlib', 'scipy', 'h5py', 'openai', 'requests', 'openpyxl'}
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in blocked:
        raise AssertionError('unexpected optional import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from llm_tfp import CitationHandler, EvaluateResult, Result, Results, pdDataFrame2excel
results = Results.get_baseline_results().flit(datasets=['SD'], tags='2019')
assert len(results) > 0
assert ' & ' in results.to_latex_table(datasets=['SD'])
assert CitationHandler.paper('STGCN').cite == 'T-28'
"""
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, '-c', script], cwd=folder,
                                    env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_alias_formatter_renames_bare_model_and_keeps_metadata(self):
        from llm_tfp import CitationHandler, Paper
        formatter = CitationHandler.alias_formatter({'STGCN': 'STGCN+'}, Paper.display)
        self.assertEqual(formatter(CitationHandler.paper('STGCN')), 'STGCN+ (IJCAI 2018) \\cite{T-28}')
        self.assertEqual(formatter(CitationHandler.paper('HA')), 'HA')

    def test_render_with_alias_formatter_updates_models(self):
        from llm_tfp import CitationHandler, Paper, Results
        results = Results.get_baseline_results().flit(datasets=['SD'], tags='2019', horizons=[-1], inLen=12, outLen=12)
        CitationHandler.render(results, formatter=CitationHandler.alias_formatter({'STGCN': 'STGCN+'}, Paper.display_cite))
        models = {result.model for result in results}
        self.assertIn('STGCN+ \\cite{T-28}', models)
        self.assertNotIn('STGCN \\cite{T-28}', models)


if __name__ == '__main__':
    unittest.main()
