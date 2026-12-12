"""验证对比配置隔离、来源合并、展示身份、导出与独立库调用。"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_tfp import Comparison, ComparisonConfig, EvaluateResult, Result, Results, COMPARISON_CONFIGS


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.source = Results(results=[Result('STGCN', 'SD', EvaluateResult(4.0, 12.0, 6.0), tags='test'), Result('Personal', 'SD', EvaluateResult(2.0, 10.0, 3.0), tags='test')])
        self.config = ComparisonConfig(key='example', filters={'tags': 'test', 'horizons': [-1]}, datasets=('SD',), sort_by=('SD', 'MAE'))

    def test_three_presets_are_independent_serializable_configs(self):
        from llm_tfp.baselines import Comparison as BaselineComparison
        self.assertIs(Comparison, BaselineComparison)
        self.assertEqual(tuple(COMPARISON_CONFIGS), ('LargeST', 'PEMS0x', 'v3'))
        for name in COMPARISON_CONFIGS:
            config = COMPARISON_CONFIGS[name].with_overrides()
            self.assertEqual(ComparisonConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        config = COMPARISON_CONFIGS['LargeST'].with_overrides()
        config.filters['tags'] = 'changed'
        self.assertEqual(COMPARISON_CONFIGS['LargeST'].filters['tags'], '2019')
        self.assertEqual(COMPARISON_CONFIGS['v3'].default_format, 'df')
        self.assertEqual(COMPARISON_CONFIGS['PEMS0x'].default_format, 'excel')
        with self.assertRaises(KeyError):
            COMPARISON_CONFIGS['missing']

    def test_overrides_copy_nested_fields_and_resolve_relative_paths(self):
        copied = self.config.with_overrides(filters={'tags': 'other'}, aliases={'STGCN': 'Renamed'})
        copied.filters['tags'] = 'mutated'
        self.assertEqual(self.config.filters['tags'], 'test')
        restored = ComparisonConfig.from_dict(dict(key='relative', extra_csvs=['data.csv']), base_dir=self.root)
        self.assertEqual(restored.extra_csvs, (self.root / 'data.csv',))

    def test_invalid_fields_fail_before_loading_data(self):
        invalid = [dict(unknown=True), dict(filters={'paper_meta': {}}), dict(filters={'horizons': [3, 6]}), dict(filters={'year_range': [2026, 2025]}), dict(filters={'models': 'STGCN'}), dict(filters={'models': None}), dict(filters={'datasets': None}), dict(filters={'split': None}), dict(sort_by=['SD', 'MSE']), dict(ascending='false'), dict(duplicate_policy='best'), dict(extra_csvs='missing.csv')]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.config.with_overrides(**changes)

    def test_injected_results_do_not_load_public_baselines_or_print(self):
        with patch('llm_tfp.baselines.comparison.Results.get_baseline_results', side_effect=AssertionError('不应加载公开基线')), contextlib.redirect_stdout(io.StringIO()) as output:
            comparison = Comparison(self.config, results=self.source)
            self.assertEqual(len(comparison.prepare_results()), 2)
            self.assertEqual(comparison.build_table().loc['STGCN', ('SD', 'MAE')], 4.0)
            comparison.to_latex()
        self.assertEqual(output.getvalue(), '')

    def test_rendering_and_returned_results_preserve_input_identity(self):
        comparison = Comparison(self.config.with_overrides(name_style='paper', aliases={'STGCN': 'STGCN+'}), results=self.source)
        frame = comparison.build_table()
        self.assertTrue(any(name.startswith('STGCN+ (IJCAI 2018)') for name in frame.index))
        self.assertEqual([result.model for result in self.source], ['STGCN', 'Personal'])
        resolved = comparison.prepare_results()
        resolved.results[0].model = 'changed'
        self.assertEqual(comparison.prepare_results().results[0].model, 'STGCN')
        self.assertEqual(Comparison(self.config, results=self.source).build_table().index.tolist(), ['STGCN', 'Personal'])

    def test_private_csv_is_merged_after_base_paper_filter(self):
        path = self.root / 'private.csv'
        Results(results=[Result('Private', 'SD', EvaluateResult(1.0, 9.0, 2.0), split='', tags=-1)]).to_csv(path)
        config = self.config.with_overrides(filters={'models': ['STGCN'], 'ccf': ['A'], 'year_range': [2018, 2018]}, extra_csvs=[path])
        resolved = Comparison(config, results=self.source).prepare_results()
        self.assertEqual([result.model for result in resolved], ['STGCN', 'Private'])
        self.assertEqual(resolved.results[-1].split, '')

    def test_duplicate_policy_and_alias_collisions_are_explicit(self):
        source = Results(results=[Result('STGCN', 'SD', EvaluateResult(2.0, 10.0, 4.0)), Result('STGCN', 'SD', EvaluateResult(6.0, 20.0, 8.0))])
        config = self.config.with_overrides(filters={})
        with self.assertRaisesRegex(ValueError, '多条结果'):
            Comparison(config, results=source).build_table()
        frame = Comparison(config.with_overrides(duplicate_policy='mean'), results=source).build_table()
        self.assertEqual(frame.loc['STGCN', ('SD', 'MAE')], 4.0)
        with self.assertRaisesRegex(ValueError, '多条结果'):
            Comparison(self.config.with_overrides(aliases={'STGCN': 'Same', 'Personal': 'Same'}), results=self.source).build_table()

    def test_sorting_is_shared_by_dataframe_and_latex(self):
        comparison = Comparison(self.config.with_overrides(ascending=True), results=self.source)
        self.assertEqual(comparison.build_table().index.tolist(), ['Personal', 'STGCN'])
        text = comparison.to_latex()
        self.assertLess(text.index('Personal'), text.index('STGCN'))

    def test_empty_selection_and_missing_private_file(self):
        comparison = Comparison(self.config.with_overrides(filters={'models': ['Absent']}), results=self.source)
        self.assertTrue(comparison.build_table().empty)
        self.assertIsInstance(comparison.to_latex(), str)
        config = self.config.with_overrides(extra_csvs=[self.root / 'missing.csv'])
        comparison = Comparison(config, results=self.source)
        with self.assertRaisesRegex(FileNotFoundError, '附加 CSV'):
            comparison.prepare_results()
        self.assertFalse((self.root / 'missing.csv').exists())

    def test_text_exports_return_paths_and_keep_mape_percentage(self):
        comparison = Comparison(self.config, results=self.source)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            text = comparison.export(self.root / 'frame.txt', format='df')
            latex = comparison.export(self.root / 'table.tex', format='latex')
        self.assertEqual(text.read_text(encoding='utf-8'), str(comparison.build_table()))
        self.assertEqual(latex.read_text(encoding='utf-8'), comparison.to_latex())
        self.assertEqual(comparison.build_table().loc['STGCN', ('SD', 'MAPE')], 12.0)
        self.assertEqual(output.getvalue(), '')
        with self.assertRaises(ValueError):
            comparison.export(self.root / 'bad.txt', format='unknown')
        self.assertFalse((self.root / 'bad.txt').exists())

    @unittest.skipUnless(importlib.util.find_spec('openpyxl'), '未安装 Excel 可选依赖')
    def test_excel_keeps_citation_comment_ccf_font_and_sorted_values(self):
        from openpyxl import load_workbook
        comparison = Comparison(self.config.with_overrides(name_style='cite', aliases={'STGCN': 'STGCN+'}), results=self.source)
        destination = comparison.export(self.root / 'table.any', format='excel')
        self.assertEqual(destination.suffix, '.xlsx')
        with contextlib.closing(load_workbook(destination)) as workbook:
            sheet = workbook.active
            self.assertEqual(sheet['A3'].value, 'STGCN+')
            self.assertEqual(sheet['A3'].comment.text, 'T-28')
            self.assertTrue(sheet['A3'].font.bold)
            self.assertFalse(sheet['A4'].font.bold)
            self.assertEqual(sheet['B3'].value, 4.0)
            self.assertEqual(sheet.freeze_panes, 'B3')

    def test_json_roundtrip_preserves_raw_identity_units_source_and_view(self):
        source = Results(results=[Result('STGCN', 'SD', EvaluateResult(4.123456789012345, 12.0, 6.0), tags='test', source='{"run_id":"run-测试","seed":42}')])
        comparison = Comparison(self.config.with_overrides(name_style='paper', aliases={'STGCN': '展示模型'}), results=source)
        path = comparison.export(self.root / 'snapshot.json', format='json')
        payload = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual((payload['schema'], payload['schema_version'], payload['units']['mape']), ('llm_tfp.comparison', 1, 'percent'))
        self.assertEqual(payload['results'][0]['model'], 'STGCN')
        self.assertEqual(payload['results'][0]['mape'], 12.0)
        self.assertEqual(payload['results'][0]['source'], source.results[0].source)
        self.assertTrue(payload['view']['rows'][0]['model'].startswith('展示模型'))
        restored = Comparison.from_json(path)
        self.assertTrue(restored.prepare_results().to_dataframe().equals(comparison.prepare_results().to_dataframe()))
        self.assertTrue(restored.build_table().equals(comparison.build_table()))
        self.assertEqual(restored.to_latex(), comparison.to_latex())
        self.assertEqual(restored.to_dict(), payload)

    def test_json_snapshot_works_without_original_csv_baselines_or_paper_catalog(self):
        path = self.root / 'private.csv'
        Results(results=[Result('Private', 'SD', EvaluateResult(1.0, 9.0, 2.0), split='', tags=-1)]).to_csv(path)
        config = self.config.with_overrides(extra_csvs=[path], name_style='paper')
        comparison = Comparison(config, results=self.source)
        payload = comparison.to_dict()
        expected = comparison.build_table()
        path.unlink()
        with patch('llm_tfp.baselines.comparison.Results.get_baseline_results', side_effect=AssertionError('不应重新加载基线')), patch('llm_tfp.baselines.comparison.Results.from_csv', side_effect=AssertionError('不应重新读取 CSV')), patch('llm_tfp.baselines.comparison.CitationHandler.paper', side_effect=AssertionError('不应重新查询论文')):
            restored = Comparison.from_dict(payload)
            self.assertTrue(restored.build_table().equals(expected))
            self.assertEqual(restored.prepare_results().results[-1].split, '')
            self.assertEqual(restored.to_dict(), payload)
            restored.export(self.root / 'restored.json', format='json')

    def test_json_keeps_unaggregated_records_for_reuse(self):
        source = Results(results=[Result('STGCN', 'SD', EvaluateResult(2.0, 10.0, 4.0), source='seed42'), Result('STGCN', 'SD', EvaluateResult(6.0, 20.0, 8.0), source='seed43')])
        comparison = Comparison(self.config.with_overrides(filters={}, duplicate_policy='mean'), results=source)
        payload = json.loads(comparison.to_json())
        self.assertEqual(len(payload['results']), 2)
        self.assertEqual([row['source'] for row in payload['results']], ['seed42', 'seed43'])
        self.assertEqual(len(payload['view']['rows']), 1)
        restored = Comparison.from_dict(payload)
        self.assertEqual(len(restored.prepare_results()), 2)
        self.assertEqual(restored.build_table().loc['STGCN', ('SD', 'MAE')], 4.0)

    def test_json_uses_null_for_missing_values_and_rejects_infinity(self):
        source = Results(results=[Result('STGCN', 'SD', EvaluateResult(float('nan'), 12.0, 6.0)), Result('Personal', 'GBA', EvaluateResult(2.0, 10.0, 3.0))])
        config = self.config.with_overrides(filters={}, datasets=('SD', 'GBA'), sort_by=None)
        comparison = Comparison(config, results=source)
        text = comparison.to_json()
        self.assertNotIn('NaN', text)
        payload = json.loads(text)
        self.assertIsNone(payload['results'][0]['mae'])
        self.assertTrue(any(value is None for row in payload['view']['rows'] for value in row['values']))
        self.assertTrue(Comparison.from_dict(payload).build_table().equals(comparison.build_table()))
        source.results[0].evaluateResult.mae = float('inf')
        with self.assertRaises(ValueError):
            Comparison(config, results=source).export(self.root / 'invalid.json', format='json')
        self.assertFalse((self.root / 'invalid.json').exists())

    def test_json_rejects_wrong_version_units_records_and_inconsistent_matrix(self):
        from copy import deepcopy
        payload = Comparison(self.config, results=self.source).to_dict()
        cases = []
        for field, value in (('schema', 'other'), ('schema_version', 2), ('schema_version', True), ('units', {'mape': 'ratio'})):
            changed = deepcopy(payload)
            changed[field] = value
            cases.append(changed)
        for field, value in (('model', None), ('mae', '4'), ('mae', float('inf')), ('horizon', True)):
            changed = deepcopy(payload)
            changed['results'][0][field] = value
            cases.append(changed)
        changed = deepcopy(payload)
        changed['view']['rows'][0]['values'][0] = 999
        cases.append(changed)
        for changed in cases:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                Comparison.from_dict(changed)
        path = self.root / 'nonstandard.json'
        path.write_text('{"schema_version":NaN}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'JSON'):
            Comparison.from_json(path)

    def test_json_is_available_as_default_format_and_cli_stdout(self):
        config = self.config.with_overrides(default_format='json')
        destination = Comparison(config, results=self.source).export(self.root / 'default.json')
        self.assertEqual(Comparison.from_json(destination).prepare_results().to_dataframe().shape[0], 2)
        main = Path(__file__).resolve().parents[1] / 'main.py'
        result = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(main), '--case', 'LargeST', '--format', 'json'], cwd=self.root, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload['schema'], 'llm_tfp.comparison')
        self.assertTrue(payload['results'])
        self.assertTrue(Comparison.from_dict(payload).build_table().shape[0] > 0)


    def test_installed_api_runs_without_optional_packages_from_another_directory(self):
        script = """
import builtins
original = builtins.__import__
blocked = {'torch', 'matplotlib', 'scipy', 'h5py', 'openai', 'requests', 'openpyxl'}
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in blocked:
        raise AssertionError('unexpected optional import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from llm_tfp import Comparison, COMPARISON_CONFIGS
assert tuple(COMPARISON_CONFIGS) == ('LargeST', 'PEMS0x', 'v3')
comparison = Comparison(COMPARISON_CONFIGS['LargeST'].with_overrides())
assert not comparison.build_table().empty
assert ' & ' in comparison.to_latex()
snapshot = comparison.to_dict()
assert Comparison.from_dict(snapshot).build_table().equals(comparison.build_table())
"""
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=self.root, capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
