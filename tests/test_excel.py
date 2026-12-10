"""核对 Excel 行标识与指标的对应关系及旧接口兼容。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


@unittest.skipUnless(importlib.util.find_spec('openpyxl'), '未安装 Excel 可选依赖')
class ExcelLabelsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.output = Path(self.folder.name) / 'comparison.xlsx'
        self.frame = pd.DataFrame([[2.5, 12.5], [6.5, 25.0]], index=['run-a', 'run-b'], columns=pd.MultiIndex.from_tuples([('SD', 'MAE'), ('SD', 'MAPE')]))

    def load(self):
        from openpyxl import load_workbook
        workbook = load_workbook(self.output)
        self.addCleanup(workbook.close)
        return workbook.active

    def test_default_single_index_layout_is_compatible(self):
        from llm_tfp import pdDataFrame2excel
        pdDataFrame2excel(self.frame, self.output, bold_index={'run-b'})
        sheet = self.load()
        self.assertEqual((sheet['A1'].value, sheet['A3'].value, sheet['B3'].value, sheet.freeze_panes), ('model', 'run-a', 2.5, 'B3'))
        self.assertTrue(sheet['A4'].font.bold)
        self.assertTrue(sheet['B3'].font.bold)
        self.assertEqual(set(map(str, sheet.merged_cells.ranges)), {'A1:A2', 'B1:C1'})

    def test_labels_align_by_identity_keep_duplicate_names_and_skip_numeric_ranking(self):
        from llm_tfp import pdDataFrame2excel
        labels = pd.DataFrame([['V3', 44, 'run-b'], ['V3', 42, 'run-a']], index=['run-b', 'run-a'], columns=['Model', 'Seed', 'run_id'])
        pdDataFrame2excel(self.frame, self.output, row_labels=labels, hidden_labels=['run_id'])
        sheet = self.load()
        self.assertEqual([sheet.cell(3, c).value for c in range(1, 6)], ['V3', 42, 'run-a', 2.5, 12.5])
        self.assertEqual([sheet.cell(4, c).value for c in range(1, 5)], ['V3', 44, 'run-b', 6.5])
        self.assertEqual(sheet['B3'].data_type, 'n')
        self.assertFalse(sheet['B3'].font.bold)
        self.assertTrue(sheet['D3'].font.bold)
        self.assertTrue(sheet.column_dimensions['C'].hidden)
        self.assertEqual(sheet.freeze_panes, 'D3')
        self.assertIn('D1:E1', set(map(str, sheet.merged_cells.ranges)))

    def test_flat_metrics_blank_labels_and_text_identifiers_are_preserved(self):
        from llm_tfp import pdDataFrame2excel
        frame = pd.DataFrame({'MAE': [2.5, 6.5]}, index=['a', 'b'])
        labels = pd.DataFrame({'Model': ['=1+1', 'V3'], 'Seed': [None, 0], 'run_id': ['0001', '0002']}, index=frame.index)
        pdDataFrame2excel(frame, self.output, row_labels=labels)
        sheet = self.load()
        self.assertEqual((sheet['A2'].value, sheet['A2'].data_type, sheet['B2'].value, sheet['B3'].value, sheet['C2'].value), ('=1+1', 's', None, 0, '0001'))
        self.assertEqual((sheet.freeze_panes, sheet['D2'].value), ('D2', 2.5))

    def test_missing_or_duplicate_identity_and_unknown_hidden_label_fail_before_writing(self):
        from llm_tfp import pdDataFrame2excel
        valid = pd.DataFrame({'Model': ['V3', 'V3']}, index=['run-a', 'run-b'])
        invalid = [valid.iloc[:1], valid.set_axis(['run-a', 'run-a']), pd.DataFrame(index=valid.index)]
        for labels in invalid:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                pdDataFrame2excel(self.frame, self.output, row_labels=labels)
        with self.assertRaises(ValueError):
            pdDataFrame2excel(self.frame, self.output, row_labels=valid, hidden_labels=['missing'])
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
