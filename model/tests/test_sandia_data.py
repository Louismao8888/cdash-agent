import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from performance_model.sandia_data import normalize
from performance_model.labeling import dataset_hash


class SandiaDataTests(unittest.TestCase):
    def test_reference_prefix_and_latest(self):
        plan = pd.DataFrame([dict(series_id=1, case='case', timer='Timer', raw_timer='raw')])
        with tempfile.TemporaryDirectory() as td:
            for i, (passed, value) in enumerate([(True, 1.), (False, 8.), (True, 2.), (True, 3.)], 1):
                Path(td, f'ctest-2020010{i}.json').write_text(json.dumps(
                    {'case': dict(passed=passed, date=f'2020010{i}', timers={'raw': value})}))
            latest = normalize(td, plan)
            self.assertEqual(latest.value.tolist(), [1., 2., 3.])
            labels = pd.DataFrame([dict(series_id=1, idx=1, date='2020-01-03',
                data_hash=dataset_hash(latest.iloc[:2]), label='shift', direction='slower')])
            reference = normalize(td, plan, labels)
            self.assertEqual(reference.value.tolist(), [1., 2.])
            labels['data_hash'] = 'incorrect'
            with self.assertRaisesRegex(ValueError, 'cannot reproduce'):
                normalize(td, plan, labels)

    def test_missing_series_is_error(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, 'ctest-20200101.json').write_text('{}')
            plan = pd.DataFrame([dict(series_id=1, case='missing', timer='Timer', raw_timer='raw')])
            with self.assertRaisesRegex(ValueError, 'No passed'):
                normalize(td, plan)
