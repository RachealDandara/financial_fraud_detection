import unittest
import numpy as np
import pandas as pd

from src.data_prep import clean, split
from src.features import add_features, get_feature_columns
from src.evaluate import baseline_costs, total_cost, cost_curve, savings_vs_no_model


class PipelineTests(unittest.TestCase):
    def test_costs(self):
        labels = [1, 0, 0, 1]
        amounts = [20, 800, 12, 50]
        self.assertEqual(total_cost(labels, [0, 1, 0, 1], amounts, 7), 27)
        self.assertEqual(baseline_costs(labels, amounts, 7),
                         {"no_model": 70, "flag_everything": 14})
        self.assertAlmostEqual(savings_vs_no_model(35, labels, amounts), .5)

    def test_inclusive_cutoff(self):
        curve = cost_curve([1, 0], [.5, .4], [50, 20], thresholds=[.5, .6])
        self.assertEqual(curve.flagged.tolist(), [1, 0])
        self.assertEqual(curve.cost.tolist(), [0, 50])
        self.assertEqual(curve.precision.tolist(), [1, 0])

    def test_split_and_features(self):
        raw = pd.DataFrame({"Time": np.arange(100)*3600, "Amount": np.arange(100),
                            "Class": [0, 1]*50})
        data = add_features(clean(pd.concat([raw, raw.iloc[:1]])))
        self.assertEqual(data.hour.iloc[25], 1)
        self.assertEqual(data.is_zero_amount.sum(), 1)
        self.assertFalse({"Class", "Time"} & set(get_feature_columns(data)))
        parts = split(data)
        self.assertEqual([len(x) for x in parts], [60, 20, 20])
        self.assertEqual(pd.concat(parts).Time.nunique(), 100)
        self.assertTrue(all(x.Class.mean() == .5 for x in parts))


if __name__ == "__main__":
    unittest.main()
