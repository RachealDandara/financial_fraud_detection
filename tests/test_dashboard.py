"""Verify dashboard calculations and stored curves against the published results."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dashboard.policy import Policy
from src.config import FIG_DIR
from src.validation_curves import compact_curve


class DashboardTests(unittest.TestCase):
    def test_scenario_boundary_and_cost(self):
        data = pd.DataFrame({"Score": [.9, .5, .1], "Class": [1, 0, 1], "Amount": [90, 200, 20]})
        meta = {"threshold": .5, "false_alarm_cost": 10}
        with patch("dashboard.policy.scored", return_value=(data, meta)):
            with self.assertRaises(ValueError):
                Policy("test", (1, .1))
            policy = Policy("test")
            self.assertEqual(policy.cost, 30)
            self.assertEqual(policy.savings, 80)
            self.assertIsNone(Policy("val", (1, .995)).precision)

    def test_curve_coordinates_preserve_average_precision(self):
        report = pd.read_csv(FIG_DIR.parent / "validation.csv")
        curves = json.loads((FIG_DIR.parent / "validation_curves.json").read_text())
        self.assertEqual(set(curves), set(report.model))
        for row in report.itertuples():
            coords = curves[row.model]
            ap = -np.dot(np.diff(coords["recall"]), coords["precision"][:-1])
            self.assertAlmostEqual(ap, row.average_precision, places=10)

    def test_curve_keeps_vertical_endpoints(self):
        coords = compact_curve([1, 0, 0, 0, 1], [.1, .2, .3, .4, .5])
        self.assertEqual(coords["recall"], [1, .5, .5, 0])
        self.assertEqual(coords["precision"], [.4, .25, 1, 1])
