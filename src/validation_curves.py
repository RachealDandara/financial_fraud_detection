"""Reproduce the published validation comparison without reading the test split."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import FIG_DIR, PROCESSED_DIR, TARGET
from src.model import compare_models


def compact_curve(labels, scores):
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Equal-recall runs are vertical. Keep both endpoints for exact line geometry.
    changes = np.diff(recall) != 0
    keep = np.r_[True, changes] | np.r_[changes, True]
    return {"recall": recall[keep].tolist(), "precision": precision[keep].tolist()}


def main():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    val = pd.read_csv(PROCESSED_DIR / "val.csv")
    results, _, scores = compare_models(train, val)
    published = pd.read_csv(FIG_DIR.parent / "validation.csv")
    pd.testing.assert_frame_equal(results, published, rtol=1e-9, atol=1e-10)
    curves = {name: compact_curve(val[TARGET], values) for name, values in scores.items()}
    path = FIG_DIR.parent / "validation_curves.json"
    path.write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print("All four models match the validation report.")


if __name__ == "__main__":
    main()
