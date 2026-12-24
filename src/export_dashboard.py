"""Build the public portfolio snapshot locally from trusted training outputs."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import FIG_DIR, PROCESSED_DIR
from src.evaluate import cost_curve
from src.model import load_model, split_xy

BINS = [0, 10, 50, 100, 500, np.inf]


def exposure_summary(df):
    hour = df.Time // 3600
    np.testing.assert_array_equal(hour % 24, df.hour)
    # Slider bounds are integers. Keep exact integers separate from fractions
    # in the same unit interval so both inclusive endpoints remain exact.
    units = np.floor(df.Amount).astype(int)
    frame = pd.DataFrame({"Window": (hour // 24 + 1).astype(int),
                          "hour": hour.astype(int) % 24,
                          "Amount": units + .5 * (df.Amount > units),
                          "Class": df.Class,
                          "Exposure": np.rint(df.Amount * 100).astype(int) * df.Class})
    return frame.groupby(["Window", "hour", "Amount"], as_index=False).agg(
        Transactions=("Class", "size"), Class=("Class", "sum"), Exposure=("Exposure", "sum"))


def policy_summary(df, model, meta, part):
    x, y, amount = split_xy(df, meta["feature_columns"])
    scores = model.predict_proba(x)[:, 1]
    fraud = y.to_numpy() == 1
    band = np.digitize(amount, BINS) - 1
    result = {"rows": len(df), "frauds": int(y.sum()), "base": round(amount[y == 1].sum(), 2)}
    if part == "test":
        result.update(ap=float(average_precision_score(y, scores)), auc=float(roc_auc_score(y, scores)))
        cutoffs = [meta["threshold"]]
    else:
        cutoffs = np.arange(1, 200) / 200
    points = []
    for cut in cutoffs:
        flag = scores >= cut
        missed = fraud & ~flag
        def counts(mask):
            return np.bincount(band[mask], minlength=5).tolist()
        points.append(dict(threshold=float(cut), caught=counts(flag & fraud),
                           missed=counts(missed), false=counts(flag & ~fraud),
                           loss=round(float(amount[missed].sum()), 2)))
    if part == "test":
        result["largest_four"] = round(float(amount[missed].nlargest(4).sum()), 2)
    result["points"] = points
    return result


def main():
    model, meta = load_model()
    splits = {s: pd.read_csv(PROCESSED_DIR / f"{s}.csv") for s in ("train", "val", "test")}
    exposure = exposure_summary(pd.concat(list(splits.values()), ignore_index=True))
    data = {key: meta[key] for key in ("model_name", "threshold", "false_alarm_cost")}
    for part in ("val", "test"):
        data[part] = policy_summary(splits[part], model, meta, part)
    # Verify the original operating points before replacing the portfolio reports.
    test = data["test"]["points"][0]
    if (data["threshold"], data["false_alarm_cost"], sum(test["caught"]),
        sum(test["false"]), test["loss"], data["test"]["base"]) != (.895, 10, 72, 1, 4029.38, 14766.31):
        raise ValueError("Saved test policy differs from the published portfolio.")
    x, y, amounts = split_xy(splits["val"], meta["feature_columns"])
    scores = model.predict_proba(x)[:, 1]
    for fac in (1, 10, 200):
        original = cost_curve(y, scores, amounts, fac)
        points = data["val"]["points"]
        np.testing.assert_allclose([p["loss"] + fac * sum(p["false"]) for p in points],
                                   original.cost, atol=1e-6, rtol=0)
        np.testing.assert_array_equal([sum(p["caught"]) + sum(p["false"]) for p in points],
                                      original.flagged)
    folder = FIG_DIR.parent / "portfolio"
    folder.mkdir(exist_ok=True)
    exposure.to_json(folder / "exposure.json", orient="split", index=False)
    (folder / "policy.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print("Verified the fixed policy and 199 validation points at three costs.")
    print(exposure.shape, exposure.Transactions.sum(), exposure.Exposure.sum())


if __name__ == "__main__":
    main()
