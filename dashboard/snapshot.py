"""Read aggregate dashboard reports without a training environment."""
import json

import pandas as pd
import streamlit as st

from src.config import FIG_DIR

FOLDER = FIG_DIR.parent / "portfolio"


@st.cache_data
def reports():
    return json.loads((FOLDER / "policy.json").read_text(encoding="utf-8"))


@st.cache_data
def exposure_report():
    frame = pd.read_json(FOLDER / "exposure.json", orient="split")
    frame["Exposure"] = frame.Exposure / 100
    return frame


def validation_curve(fac):
    points = reports()["val"]["points"]
    return pd.DataFrame([dict(threshold=p["threshold"], cost=p["loss"] + fac * sum(p["false"]),
                              flagged=sum(p["caught"]) + sum(p["false"])) for p in points])


class Snapshot:
    def __init__(self, part, scenario=None):
        if scenario is not None and part != "val":
            raise ValueError("Scenarios require validation data.")
        meta = reports()
        sample = meta[part]
        self.fac, self.cut = scenario or (meta["false_alarm_cost"], meta["threshold"])
        point = next(p for p in sample["points"] if abs(p["threshold"] - self.cut) < 1e-9)
        self.rows = sample["rows"]
        self.frauds = sample["frauds"]
        self.tp, self.fp, self.fn = (sum(point[k]) for k in ("caught", "false", "missed"))
        self.tn = self.rows - self.frauds - self.fp
        self.alerts = self.tp + self.fp
        self.base = sample["base"]
        self.missed = point["loss"]
        self.cost = self.missed + self.fp * self.fac
        self.savings = self.base - self.cost
        self.recall = self.tp / self.frauds
        self.precision = self.tp / self.alerts if self.alerts else None
        self.bands = pd.DataFrame({"Amount band": ["Under 10", "10–<50", "50–<100", "100–<500", "500+"],
                                   "Caught": point["caught"], "False alarms": point["false"],
                                   "Missed fraud": point["missed"]})
        self.bands["Alerts"] = self.bands.Caught + self.bands["False alarms"]
        if part == "test":
            self.ap, self.auc = sample["ap"], sample["auc"]
            self.largest_four = sample["largest_four"]

    def matrix_table(self):
        return pd.DataFrame([[self.tn, self.fp], [self.fn, self.tp]],
                            index=["Actual legitimate", "Actual fraud"], columns=["Passed", "Flagged"])
