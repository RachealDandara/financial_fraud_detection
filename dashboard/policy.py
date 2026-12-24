"""Read existing artifacts. Only validation offers adjustable policy controls."""
import numpy as np
import pandas as pd
import streamlit as st
from dashboard.snapshot import Snapshot

from src.config import MODELS_DIR, PROCESSED_DIR

LOCAL = all(path.is_file() for path in (
    MODELS_DIR / "best_model.joblib", MODELS_DIR / "best_model.json",
    *(PROCESSED_DIR / f"{part}.csv" for part in ("train", "val", "test"))
))


@st.cache_data
def read_split(part, versions):
    from src.model import load_model, split_xy

    model, meta = load_model()
    data = pd.read_csv(PROCESSED_DIR / f"{part}.csv")
    x, _, _ = split_xy(data, meta["feature_columns"])
    frame = data[["Amount", "Class", "hour"]].copy()
    frame["Score"] = model.predict_proba(x)[:, 1]
    frame["hour"] = frame.hour.astype(int)
    return frame, meta


def scored(part):
    paths = [MODELS_DIR / "best_model.joblib", MODELS_DIR / "best_model.json",
             PROCESSED_DIR / f"{part}.csv"]
    return read_split(part, tuple(p.stat().st_mtime_ns for p in paths))


@st.cache_data
def exposure_data(paths, versions):
    df = pd.concat([pd.read_csv(path, usecols=["Time", "hour", "Class", "Amount"])
                    for path in paths], ignore_index=True)
    df["Window"] = (df.Time // 86400 + 1).astype(int)
    df["hour"] = df.hour.astype(int)
    if not np.array_equal(df.hour, df.Time // 3600 % 24):
        raise ValueError("Relative hour does not match elapsed seconds.")
    df["Transactions"] = 1
    df["Exposure"] = df.Amount * df.Class
    return df


def Policy(part, scenario=None):
    return LocalPolicy(part, scenario) if LOCAL else Snapshot(part, scenario)


class LocalPolicy:
    def __init__(self, part, scenario=None):
        from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

        self.df, self.meta = scored(part)
        self.fac = self.meta["false_alarm_cost"]
        self.cut = self.meta["threshold"]
        if scenario is not None:
            if part != "val":
                raise ValueError("Scenarios require validation data.")
            self.fac, self.cut = scenario
        self.flag = self.df.Score >= self.cut
        self.fraud = self.df.Class.eq(1)
        self.rows = len(self.df)
        self.frauds = self.fraud.sum()
        if part == "test":
            self.ap = average_precision_score(self.fraud, self.df.Score)
            self.auc = roc_auc_score(self.fraud, self.df.Score)
            self.largest_four = self.df.loc[self.fraud & ~self.flag, "Amount"].nlargest(4).sum()
        self.matrix = confusion_matrix(self.fraud, self.flag, labels=[False, True])
        self.tn, self.fp, self.fn, self.tp = self.matrix.ravel()
        self.alerts = self.tp + self.fp
        self.base = self.df.loc[self.fraud, "Amount"].sum()
        self.missed = self.df.loc[self.fraud & ~self.flag, "Amount"].sum()
        self.cost = self.missed + self.fp * self.fac
        self.savings = self.base - self.cost
        self.recall = self.tp / self.fraud.sum()
        self.precision = self.tp / self.alerts if self.alerts else None

    def matrix_table(self):
        return pd.DataFrame(self.matrix, index=["Actual legitimate", "Actual fraud"],
                            columns=["Passed", "Flagged"])
