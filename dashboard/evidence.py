"""Model evidence and portfolio methodology."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

from dashboard.policy import Policy
from dashboard.ui import BLUE, NAVY, TEAL, cards, chart, header, insight
from src.config import FIG_DIR

NAMES = {"xgb_weighted": "Weighted XGBoost", "xgb_smote": "XGBoost + SMOTE",
         "logreg_smote": "Logistic + SMOTE", "logreg_balanced": "Balanced logistic"}


def performance():
    header("Model performance", "Model evidence   /   Selection and evaluation",
           "Validation determined the model and cutoff. Test metrics describe the frozen policy. All financial comparisons are simulated.")
    test, val = Policy("test"), Policy("val")
    report = pd.read_csv(FIG_DIR.parent / "validation.csv")
    curves = json.loads((FIG_DIR.parent / "validation_curves.json").read_text())
    cards([("target", "Test precision", f"{test.precision:.1%}", "Share of alerts confirmed as fraud."),
           ("radar", "Test recall", f"{test.recall:.1%}", "Share of labelled frauds that were flagged."),
           ("analytics", "Test AP", f"{average_precision_score(test.fraud, test.df.Score):.3f}", "Average precision across changes in recall."),
           ("show_chart", "Test ROC AUC", f"{roc_auc_score(test.fraud, test.df.Score):.3f}", "Ranking of fraud versus legitimate transactions across cutoffs.")])
    with st.container(border=True):
        st.subheader("Model comparison · validation")
        st.caption("Each model uses its lowest-cost grid cutoff at 10 units per false alarm. AP means average precision.")
        table = report.copy()
        table.model = table.model.map(NAMES)
        table.columns = ["Model", "AP", "ROC AUC", "Cutoff", "Simulated cost", "Reduction"]
        table["Reduction"] = table["Reduction"].map("{:.1%}".format)
        st.dataframe(table.round(3), hide_index=True, width="stretch")
    left, right = st.columns([1.3, 1])
    with left, st.container(border=True):
        st.subheader("Precision–recall curves · validation")
        fig = go.Figure()
        for name, color, dash in zip(report.model, [TEAL, NAVY, BLUE, "#8672A3"], ["solid", "dash", "dot", "dashdot"]):
            points = curves[name]
            fig.add_scatter(x=points["recall"], y=points["precision"], name=NAMES[name],
                            mode="lines", line=dict(color=color, dash=dash, simplify=False),
                            hovertemplate="Recall %{x:.1%}<br>Precision %{y:.1%}<extra>%{fullData.name}</extra>")
        fig.update_xaxes(title="Recall", range=[0, 1.01], tickformat=".0%")
        fig.update_yaxes(title="Precision", range=[0, 1.02], tickformat=".0%")
        chart(fig, 390)
        st.caption("Select a legend entry to hide a curve. Higher precision means fewer false alarms at the same recall.")
    with right, st.container(border=True):
        st.subheader("Confusion matrices")
        st.caption(f"Weighted XGBoost · saved cutoff {test.cut:.3f}")
        for label, policy in (("Validation", val), ("Held-out test", test)):
            st.markdown(f"**{label}** · {len(policy.df):,} transactions")
            st.dataframe(policy.matrix_table(), width="stretch")
    gap = report.loc[report.roc_auc.idxmax(), "val_cost"] - report.val_cost.min()
    insight(f"Balanced logistic regression ranked highest by validation ROC AUC but cost {gap:,.2f} units more than weighted XGBoost.",
            "Track missed value and review workload alongside ranking metrics when comparing future models.")
    with st.container(border=True):
        st.subheader("SHAP · what influenced the scores?")
        mode = st.selectbox("Explanation", ["Feature importance", "Score direction", "One caught fraud"])
        figure, description = {
            "Feature importance": ("04_shap_importance", "V4, V14 and V8 contributed most on average by absolute SHAP value."),
            "Score direction": ("04_shap_summary", "Each dot is a case. Values to the right push the model output toward fraud. Colour represents feature value."),
            "One caught fraud": ("04_waterfall_caught_fraud", "The waterfall starts at the reference output and adds feature contributions for a correctly flagged fraud."),
        }[mode]
        st.write(description)
        st.image(str(FIG_DIR / (figure + ".png")), width=680)
        st.caption("Notebook 04 · 95 test frauds and 2,000 sampled legitimate transactions. The sample overrepresents fraud. Contributions explain model output, not causes or percentage-point changes in risk.")


def methodology():
    header("Methodology", "Research design   /   Personal data science portfolio project",
           "Racheal Dandara  ·  Credit card fraud detection  ·  Reproducible offline analysis")
    st.markdown("### How should a review team prioritise alerts?")
    st.write("Estimate the cost of missed fraud and customer interruptions, then compare policies under the same assumptions.")
    with st.container(border=True):
        st.subheader("01   Data and coverage")
        st.markdown("[ULB credit card fraud data on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions and 492 frauds. Removing 1,081 exact repeats excludes 19 fraud labels and 1,536.58 units of fraud value. Without transaction identifiers, some repeats could be genuine.")
        st.write("Time runs from 0 to 172,792 elapsed seconds. Relative hour is floor(Time / 3,600) modulo 24. Hour 2 combines elapsed hours 2 and 26 when both windows are selected. No local timestamps are available.")
    with st.container(border=True):
        st.subheader("02   Separate fitting, selection and reporting")
        st.dataframe(pd.DataFrame({"Sample": ["Training", "Validation", "Test"],
            "Rows": [170235, 56745, 56746], "Frauds": [284, 94, 95],
            "Purpose": ["Fit four pipelines", "Select model and cutoff", "Evaluate frozen policy"]}), hide_index=True)
        st.write("The stratified random split uses seed 42. Inputs include anonymised V1–V28, amount, log amount, a zero-amount indicator and relative hour. Raw elapsed time and the fraud label are excluded.")
        st.write("Logistic regression and XGBoost each use class weighting or SMOTE. Scaling and synthetic oversampling are fitted within training pipelines. SMOTE may interpolate binary indicators. The selected weighted model uses no synthetic rows.")
    with st.container(border=True):
        st.subheader("03   Simulated economics")
        st.markdown("**Cost = missed fraud value + legitimate alerts × cost per false alarm**")
        st.write("Savings compare this cost with passing every transaction. The original assumption is 10 dataset units per false alarm, full prevention of flagged fraud and no charge for a correct alert. No realised financial savings were observed.")
        st.write("The validation search compares 199 cutoffs from 0.005 to 0.995 in steps of 0.005. Scores at or above the cutoff trigger review. The selected 0.895 score is uncalibrated and cannot be read as an 89.5% probability.")
    insight("There are only 95 test frauds. One additional miss changes recall by about 1.05 percentage points. Both days appear in the random split.",
            "Evaluate on later dates and run a monitored pilot to measure review time, prevention rates and customer impact before deployment.")
    st.caption("Portfolio evidence reflects the published notebook run. Rebuild the analysis, comparison curves and explanation figures together if the data or model changes.")
