"""Run with streamlit run dashboard/app.py from the project root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import MODELS_DIR, PROCESSED_DIR
from src.evaluate import cost_curve
from src.model import load_model, split_xy

st.set_page_config(page_title="Fraud | Portfolio review", layout="wide")
navy, teal, red, amber = "#173959", "#087F76", "#BE4051", "#CB781C"
st.markdown("""
<style>
.block-container{padding-top:3.8rem;max-width:1440px}
[data-testid=stMetric]{background:white;border:1px solid #dae4ed;border-radius:14px;padding:14px 18px}
[data-testid=stMetricValue]{color:#08756d;font-weight:650}
.banner{background:linear-gradient(110deg,#102943,#105466);padding:24px 30px;border-radius:18px;color:white}
.banner strong{font-size:2rem;letter-spacing:-.8px}
.banner small{color:#89e5d1;letter-spacing:2px;font-weight:700}
</style>
<div class="banner"><small>RISK ANALYTICS &nbsp; / &nbsp; CREDIT CARDS</small><br>
<strong>Fraud & financial impact</strong><br>
Track losses, review alerts and test the cost of intervention.</div>
""", unsafe_allow_html=True)


@st.cache_data
def scored(split, versions):
    model, meta = load_model()
    data = pd.read_csv(PROCESSED_DIR / f"{split}.csv")
    x, _, _ = split_xy(data, meta["feature_columns"])
    frame = data[["Amount", "Class", "hour"]].copy()
    frame["Score"] = model.predict_proba(x)[:, 1]
    frame["hour"] = frame.hour.astype(int)
    return frame, meta


def chart(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=108, r=25, t=12, b=55),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color=navy, showlegend=False)
    fig.update_yaxes(gridcolor="#dbe4eb")
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def cards(items):
    for col, (title, value) in zip(st.columns(len(items)), items):
        col.metric(title, value)


view = st.radio("Analysis", ["Executive overview", "Exposure patterns", "Cost simulator"],
                horizontal=True, label_visibility="collapsed")
sim = view == "Cost simulator"
parts = ["val"] if sim else (["test"] if view == "Executive overview" else ["train", "val", "test"])
frames = []
try:
    for part in parts:
        paths = [MODELS_DIR / "best_model.joblib", MODELS_DIR / "best_model.json",
                 PROCESSED_DIR / f"{part}.csv"]
        frame, meta = scored(part, tuple(p.stat().st_mtime_ns for p in paths))
        frames.append(frame)
except FileNotFoundError:
    st.error("Run python -m src.model from the project folder, then refresh.")
    st.stop()

df = pd.concat(frames, ignore_index=True)
if view == "Exposure patterns":
    st.caption("All deduplicated transactions • Descriptive analysis only • Relative hour starts at the first observation.")
    a, b = st.columns(2)
    hours = a.slider("Relative hour", 0, 23, (0, 23))
    maximum = int(np.ceil(df.Amount.max()))
    bounds = b.slider("Transaction amount", 0, maximum, (0, maximum))
    df = df[df.hour.between(*hours) & df.Amount.between(*bounds)].copy()
    if df.empty:
        st.info("No transactions match these filters. Widen the range.")
        st.stop()
    df["Exposure"] = df.Amount * df.Class
    cards([("Transactions", f"{len(df):,}"), ("Frauds", f"{df.Class.sum():,}"),
           ("Fraud rate", f"{df.Class.mean():.3%}"), ("Fraud value", f"{df.Exposure.sum():,.2f}")])
    df["Band"] = pd.cut(df.Amount, [0, 10, 50, 100, 500, np.inf], right=False,
                        labels=["Under 10", "10 to <50", "50 to <100", "100 to <500", "500+"])
    left, right = st.columns(2)
    for col, key, title in [(left, "hour", "Activity by relative hour"), (right, "Band", "Fraud value by amount")]:
        grouped = df.groupby(key, observed=True).agg(Transactions=("Class", "size"),
                    Frauds=("Class", "sum"), Value=("Exposure", "sum")).reset_index()
        grouped["Rate (%)"] = 100 * grouped.Frauds / grouped.Transactions
        with col:
            st.subheader(title)
            chart(px.bar(grouped, x=key, y="Transactions" if key == "hour" else "Value",
                         color_discrete_sequence=[navy if key == "hour" else teal],
                         hover_data={"Frauds": True, "Rate (%)": ":.3f", "Value": ":,.2f"}))
    st.dataframe(grouped, hide_index=True)
    st.caption("Bands include their lower bound. Values use dataset monetary units.")
    st.stop()

fac, threshold = meta["false_alarm_cost"], meta["threshold"]
if sim:
    st.caption(f"Validation only • {len(df):,} transactions • Changes here leave the saved policy untouched.")
    left, right = st.columns(2)
    fac = left.slider("False alarm cost", 1, 200, int(fac))
    curve = cost_curve(df.Class, df.Score, df.Amount, fac)
    best = curve.loc[curve.cost.idxmin()]
    threshold = right.slider("Score cutoff", .005, .995, round(float(best.threshold), 3), .005, format="%.3f")
    st.caption(f"Lowest cost on the validation grid at {best.threshold:.3f} • {int(best.flagged)} alerts • {best.cost:,.2f} units")
else:
    st.caption(f"Held-out test • {len(df):,} transactions • {meta['model_name'].replace('_',' ')} • Fixed cutoff {threshold:.3f} • {fac:g} units per false alarm")

flag = df.Score >= threshold
fraud = df.Class.eq(1)
caught = int((flag & fraud).sum())
fp = int((flag & ~fraud).sum())
base = df.loc[fraud, "Amount"].sum()
missed = df.loc[fraud & ~flag, "Amount"].sum()
cost = missed + fp * fac
cards([("Net savings (units)", f"{base-cost:,.2f}"), ("Cost reduction", f"{1-cost/base:.1%}"),
       ("Frauds caught", f"{caught} / {fraud.sum()}"), ("False alarms", f"{fp:,}")])
left, right = st.columns([1.55, 1])
with left:
    if sim:
        st.subheader("Cost by score cutoff")
        fig = px.line(curve, x="threshold", y="cost", color_discrete_sequence=[teal], hover_data=["flagged"])
        fig.add_vline(x=threshold, line_dash="dot", line_color=navy)
        fig.add_scatter(x=[threshold], y=[cost], mode="markers", marker=dict(size=11, color=red))
        fig.add_hline(y=base, annotation_text="No review", line_dash="dash", line_color=amber)
        chart(fig)
    else:
        st.subheader("Where the cost goes")
        values = pd.DataFrame({"Item": ["No review", "With model", "Missed fraud", "False alarms"],
                               "Units": [base, cost, missed, fp * fac]})
        fig = px.bar(values, y="Item", x="Units", orientation="h", text_auto=",.2f",
                     color="Item", color_discrete_sequence=[navy, teal, red, amber])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, base*1.3], title=None)
        fig.update_yaxes(autorange=True, title=None)
        chart(fig, 245)
        st.caption("With model = missed fraud + false alarm costs.")
with right:
    st.subheader("Review workload")
    with st.container(border=True):
        st.markdown(f"**{flag.sum():,} alerts** across {len(df):,} transactions")
        precision = caught / flag.sum() if flag.sum() else 0
        st.progress(float(precision), text=f"Precision · {precision:.1%} of alerts were fraud" if flag.sum() else "Precision unavailable")
        st.progress(float(caught / fraud.sum()), text=f"Recall · {caught / fraud.sum():.1%} of frauds caught")
        st.write(f"{fraud.sum()-caught} missed frauds worth **{missed:,.2f}**")
        st.write(f"Total simulated cost **{cost:,.2f}**")
st.caption("Assumes every flagged fraud is fully prevented and only false alarms incur review costs. Scores rank risk and are uncalibrated.")
with st.expander("Review individual transactions and confusion matrix"):
    st.dataframe(pd.DataFrame([[int((~flag & ~fraud).sum()), fp], [int((~flag & fraud).sum()), caught]],
                 index=["Legitimate", "Fraud"], columns=["Passed", "Flagged"]))
    options = {"Alerts": flag, "Missed fraud": fraud & ~flag, "False alarms": flag & ~fraud}
    choice = st.selectbox("Cases", list(options))
    cases = df.loc[options[choice]].sort_values("Score", ascending=False).rename(
        columns={"hour":"Relative hour", "Class":"Actual fraud"})
    st.dataframe(cases.head(100), hide_index=True)
    st.caption("Up to 100 cases, highest score first. Actual labels are shown for retrospective review.")
