"""Financial impact, descriptive exposure and validation scenarios."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.policy import LOCAL, Policy, exposure_data, scored
from dashboard.snapshot import exposure_report, reports, validation_curve
from dashboard.ui import BLUE, NAVY, TEAL, cards, chart, header, insight
from src.config import PROCESSED_DIR
from src.evaluate import cost_curve

DISCLAIMER = "Simulated estimates in dataset units. No realised savings were measured."


def summary(p):
    cards([
        ("savings", "Simulated savings", f"{p.savings:,.2f}", "Fraud value less missed losses and false-alarm costs, in dataset units."),
        ("percent", "Cost reduction", f"{p.savings/p.base:.1%}", "Simulated savings divided by the cost of passing all transactions."),
        ("verified", "Frauds caught", f"{p.tp} / {p.frauds}", "Flagged frauds out of all confirmed frauds in this sample."),
        ("notifications", "False alarms", f"{p.fp:,}", "Legitimate transactions that would have been flagged."),
    ])


def workload(p):
    st.subheader("Review workload")
    st.markdown(f"**{p.alerts:,} alerts** across {p.rows:,} transactions")
    label = f"Precision  ·  {p.precision:.1%}" if p.alerts else "Precision unavailable without alerts"
    st.progress(float(p.precision or 0), text=label)
    st.progress(float(p.recall), text=f"Recall  ·  {p.recall:.1%}")
    st.caption(f"{p.fn} missed frauds worth {p.missed:,.2f} units")
    st.markdown(f"Simulated cost &nbsp; **{p.cost:,.2f}**")


def cases(p):
    if not LOCAL:
        with st.expander("Review cases by amount band and confusion matrix"):
            st.dataframe(p.matrix_table())
            choice = st.selectbox("Cases", ["Alerts", "Missed fraud", "False alarms"])
            st.dataframe(p.bands[["Amount band", choice]], hide_index=True)
            st.caption("Public portfolio · grouped counts only. Amount bands include the lower bound.")
        return
    with st.expander("Review individual transactions and confusion matrix"):
        st.dataframe(p.matrix_table())
        groups = {"Alerts": p.flag, "Missed fraud": p.fraud & ~p.flag,
                  "False alarms": p.flag & ~p.fraud}
        choice = st.selectbox("Cases", list(groups))
        selected = p.df.loc[groups[choice]].nlargest(100, "Score")
        st.dataframe(selected.rename(columns={"hour": "Hour within 24h window",
                                               "Class": "Actual fraud"}), hide_index=True)
        st.caption("Up to 100 records by descending score. Hour 0 starts at elapsed hour 0 or 24.")


def overview():
    p = Policy("test")
    header("Executive overview", "Fixed policy   /   Held-out test",
           f"Weighted XGBoost  ·  Cutoff {p.cut:.3f}  ·  {p.fac:g} units per false alarm.  {DISCLAIMER}")
    summary(p)
    left, right = st.columns([1.55, 1])
    with left, st.container(border=True):
        st.subheader("From fraud exposure to simulated cost")
        values = [p.base, p.missed - p.base, p.fp * p.fac, p.cost]
        fig = go.Figure(go.Waterfall(
            x=["No review", "Caught<br>value", "False<br>alarms", "Final cost"],
            y=values, measure=["absolute", "relative", "relative", "total"],
            text=[f"{x:,.2f}" for x in values], textposition="outside", cliponaxis=False,
            connector={"line": {"color": "#96acbc", "dash": "dot"}},
            totals={"marker": {"color": NAVY}}, decreasing={"marker": {"color": TEAL}},
            increasing={"marker": {"color": BLUE}}, hovertemplate="%{x} · %{text}<extra></extra>"))
        fig.update_yaxes(range=[0, p.base * 1.22], tickformat="~s")
        chart(fig, 255)
        st.caption("Assumes full prevention of flagged fraud and charges only for false alarms.")
    with right, st.container(border=True):
        workload(p)
    top = p.largest_four
    insight(f"The four largest misses account for {top/p.missed:.1%} of missed value.",
            "Review those cases with fraud analysts. Test any extra high-value rule on fresh data.")
    cases(p)


def reset(*keys):
    for key in keys:
        st.session_state.pop(key, None)


def exposure():
    paths = tuple(PROCESSED_DIR / f"{s}.csv" for s in ("train", "val", "test"))
    df = exposure_data(paths, tuple(p.stat().st_mtime_ns for p in paths)) if LOCAL else exposure_report()
    header("Exposure patterns", "Descriptive analysis   /   All cleaned transactions",
           "Hour 0 begins at the first record and repeats after 24 hours. Both windows combine matching hours. Local clock time is unknown.")
    with st.container(border=True):
        a, b, c = st.columns(3)
        window = a.selectbox("Elapsed window", ["Both windows", "First 24 hours", "Second 24 hours"], key="window")
        hours = b.slider("Hour within each window", 0, 23, (0, 23), key="hours")
        maximum = int(np.ceil(df.Amount.max()))
        bounds = c.slider("Amount in units", 0, maximum, (0, maximum), key="bounds")
        st.button("Reset filters", icon=":material/refresh:", on_click=reset, args=("window", "hours", "bounds"))
    if window != "Both windows":
        df = df[df.Window == (1 if window == "First 24 hours" else 2)]
    df = df[df.hour.between(*hours) & df.Amount.between(*bounds)].copy()
    if df.empty:
        st.info("No matching records. Reset filters to restore the full sample.")
        return
    volume = df.Transactions.sum()
    total = df.Exposure.sum()
    cards([("receipt_long", "Transactions", f"{volume:,}", "Rows matching all filters."),
           ("flag", "Frauds", f"{df.Class.sum():,}", "Confirmed fraud labels in this selection."),
           ("percent", "Fraud rate", f"{df.Class.sum()/volume:.3%}", "Frauds divided by selected transactions."),
           ("payments", "Fraud value", f"{total:,.2f}", "Sum of observed fraud amounts in dataset units.")])
    df["Band"] = pd.cut(df.Amount, [0, 10, 50, 100, 500, np.inf], right=False,
                        labels=["Under 10", "10–<50", "50–<100", "100–<500", "500+"])
    left, right = st.columns(2)
    for col, key, title in [(left, "hour", "Transactions by relative hour"), (right, "Band", "Fraud value by amount band")]:
        grouped = df.groupby(key, observed=True).agg(Transactions=("Transactions", "sum"),
                    Frauds=("Class", "sum"), Value=("Exposure", "sum")).reset_index()
        grouped["Rate (%)"] = 100 * grouped.Frauds / grouped.Transactions
        with col, st.container(border=True):
            st.subheader(title)
            hover = "%{x} · %{y:,.2f}<br>%{customdata[0]:,} frauds · %{customdata[1]:.3f}%<extra></extra>"
            data = dict(x=grouped[key], customdata=grouped[["Frauds", "Rate (%)"]], hovertemplate=hover)
            if key == "hour":
                fig = go.Figure(go.Scatter(**data, y=grouped.Transactions, mode="lines+markers",
                                           fill="tozeroy", line_color=BLUE))
                fig.update_xaxes(title="Elapsed hour within window", tickformat="d", dtick=max(1,(hours[1]-hours[0])//6))
            else:
                fig = go.Figure(go.Bar(**data, y=grouped.Value, marker_color=TEAL))
                fig.update_xaxes(title="Amount in units")
            chart(fig, 260)
    if total:
        top = grouped.loc[grouped.Value.idxmax()]
        insight(f"The {top.Band} band contributes {top.Value/total:.1%} of selected fraud value across {int(top.Frauds)} frauds.",
                "Compare both windows separately before prioritising this band for manual review.")
    else:
        insight("This selection has zero recorded fraud value.", "Widen the sample before estimating loss exposure.")
    with st.expander("Amount band breakdown"):
        st.dataframe(grouped, hide_index=True)


def simulator():
    if LOCAL:
        df, meta = scored("val")
        rows = len(df)
    else:
        meta = reports()
        rows = meta["val"]["rows"]
    header("Cost simulator", "Policy exploration   /   Validation only",
           f"{rows:,} validation records. The fixed test policy stays unchanged. {DISCLAIMER}")
    with st.container(border=True):
        a, b = st.columns(2)
        fac = a.slider("Cost per false alarm", 1, 200, int(meta["false_alarm_cost"]),
                       key="fac", on_change=reset, args=("cutoff",))
        curve = cost_curve(df.Class, df.Score, df.Amount, fac) if LOCAL else validation_curve(fac)
        best = curve.loc[curve.cost.idxmin()]
        cut = b.slider("Score cutoff", .005, .995, round(float(best.threshold), 3),
                       .005, format="%.3f", key="cutoff")
        st.button("Reset scenario", icon=":material/refresh:", on_click=reset, args=("fac", "cutoff"))
        st.caption("Changing the false-alarm cost selects the cheapest validation cutoff on the grid. Adjust the cutoff to explore alternatives.")
    p = Policy("val", (fac, cut))
    summary(p)
    left, right = st.columns([1.55, 1])
    with left, st.container(border=True):
        st.subheader("Simulated cost by score cutoff")
        fig = go.Figure(go.Scatter(x=curve.threshold, y=curve.cost, line_color=TEAL,
                        customdata=curve.flagged, hovertemplate="Cutoff %{x:.3f}<br>%{y:,.2f} units · %{customdata} alerts<extra></extra>"))
        fig.add_hline(y=p.base, annotation_text="No review", line_dash="dot", line_color=BLUE)
        fig.add_vline(x=cut, line_dash="dash", line_color=NAVY)
        fig.add_scatter(x=[cut], y=[p.cost], mode="markers", marker=dict(size=11, color=NAVY))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Score cutoff")
        chart(fig, 270)
    with right, st.container(border=True):
        workload(p)
    insight(f"At {fac} units per false alarm, cutoff {best.threshold:.3f} minimises grid cost at {best.cost:,.2f} units with {int(best.flagged)} alerts.",
            f"Check review capacity against that volume. Your selection changes workload by {p.alerts-int(best.flagged):+,} alerts.")
    cases(p)
