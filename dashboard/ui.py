"""Shared presentation for the portfolio dashboard."""
import streamlit as st

NAVY = "#163553"
TEAL = "#087C74"
BLUE = "#4274A1"
PAGES = {
    "Executive overview": "dashboard",
    "Exposure patterns": "query_stats",
    "Cost simulator": "tune",
    "Model performance": "monitoring",
    "Methodology": "menu_book",
}


def navigation():
    st.html("""
    <style>
    .stMainBlockContainer {max-width:1480px;padding:4rem 3.5vw 3rem}
    [data-testid=stSidebar] {background:#102b46;color:white}
    [data-testid=stSidebar] button {justify-content:flex-start;min-height:2.8rem;
        color:white;border:none;border-radius:10px}
    [data-testid=stSidebar] button[kind=secondary] {background:transparent}
    [data-testid=stSidebar] button[kind=secondary]:hover {background:#1d4261}
    [data-testid=stSidebar] hr {border-color:#345069}
    .brand {color:#89e5d1;font-size:.74rem;letter-spacing:.14em;font-weight:750}
    .credit {color:#c7d8e8;font-size:.88rem;line-height:1.6}
    .eyebrow {color:#08756d;letter-spacing:.12em;font-weight:750;font-size:.75rem}
    [data-testid=stMetric], [data-testid=stVerticalBlockBorderWrapper] {
        background:white;border-radius:14px}
    [data-testid=stMetric] {border:1px solid #dbe6ef;padding:1rem;
        box-shadow:0 3px 9px #18395506;height:100%}
    [data-testid=stMetricValue] {font-size:clamp(1.28rem,2vw,2rem);font-weight:680;
        font-variant-numeric:tabular-nums;color:#103553}
    [data-testid=stMetricLabel] p {font-weight:550;color:#385673}
    [data-testid=stMetricLabel] [data-testid=stIconMaterial] {color:#087c74}
    .stMain h1 {font-size:clamp(1.8rem,3vw,2.4rem);letter-spacing:-.035em;padding:0}
    .stMain h3 {font-size:1.12rem;padding:.15rem 0}
    .stMain [data-testid=stCaptionContainer],.stMain [data-testid=stCaptionContainer] p,
    .stMain [data-testid=stCaptionContainer] * {color:#415b73!important}
    .stMain [data-testid=stVerticalBlock][class*="border"] {background:white}
    [data-testid=stSidebar] [data-testid=stButton] button > div {
        justify-content:flex-start;width:100%;padding-left:.65rem}
    [data-testid=stSidebar] [data-testid=stButton] button {padding-left:1.05rem}
    .advice {padding:1rem 1.2rem;border-left:4px solid #087c74;border-radius:8px;
        background:#e2f4f1;color:#173955;line-height:1.55}
    @media(max-width:760px){.stMainBlockContainer{padding:4rem 1rem 2rem}
        [data-testid=stMetric]{padding:.75rem}}
    </style>""")
    st.session_state.setdefault("page", next(iter(PAGES)))
    with st.sidebar:
        st.html('<div class="brand">CARD RISK &nbsp; / &nbsp; ANALYTICS</div>')
        st.subheader("Fraud intelligence")
        st.divider()
        for name, icon in PAGES.items():
            st.button(name, icon=f":material/{icon}:", width="stretch",
                      type="primary" if name == st.session_state.page else "secondary",
                      on_click=select_page, args=(name,))
        st.divider()
        st.html('<div class="credit"><b>Racheal Dandara</b><br>Personal data science portfolio project</div>')
    return st.session_state.page


def select_page(name):
    st.session_state.page = name


def header(page, scope, description):
    st.html(f'<div class="eyebrow">{scope.upper()}</div>')
    st.title(page)
    st.caption(description)


def insight(finding, action):
    st.html(f'<div class="advice"><b>Finding</b> &nbsp; {finding}<br>'
            f'<b>Recommendation</b> &nbsp; {action}</div>')


def cards(items):
    # Two pairs wrap independently at narrow widths.
    for pair, group in zip(st.columns(2), (items[:2], items[2:])):
        with pair:
            for col, (icon, title, value, hint) in zip(st.columns(2), group):
                col.metric(f":material/{icon}: {title}", value, help=hint)


def chart(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=12, r=18, t=20, b=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=NAVY, size=13), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=-.25, x=0, font_size=11))
    fig.update_xaxes(automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, gridcolor="#e0e8ef", zeroline=False)
    st.plotly_chart(fig, theme=None, width="stretch",
                    config={"displayModeBar": False, "responsive": True})
