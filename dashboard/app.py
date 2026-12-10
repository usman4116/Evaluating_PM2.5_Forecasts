"""Punjab PM2.5 research dashboard (historical, not a live forecasting service)."""

from pathlib import Path
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from evidence import (ALL, ALL_SITES, CITIES, COMMON_BASE, ENSEMBLE, HORIZONS, LGBM_GFS,
                      LGBM_HISTORY, MONTH_MEDIAN, OBS, PERSIST, ROOT, SEVERE, UNITS, WB,
                      load_evidence, score, station_interval, subset)

INK, TEAL, BLUE, OCHRE, MUTED = "#152c37", "#087c69", "#386793", "#9a521f", "#536b74"
GRID = "#dce8e4"
PAGES = ("Overview", "Seven-city audit", "Station model")
STATION_MODELS = {
    LGBM_GFS: ("LightGBM + weather", TEAL),
    PERSIST: ("Reuse last reading", OCHRE),
    LGBM_HISTORY: ("LightGBM without weather", BLUE),
    MONTH_MEDIAN: ("Typical station month", MUTED),
}

st.set_page_config(page_title="Punjab PM₂.₅ | Forecast evidence", page_icon="📊",
                   layout="wide", initial_sidebar_state="collapsed")


@st.cache_data(show_spinner=False)
def read_data():
    return load_evidence()


def lead_name(n):
    return f"{n} day" + ("s" if n != 1 else "")


def style(fig, *, height=320):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(color=INK, size=13, family="Arial, sans-serif"), height=height,
        margin=dict(l=16, r=22, b=16, t=32),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK),
        legend=dict(orientation="h", y=1.11, x=0, font=dict(size=11)),
    )
    fig.update_xaxes(automargin=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False)
    return fig


def plot(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "scrollZoom": False})


def bar_chart(rows, axis, *, maximum=None, percent=False, height=245):
    """Horizontal, directly labelled comparison; zero-based for fair comparison."""
    labels, values, colors = zip(*rows, strict=True)
    labels = list(labels)
    suffix = "%" if percent else ""
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:.1f}%" if percent else f"{v:.2f}" for v in values],
        textposition="outside", cliponaxis=False,
        hovertemplate=f"%{{y}}: %{{x:.2f}}{suffix}<extra></extra>",
    ))
    style(fig, height=height)
    fig.update_layout(showlegend=False, bargap=.46, margin=dict(l=18, r=38, b=16, t=12))
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], showgrid=False)
    fig.update_xaxes(title=axis, range=[0, maximum or max(values) * 1.19 or 1],
                     ticksuffix=suffix)
    return fig


def station_lead_chart(data):
    fig = go.Figure()
    leads = [lead_name(h) for h in HORIZONS]
    for col in (LGBM_GFS, PERSIST):
        label, color = STATION_MODELS[col]
        vals = [score(subset(data["station"], h), col).mae for h in HORIZONS]
        fig.add_bar(name=label, x=leads, y=vals, marker_color=color,
                    hovertemplate=f"%{{x}} · %{{y:.2f}} {UNITS}<extra>%{{fullData.name}}</extra>")
    style(fig, height=245)
    fig.update_layout(barmode="group", margin=dict(l=15, r=14, b=12, t=42))
    fig.update_yaxes(title=f"Average error ({UNITS})", rangemode="tozero")
    return fig


def headline():
    st.html(Path(__file__).with_name("styles.css"))
    st.html(
        '<header class="hero"><div class="kicker">Punjab, Pakistan · Air-quality research</div>'
        '<div class="hero-title" role="heading" aria-level="1">How well did the PM₂.₅ forecasts work?</div>'
        '<p>Compare modeled estimates and ground readings, then see how a station-trained model '
        'performed during a separate smog season.</p></header>'
    )


def section(kicker, title, detail):
    st.html(f'<div class="section-kicker">{kicker}</div>')
    st.subheader(title)
    st.caption(detail)


def overview(data):
    matched = subset(data["city"], 1)
    old_ground, old_proxy = score(matched, ENSEMBLE), score(matched, ENSEMBLE, WB)
    next_day = subset(data["station"], 1)
    la_share = next_day.city.eq("Lahore").mean() * 100
    three_day = subset(data["station"], 3)
    weather, baseline = score(three_day, LGBM_GFS), score(three_day, PERSIST)
    st.info("Historical research only. No live forecasts, health advice, or smog alerts.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        section("Test A · Seven-city audit", "Same forecast. Different score.",
                f"Jan–Aug 2026 · {len(matched):,} matched next-day city-days")
        plot(bar_chart([("World Bank estimate", old_proxy.category_pct, BLUE),
                        ("Ground readings", old_ground.category_pct, TEAL)],
                       "Same pollution category", maximum=100, percent=True), "overview_audit")
        st.markdown(f"The original model caught **{old_ground.hits} of {old_ground.severe_n}** "
                    "severe measured city-days. Agreement with a modeled estimate did not imply "
                    "agreement with measurements.")
    with right, st.container(border=True):
        section("Test B · Station model", "The clearest gain was at three days.",
                "Oct 2025–Feb 2026 · One held-out smog season")
        plot(station_lead_chart(data), "overview_station")
        st.markdown(f"At three days, the weather model's average error was **{weather.mae:.2f} {UNITS}**, "
                    f"compared with **{baseline.mae:.2f} {UNITS}** for the simple baseline.")
    st.caption(f"The two tests use different targets, dates, and locations. About {la_share:.0f}% of "
               "next-day station-model comparisons came from Lahore. Do not compare the two accuracy "
               "percentages as a before-and-after improvement.")
    paper = ROOT / "output/pdf/punjab_pm25_final.pdf"
    if paper.is_file():
        st.download_button("Download research paper (PDF)", paper.read_bytes(), paper.name,
                           mime="application/pdf", on_click="ignore")


def filters(prefix, *, default_lead):
    a, b = st.columns([1.25, 1])
    with a:
        city = st.selectbox("City", (ALL, *CITIES), key=f"{prefix}_city")
    with b:
        lead = st.selectbox("Forecast lead", HORIZONS, index=HORIZONS.index(default_lead),
                            format_func=lead_name, key=f"{prefix}_lead")
    return city, lead


def scatter(frame, pred, key):
    extent = math.ceil(max(float(frame[OBS].max()), float(frame[pred].max()), SEVERE) * 1.07 / 25) * 25
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, x1=extent, y0=0, y1=extent,
                  line=dict(dash="dash", color=MUTED, width=1), layer="below")
    if extent > SEVERE:
        fig.add_vline(x=SEVERE, line=dict(dash="dot", color=OCHRE, width=1.2))
        fig.add_hline(y=SEVERE, line=dict(dash="dot", color=OCHRE, width=1.2))
    for f, label, color in (
        (frame.loc[frame[OBS].lt(SEVERE)], "Below severe cutoff", TEAL),
        (frame.loc[frame[OBS].ge(SEVERE)], "Measured severe", OCHRE),
    ):
        if not f.empty:
            name = f["Station"] if "Station" in f else f["city"]
            hover = list(zip(name, f["target_date"].dt.strftime("%d %b %Y"), strict=True))
            fig.add_trace(go.Scattergl(
                x=f[OBS], y=f[pred], mode="markers", name=label, customdata=hover,
                marker=dict(size=6, opacity=.57, color=color),
                hovertemplate=f"%{{customdata[0]}} · %{{customdata[1]}}<br>Measured %{{x:.1f}} {UNITS}"
                              f"<br>Forecast %{{y:.1f}} {UNITS}<extra></extra>",
            ))
    style(fig, height=350)
    fig.update_xaxes(title=f"Ground reading ({UNITS})", range=[0, extent])
    fig.update_yaxes(title=f"Forecast ({UNITS})", range=[0, extent])
    plot(fig, key)
    st.caption("Dashed diagonal: perfect agreement. Dotted lines: the study’s severe cutoff.")


def export_rows(frame, slug):
    with st.expander("Inspect and download matched rows"):
        frame = frame.sort_values(["target_date", "city"])
        st.caption("Concentrations are in µg/m³. Forecasts are scored against the target date, "
                   "not the earlier reference date.")
        st.dataframe(frame, hide_index=True, width="stretch", height=275)
        st.download_button("Download these rows (CSV)", frame.to_csv(index=False, date_format="%Y-%m-%d"),
                           file_name=f"{slug}.csv", mime="text/csv", on_click="ignore")


def audit(data):
    section("Test A · Jan–Aug 2026", "How the original forecasts scored",
            "The frozen ensemble was trained on World Bank estimates. Each forecast below is "
            "compared with both the modeled estimate and measured city mean on the same city-day.")
    city, lead = filters("audit", default_lead=1)
    matched = subset(data["city"], lead, city)
    paired = subset(data["common"], lead, city)
    if matched.empty:
        st.warning("No matched city-days for these filters.")
        return
    measured, proxy = score(matched, ENSEMBLE), score(matched, ENSEMBLE, WB)
    a, b, c = st.columns(3)
    a.metric("Category match · World Bank", f"{proxy.category_pct:.1f}%")
    b.metric("Category match · ground", f"{measured.category_pct:.1f}%")
    c.metric("Matched city-days", f"{measured.n:,}")
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Forecasts versus ground readings")
        scatter(matched, ENSEMBLE, "audit_scatter")
    with right:
        st.subheader("Severe observed city-days")
        if measured.severe_n:
            st.metric("Detected", f"{measured.hits:,} of {measured.severe_n:,}")
        else:
            st.info("No severe measured city-days in this selection.")
        st.caption(f"{measured.misses:,} missed · {measured.false_alarms:,} false alarms "
                   f"at the study cutoff of {SEVERE:g} {UNITS}.")
        if not paired.empty:
            comparison = score(paired, ENSEMBLE)
            baseline = score(paired, COMMON_BASE)
            st.markdown("**Could the model beat the last reading?**")
            st.write(f"On {len(paired):,} city-days with the same stations at both dates, the "
                     f"ensemble’s average error was **{comparison.mae:.2f} {UNITS}**; "
                     f"reusing the measured value gave **{baseline.mae:.2f} {UNITS}**.")
        st.caption(f"All matched city-days: ensemble average error {measured.mae:.2f} {UNITS}.")
    export_rows(matched, f"seven-city-audit-{lead}d")


def station_coverage(frame):
    rows = []
    for city in CITIES:
        f = frame.loc[frame.city.eq(city)]
        rows.append({"City": city, "Pairs": len(f), "Sites": f.station_id.nunique(),
                     "Dates with matches": f.target_date.nunique()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def station_model(data):
    section("Test B · Oct 2025–Feb 2026", "How the station-trained model scored",
            "LightGBM used earlier station readings, with and without archived weather forecasts. "
            "The test season was not used to train the model.")
    city, lead = filters("station", default_lead=3)
    city_frame = subset(data["station"], lead, city)
    all_lead = subset(data["station"], lead)
    if city_frame.empty:
        st.warning(f"No eligible station-day pairs for {city} at this lead. This is missing "
                   "evidence, not zero accuracy.")
        st.subheader("Coverage at this lead")
        station_coverage(all_lead)
        return
    stations = (city_frame[["station_id", "Station", "city"]].drop_duplicates()
                .sort_values(["city", "Station", "station_id"]))
    names = dict(zip(stations.station_id, stations.city + " · " + stations.Station, strict=True))
    if "station_site" in st.session_state and st.session_state["station_site"] not in (ALL_SITES, *names):
        st.session_state["station_site"] = ALL_SITES
    site = st.selectbox("Station", (ALL_SITES, *names),
                        format_func=lambda value: names.get(value, value), key="station_site")
    frame = subset(data["station"], lead, city, site)
    model, baseline = score(frame, LGBM_GFS), score(frame, PERSIST)
    if len(frame) < 30:
        st.warning(f"Only {len(frame)} matched station-day(s). These scores are descriptive, "
                   "not a reliable estimate for this selection.")
    a, b, c = st.columns(3)
    a.metric("Category match", f"{model.category_pct:.1f}%",
             help="Forecast and measured value fall in the same pollution category.")
    b.metric("Average absolute error", f"{model.mae:.2f} {UNITS}")
    c.metric("Matched station-days", f"{len(frame):,}")
    st.caption(f"Simple baseline on these same rows: {baseline.category_pct:.1f}% category match "
               f"and {baseline.mae:.2f} {UNITS} average error.")
    if city == ALL and site == ALL_SITES:
        low, high = station_interval(data, lead)
        difference = model.mae - baseline.mae
        desc = ("The interval favors the weather model." if high < 0 else
                "The interval favors the simple baseline." if low > 0 else
                "The interval includes zero, so the test does not establish a clear advantage.")
        st.info(f"Model minus baseline error: **{difference:+.2f} {UNITS}**. "
                f"95% paired interval: **{low:+.2f} to {high:+.2f} {UNITS}**. {desc}")
        share = frame.city.eq("Lahore").mean() * 100
        st.caption(f"Lahore supplied {share:.1f}% of matches at this lead.")
    left, right = st.columns([1.32, 1])
    with left:
        st.subheader("Compare against the baselines")
        model_rows = [(label, score(frame, col).mae, color)
                      for col, (label, color) in STATION_MODELS.items()]
        plot(bar_chart(model_rows, f"Average absolute error ({UNITS})", height=290), "station_compare")
    with right:
        st.subheader("Severe observed station-days")
        st.write(f"**Weather model:** {model.hits:,} detected, {model.misses:,} missed, "
                 f"{model.false_alarms:,} false alarms.")
        st.write(f"**Simple baseline:** {baseline.hits:,} detected, {baseline.misses:,} missed, "
                 f"{baseline.false_alarms:,} false alarms.")
        st.caption(f"{model.severe_n:,} measured cases at or above {SEVERE:g} {UNITS} in this selection.")
    with st.expander("Show forecast scatter plot"):
        scatter(frame, LGBM_GFS, "station_scatter")
    with st.expander("Show coverage for all seven candidate cities"):
        station_coverage(all_lead)
    export_rows(frame, f"station-smog-season-{lead}d")


def definitions():
    with st.expander("What the terms mean"):
        st.markdown(
            "- **PM₂.₅** is fine particulate matter. Concentrations are in micrograms per cubic meter (µg/m³).\n"
            "- **Forecast lead** is the number of calendar days from the last input day to the day predicted.\n"
            "- **Category match** means forecast and reference fell in the same 2024 U.S. EPA PM₂.₅ "
            "concentration band. It is not the accuracy of the numerical concentration.\n"
            "- **Average absolute error (MAE)** is the average size of the concentration miss. Lower is better.\n"
            "- **Reuse last reading (persistence)** uses the reference-day measurement unchanged.\n"
            "- **GFS** is the Global Forecast System. These are archived weather forecasts, not live inputs.\n"
            "- **Severe** here means at least 125.5 µg/m³. It is a study threshold, not a local warning."
        )
    st.caption("Sources: World Bank daily PM₂.₅ estimates · Pakistan Air Quality Initiative / Hawanama "
               "community sensors (CC BY 4.0) · archived GFS from Open-Meteo. No live API calls.")


def main():
    headline()
    page = st.radio("View", PAGES, horizontal=True, key="page", label_visibility="collapsed")
    try:
        data = read_data()
    except FileNotFoundError:
        st.error("The bundled study data are missing. Keep the dashboard and reports folders together "
                 "inside the final package.")
        return
    if page == PAGES[0]:
        overview(data)
    elif page == PAGES[1]:
        audit(data)
    else:
        station_model(data)
    definitions()


if __name__ == "__main__":
    main()
