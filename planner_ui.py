"""Planning tab for the Streamlit app."""

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from brief import daily_export, plan_pdf


def stock_controls(source, days):
    sample = source == "Illustrative example"
    if sample:
        st.caption(
            "These editable example quantities are hypothetical. Favorita does not provide on-hand inventory."
        )
    else:
        st.caption(
            "Use one consistent unit across the selected product family. All receipts arrive at opening."
        )
    left, mid, right = st.columns(3)
    prefix = "example" if sample else "custom"
    on_hand = left.number_input(
        "Opening stock",
        min_value=0.0,
        max_value=1e9,
        value=24000.0 if sample else None,
        key=prefix + "_opening",
    )
    safety = mid.number_input(
        "Safety stock",
        min_value=0.0,
        max_value=1e9,
        value=3500.0 if sample else 0.0,
        key=prefix + "_buffer",
    )
    lead = right.number_input(
        "Lead time in days",
        min_value=0,
        max_value=days - 1,
        value=3,
        help="Zero means arrival before sales on day 1. Three means arrival on day 4.",
        key=prefix + "_lead",
    )
    pack = left.number_input(
        "Units per pack",
        min_value=1,
        max_value=1_000_000,
        value=12 if sample else 1,
        key=prefix + "_pack",
    )
    inbound = mid.number_input(
        "Confirmed inbound",
        min_value=0.0,
        max_value=1e9,
        value=10000.0 if sample else 0.0,
        key=prefix + "_inbound",
    )
    arrival = right.number_input(
        "Inbound day",
        min_value=1,
        max_value=days,
        value=6 if sample else 1,
        disabled=not inbound,
        key=prefix + "_day",
        help="Day 1 is the first forecast date. This delivery is already scheduled.",
    )
    return {
        "source": "illustrative" if sample else "user",
        "on_hand": on_hand,
        "safety_stock": safety,
        "lead_days": lead,
        "pack_size": pack,
        "inbound_units": inbound,
        "inbound_day": arrival if inbound else None,
    }


def render_plan(result):
    req = result["request"]
    demand = result["forecast"]
    rows = demand["rows"]
    analysis = result["analysis"]
    st.divider()
    st.subheader(f"Store {req['store']} · {req['family']}")
    st.caption(
        f"{rows[0]['date']} to {rows[-1]['date']} · Historical Favorita forecast · Quantities in sales units"
    )
    a, b, c = st.columns(3)
    a.metric("Predicted sales", f"{demand['total']:,.1f}")
    b.metric("Previous sales", f"{analysis['previous']:,.1f}")
    c.metric("Forecast change", f"{analysis['delta']:+,.1f}")
    if req["stock"]:
        proposal = result["recommendation"]
        if req["stock"]["source"] == "illustrative":
            st.warning("Illustrative stock assumptions. This is a planning simulation.")
        if proposal["unmet_before_arrival"] > 0:
            st.markdown(
                f"**Shortage risk** · {proposal['unmet_before_arrival']:,.1f} units before "
                f"{proposal['arrival']}. Review earlier supply."
            )
        if proposal["units"]:
            st.markdown(
                f"**Suggested receipt** · {proposal['units']:,} units in {proposal['packs']:,} packs "
                f"on {proposal['arrival']}."
            )
        else:
            st.markdown("**No new order needed** to maintain the buffer from the proposed receipt date.")
        alt = proposal["alternative"]
        base = result["inventory"]["base"]
        scenarios = [
            ("No new order", None, base),
            ("Proposed order", proposal, proposal["after"]),
            (alt["label"], alt, alt["after"]),
        ]
        table = [
            {
                "Scenario": label,
                "New receipt": item["arrival"] if item and item["units"] else "—",
                "Order units": f"{item['units']:,}" if item else "0",
                "First shortage": outcome["first_gap"] or "None",
                "Unmet units": f"{outcome['unmet']:,.1f}",
                "Final stock": f"{outcome['end_stock']:,.1f}",
            }
            for label, item, outcome in scenarios
        ]
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        st.caption(
            "The model pools units across the product family. A purchase requires item-level data."
        )
    frame = daily_export(result)
    compared = demand["comparison"]
    compare_label = "Last week repeated" if compared == "last_week" else "Zero-promotion scenario"
    chart = frame.rename(columns={"forecast": "LightGBM", compared: compare_label})
    fig = px.line(
        chart,
        x="date",
        y=["LightGBM", compare_label],
        markers=True,
        color_discrete_sequence=["#06776A", "#C47831"],
        labels={"value": "Sales units", "date": "Forecast date", "variable": "Series"},
    )
    fig.update_layout(height=335, legend_orientation="h", margin={"t": 15, "b": 12})
    st.plotly_chart(fig, use_container_width=True)
    for section in result["report"]["sections"]:
        st.markdown(f"**{section['title']}**")
        for entry in section["lines"]:
            st.write(entry)
    if analysis["flagged"]:
        with st.expander("Review unusual dates"):
            st.caption(
                "At least 25% and 5 units away from the median of the previous eight matching weekdays."
            )
            st.dataframe(pd.DataFrame(analysis["flagged"]), hide_index=True, use_container_width=True)
    with st.expander("Supervisor and specialist trace", expanded=True):
        for item in result["trace"]:
            name = item["tool"].replace("_", " ")
            st.markdown(f"**{item['role']}** · {name} · {item['decision']}")
            st.caption(item["result"])
    with st.expander("Daily quantities and input assumptions"):
        st.json(req)
        st.dataframe(frame, hide_index=True, use_container_width=True)
    stem = f"store_{req['store']}_{req['family'].replace('/', '_').replace(' ', '_')}_{req['days']}d"
    pdf_col, csv_col = st.columns(2)
    pdf_col.download_button(
        "Download planning brief", plan_pdf(result), stem + ".pdf", "application/pdf"
    )
    csv_col.download_button(
        "Download daily quantities", frame.to_csv(index=False), stem + ".csv", "text/csv"
    )


def planner_tab(meta, request):
    st.subheader("Agent planner")
    st.caption(
        "Run a new LightGBM forecast and review it with a LangGraph supervisor. Add inventory to simulate replenishment."
    )
    c1, c2, c3 = st.columns([1, 2, 1])
    store = c1.selectbox("Planning store", meta["stores"], index=meta["stores"].index(44))
    family = c2.selectbox("Planning family", meta["families"], index=meta["families"].index("BEVERAGES"))
    days = c3.selectbox("Horizon in days", [16, 7])
    source = st.radio(
        "Stock assumptions", ["Illustrative example", "Enter my stock", "Demand only"], horizontal=True
    )
    stock = None if source == "Demand only" else stock_controls(source, days)
    ai = st.checkbox(
        "Use OpenAI for agent tool selection",
        help="Optional. Local rules use the same forecasting and inventory tools without an API key.",
    )
    focus = ""
    if ai:
        st.caption(
            "AI mode sends the selected scope, focus and short result summaries to the configured model."
        )
        focus = st.text_input(
            "Analysis focus",
            max_chars=400,
            placeholder="Prioritize delivery risks and check a delayed inbound shipment.",
        )
    payload = {
        "store": store,
        "family": family,
        "days": days,
        "stock": stock,
        "use_llm": ai,
        "focus": focus,
    }
    if st.button("Run planner", type="primary", disabled=bool(stock and stock["on_hand"] is None)):
        st.session_state.pop("last_plan", None)
        try:
            with st.spinner("Running the supervisor and specialists..."):
                output = request("/plan", payload)
            st.session_state["last_plan"] = (payload, output)
        except (httpx.HTTPError, ValueError) as err:
            st.warning(str(err))
    saved = st.session_state.get("last_plan")
    if saved and saved[0] == payload:
        render_plan(saved[1])
