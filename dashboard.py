import os
from datetime import date

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from planner_ui import planner_tab

API = os.getenv("RETAIL_API", "http://127.0.0.1:8000").rstrip("/")


def request(path, payload=None):
    response = (
        httpx.get(API + path, timeout=10)
        if payload is None
        else httpx.post(API + path, json=payload, timeout=135 if path == "/plan" else 35)
    )
    if response.is_error:
        raise ValueError(str(response.json().get("detail", "Request failed.")))
    return response.json()


st.set_page_config(page_title="Favorita sales planner", layout="wide")
st.title("Favorita sales planner")
try:
    meta = request("/catalog")
except (httpx.HTTPError, ValueError) as exc:
    st.error(f"Start the FastAPI service to load forecasts. {exc}")
    st.stop()
st.caption(
    f"Historical competition forecast • trained through {meta['cutoff']} • quantities in sales units"
)
view, chat, planner = st.tabs(["Forecast explorer", "Retail assistant", "Agent planner"])
with view:
    c1, c2, c3 = st.columns([1, 1.6, 2])
    store = c1.selectbox("Store", ["All", *meta["stores"]])
    family = c2.selectbox("Product family", ["All", *meta["families"]])
    low, high = map(date.fromisoformat, [meta["forecast_start"], meta["forecast_end"]])
    dates = c3.date_input("Forecast dates", (low, high), min_value=low, max_value=high)
    if len(dates) == 2:
        args = {
            "start": str(dates[0]),
            "end": str(dates[1]),
            "store": None if store == "All" else store,
            "family": None if family == "All" else family,
        }
        daily = pd.DataFrame(request("/query", {**args, "action": "daily"})["rows"])
        growth = request("/query", {**args, "action": "growth"})["comparison"]
        a, b, c = st.columns(3)
        a.metric("Forecast units", f"{daily.sales.sum():,.0f}")
        b.metric("Previous actual units", f"{growth['actual']:,.0f}")
        c.metric("Change in units", f"{growth['delta']:+,.0f}")
        st.caption(f"Observed comparison period: {growth['start']} through {growth['end']}.")
        fig = px.line(
            daily,
            x="date",
            y="sales",
            markers=True,
            labels={"date": "Forecast date", "sales": "Sales units"},
        )
        fig.update_traces(line_color="#087d71")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Download daily forecast", daily.to_csv(index=False), "daily_forecast.csv", "text/csv"
        )
with chat:
    st.caption("Questions use the scope in their own text. Each answer shows its dates and filters.")
    live = st.checkbox("Use language model")
    question = st.selectbox("Examples", meta["examples"])
    with st.form("ask"):
        typed = st.text_input(
            "Your question", placeholder="Enter a question or use the selected example"
        )
        go = st.form_submit_button("Ask")
    if go:
        try:
            result = request("/ask", {"question": typed.strip() or question, "use_llm": live})
            st.text(result["answer"])
            with st.expander("Database evidence"):
                st.json(result["evidence"])
        except (httpx.HTTPError, ValueError) as exc:
            st.warning(str(exc))

with planner:
    planner_tab(meta, request)
