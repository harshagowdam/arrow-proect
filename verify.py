"""Run acceptance checks against the bundled forecast, database, API and LLM tool interface."""

import json
import os
import socket
import threading
import time
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import app
from assistant import EXAMPLES, RESULTS, database
from brief import daily_export, plan_pdf
from planning_tools import Stock, inventory_check, recommend, simulate

EXAMPLE = {
    "store": 44,
    "family": "BEVERAGES",
    "days": 16,
    "stock": {
        "source": "illustrative",
        "on_hand": 24000,
        "lead_days": 3,
        "safety_stock": 3500,
        "pack_size": 12,
        "inbound_units": 10000,
        "inbound_day": 6,
    },
}


class RetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = TestClient(app)
        cls.f = pd.read_csv(RESULTS / "forecast.csv")
        cls.back = pd.read_csv(RESULTS / "backtest.csv.gz")

    def test_grid_and_submission(self):
        f = self.f
        self.assertEqual(len(f), 28512)
        self.assertEqual(f[["store_nbr", "family"]].drop_duplicates().shape[0], 1782)
        self.assertTrue(f.groupby("date").size().eq(1782).all())
        self.assertFalse(f.duplicated(["date", "store_nbr", "family"]).any())
        self.assertTrue(np.isfinite(f.sales).all() and (f.sales >= 0).all())
        s = pd.read_csv(RESULTS / "submission.csv")
        np.testing.assert_array_equal(s.id, np.arange(3000888, 3029400))
        # Competition IDs are date-major, then lexicographic store number, then family.
        ordered = f.assign(store_key=f.store_nbr.astype(str)).sort_values(
            ["date", "store_key", "family"]
        )
        np.testing.assert_allclose(ordered.sales, s.sales)

    def test_coherent_views(self):
        expected = self.f.groupby("date").sales.sum()
        with closing(database()) as c:
            for v in ["daily_store", "daily_family", "daily_chain"]:
                data = pd.read_sql(
                    f"SELECT date,SUM(sales) AS sales FROM {v} GROUP BY date ORDER BY date", c
                )
                np.testing.assert_allclose(expected, data.sales, atol=1e-6, rtol=0)

    def test_recomputed_backtest(self):
        m = pd.read_csv(RESULTS / "metrics.csv", dtype={"fold": str})
        for name in ("lightgbm", "seasonal_naive"):
            row = m.query("fold=='pooled' and level=='store_family' and model==@name").iloc[0]
            b = self.back
            self.assertEqual(len(b), 57024)
            diff = b[name] - b.actual
            np.testing.assert_allclose(
                [row.rmsle, row.mae, row.rmse],
                [
                    np.mean((np.log1p(b[name]) - np.log1p(b.actual)) ** 2) ** 0.5,
                    abs(diff).mean(),
                    (diff**2).mean() ** 0.5,
                ],
            )

    def test_catalog_and_examples(self):
        c = self.api.get("/catalog").json()
        self.assertEqual((len(c["stores"]), len(c["families"])), (54, 33))
        for text in EXAMPLES:
            with self.subTest(text=text):
                result = self.api.post("/ask", json={"question": text})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertTrue(result.json()["evidence"]["rows"])

    def test_filtered_and_historical(self):
        f = self.f.query("store_nbr==44 and family=='BEVERAGES'")
        for src in ("forecast", "history"):
            text = f"{src} for store 44 family BEVERAGES"
            value = self.api.post("/ask", json={"question": text}).json()["evidence"]["rows"][0]["sales"]
            with closing(database()) as c:
                ref = c.execute(
                    f"SELECT SUM(sales) FROM {src} WHERE store_nbr=44 AND family='BEVERAGES'"
                ).fetchone()[0]
            self.assertAlmostEqual(value, ref, 6)
            if src == "forecast":
                self.assertAlmostEqual(f.sales.sum(), ref, 6)

    def test_dates_rankings_and_growth(self):
        daily = self.api.post(
            "/query", json={"action": "daily", "store": 44, "start": "2017-08-17", "end": "2017-08-18"}
        ).json()
        self.assertEqual([r["date"] for r in daily["rows"]], ["2017-08-17", "2017-08-18"])
        top = self.api.post("/ask", json={"question": "Top 3 stores"}).json()["evidence"]["rows"]
        ref = self.f.groupby("store_nbr").sales.sum().nlargest(3)
        np.testing.assert_allclose([r["sales"] for r in top], ref)
        self.assertEqual([r["store_nbr"] for r in top], list(ref.index))
        g = self.api.post("/query", json={"action": "family_growth"}).json()
        self.assertEqual(g["reference"], {"start": "2017-07-31", "end": "2017-08-15"})
        for item in g["rows"]:
            self.assertAlmostEqual(item["sales"] - item["actual"], item["delta"], 6)
            self.assertGreater(item["delta"], 0)

    def test_invalid_and_unavailable(self):
        for args in [
            {"action": "total", "store": 999},
            {"action": "total", "family": "INVENTED"},
            {"action": "top_stores", "limit": 11},
            {"action": "compare_stores", "store": 1, "second_store": 1},
            {"action": "total", "start": "2017-08-15", "end": "2017-08-16"},
            {"action": "total", "start": "2017-08-22", "end": "2017-08-21"},
        ]:
            self.assertEqual(self.api.post("/query", json=args).status_code, 422)
        self.assertEqual(
            self.api.post("/ask", json={"question": "How much profit will we make?"}).status_code, 422
        )

    def test_dashboard_interaction(self):
        import uvicorn
        from streamlit.testing.v1 import AppTest

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.05)
                with patch.dict(
                    os.environ,
                    {"RETAIL_API": f"http://127.0.0.1:{port}", "NO_PROXY": "*", "no_proxy": "*"},
                ):
                    page = AppTest.from_file(
                        str(Path(__file__).with_name("dashboard.py")), default_timeout=30
                    ).run()
                    self.assertFalse(list(page.exception))
                    self.assertEqual(page.metric[0].value, "12,207,242")
                    page.selectbox[0].set_value(44)
                    page.selectbox[1].set_value("BEVERAGES")
                    page.run()
                    self.assertEqual(page.metric[0].value, "136,030")
                    page.button[0].click().run()
                    self.assertIn("12,207,242.4", page.text[0].value)

                    def run_planner():
                        next(b for b in page.button if b.label == "Run planner").click().run()
                        self.assertFalse(list(page.exception))
                        self.assertFalse(
                            list(page.warning) and "Illustrative" not in page.warning[0].value
                        )

                    run_planner()
                    self.assertEqual(
                        next(m for m in page.metric if m.label == "Predicted sales").value, "136,030.4"
                    )
                    self.assertTrue(any("105,240" in m.value for m in page.markdown))
                    page.radio[0].set_value("Enter my stock").run()
                    self.assertTrue(next(b for b in page.button if b.label == "Run planner").disabled)
                    self.assertFalse(any(m.label == "Predicted sales" for m in page.metric))
                    page.radio[0].set_value("Demand only").run()
                    next(s for s in page.selectbox if s.label == "Horizon in days").set_value(7).run()
                    run_planner()
                    self.assertTrue(any(m.label == "Predicted sales" for m in page.metric))
                    self.assertFalse(any("Suggested receipt" in m.value for m in page.markdown))
            finally:
                server.should_exit = True
                thread.join(timeout=10)

    def test_planning_route_and_outputs(self):
        res = self.api.post("/plan", json=EXAMPLE)
        self.assertEqual(res.status_code, 200, res.text)
        plan = res.json()
        self.assertEqual(
            [x["role"] for x in plan["trace"] if x["role"] != "Supervisor"],
            ["Forecasting", "Inventory", "Analysis", "Recommendation", "Reporting"],
        )
        self.assertTrue(all(x["decision"] == "Local rule" for x in plan["trace"]))
        self.assertEqual(len(plan["analysis"]["flagged"]), 4)
        self.assertEqual(plan["forecast"]["peak"]["date"], "2017-08-20")
        self.assertGreater(plan["inventory"]["stress"]["unmet"], plan["inventory"]["base"]["unmet"])
        order = plan["recommendation"]
        self.assertAlmostEqual(order["unmet_before_arrival"], 297.9787, places=3)
        self.assertEqual(
            (order["units"], order["packs"], order["arrival"]), (105240, 8770, "2017-08-19")
        )
        self.assertEqual(order["alternative"]["arrival"], "2017-08-17")
        self.assertEqual(order["alternative"]["units"], 105540)
        self.assertEqual(order["alternative"]["unmet_before_arrival"], 0)
        detail = daily_export(plan)
        self.assertTrue(detail.inventory_source.eq("illustrative").all())
        self.assertEqual(detail.suggested_receipt.sum(), order["units"])
        self.assertEqual(detail.alternative_receipt.sum(), 105540)
        self.assertEqual(detail.unmet_with_alternative.sum(), 0)
        self.assertAlmostEqual(detail.unmet_with_order.sum(), order["unmet_before_arrival"])
        self.assertTrue((detail.closing_with_order.iloc[3:] >= 3500).all())
        self.assertTrue(plan_pdf(plan).startswith(b"%PDF"))

    def test_on_demand_forecast_and_no_stock(self):
        for store, family, days in [
            (1, "BOOKS", 7),
            (44, "BEVERAGES", 16),
            (54, "PRODUCE", 7),
            (12, "SCHOOL AND OFFICE SUPPLIES", 16),
        ]:
            with self.subTest(store=store, family=family):
                res = self.api.post(
                    "/plan", json={"store": store, "family": family.lower(), "days": days}
                )
                self.assertEqual(res.status_code, 200, res.text)
                plan = res.json()
                self.assertNotIn("inventory", plan)
                self.assertNotIn("recommendation", plan)
                self.assertEqual(
                    [x["tool"] for x in plan["trace"] if x["role"] == "Supervisor"],
                    ["forecast", "analysis", "report"],
                )
                data = daily_export(plan)
                self.assertEqual(len(data), days)
                wanted = self.f.loc[(self.f.store_nbr == store) & (self.f.family == family)].sort_values(
                    "date"
                )
                np.testing.assert_allclose(data.forecast, wanted.sales.head(days), atol=1e-6, rtol=0)
                self.assertTrue(plan_pdf(plan).startswith(b"%PDF"))

    def test_early_gap_and_pack_rounding(self):
        rows = [{"date": f"day{i}", "forecast": 10} for i in range(1, 4)]
        stock = Stock(
            source="user",
            on_hand=0,
            lead_days=0,
            safety_stock=2,
            pack_size=6,
            inbound_units=100,
            inbound_day=3,
        )
        inv = inventory_check(rows, stock, "late_inbound")
        self.assertEqual(inv["base"]["unmet"], 20)
        self.assertEqual(inv["stress"]["unmet"], 30)
        proposal = recommend(rows, stock, inv, "extra_buffer")
        self.assertEqual(proposal["units"], 24)
        self.assertEqual(proposal["after"]["unmet"], 0)
        self.assertTrue(all(r["closing"] >= 2 for r in proposal["after"]["daily"]))
        self.assertLess(simulate(rows, stock, order=18)["daily"][1]["closing"], 2)
        late = stock.model_copy(update={"lead_days": 1})
        delayed = recommend(rows, late, inv, "faster_delivery")
        self.assertEqual(delayed["units"], 12)
        self.assertEqual(delayed["unmet_before_arrival"], 10)
        self.assertEqual(delayed["after"]["unmet"], 10)
        self.assertEqual(delayed["alternative"]["unmet_before_arrival"], 0)

    def test_no_unnecessary_order_or_reused_stock(self):
        ample = {**EXAMPLE["stock"], "source": "user", "on_hand": 1e6, "lead_days": 0}
        r = self.api.post("/plan", json={**EXAMPLE, "stock": ample}).json()
        self.assertEqual(r["recommendation"]["units"], 0)
        self.assertEqual(r["inventory"]["base"]["unmet"], 0)
        self.assertEqual(r["recommendation"]["arrival"], "2017-08-16")
        second = self.api.post("/plan", json={**EXAMPLE, "stock": None}).json()
        self.assertNotIn("recommendation", second)

    def test_bad_planning_inputs(self):
        invalid = [
            {"family": "unknown"},
            {"days": 8},
            {"store": 55},
            {"focus": "test"},
            {"stock": {"on_hand": 0}},
            {"unexpected": 42},
        ]
        for values in [
            {"inbound_day": None},
            {"inbound_units": 0},
            {"inbound_day": 8},
            {"on_hand": -1},
            {"lead_days": 7},
            {"pack_size": 0},
            {"safety_stock": -3},
        ]:
            invalid.append({"days": 7, "stock": {**EXAMPLE["stock"], **values}})
        for override in invalid:
            with self.subTest(override=override):
                self.assertEqual(self.api.post("/plan", json={**EXAMPLE, **override}).status_code, 422)
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            res = self.api.post("/plan", json={**EXAMPLE, "use_llm": True})
            self.assertEqual(res.status_code, 422)
            self.assertIn("Local rules", res.json()["detail"])

    def test_provider_tool_protocol(self):
        """Check the real LangChain/OpenAI client with a local, scripted provider response."""
        captured = []
        want = [
            "zero_promotions",
            "analysis",
            "peak_concentration",
            "late_inbound",
            "extra_buffer",
            "exception_brief",
        ]
        bad_choice = False

        class Stub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                options = [t["function"]["name"] for t in captured[-1]["tools"]]
                selected = next((t for t in want if t in options), options[0])
                if bad_choice:
                    selected = "unavailable_tool"
                args = {"action": "top_stores", "limit": 3} if selected == "RetailQuery" else {}
                call = {
                    "id": "call_test",
                    "type": "function",
                    "function": {"name": selected, "arguments": json.dumps(args)},
                }
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
                response = {
                    "id": "test",
                    "model": "test",
                    "object": "chat.completion",
                    "created": 1,
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                }
                data = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with patch.dict(
                    os.environ,
                    {
                        "NO_PROXY": "*",
                        "no_proxy": "*",
                        "OPENAI_API_KEY": "local-protocol-test",
                        "OPENAI_API_BASE": f"http://127.0.0.1:{port}/v1",
                        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    },
                ):
                    res = self.api.post(
                        "/ask",
                        json={
                            "question": "Rank the three busiest stores by forecast volume.",
                            "use_llm": True,
                        },
                    )
                    self.assertEqual(res.status_code, 200, res.text)
                    self.assertEqual(
                        [r["store_nbr"] for r in res.json()["evidence"]["rows"]], [44, 45, 47]
                    )
                    self.assertEqual(captured[0]["tools"][0]["function"]["name"], "RetailQuery")
                    payload = {
                        **EXAMPLE,
                        "use_llm": True,
                        "focus": "Inspect promotion sensitivity and a late shipment.",
                    }
                    res = self.api.post("/plan", json=payload)
                    self.assertEqual(res.status_code, 200, res.text)
                    plan = res.json()
                    self.assertEqual(
                        [r["tool"] for r in plan["trace"] if r["decision"] == "AI tool call"], want
                    )
                    self.assertEqual(len(captured), 1 + len(want))
                    self.assertEqual(plan["report"]["sections"][0]["title"], "Unusual dates")
                    self.assertNotAlmostEqual(
                        plan["forecast"]["comparison_total"], plan["forecast"]["total"]
                    )
                    self.assertEqual(plan["recommendation"]["units"], 105240)
                    self.assertNotIn("focus", plan["request"])
                    self.assertTrue(all(t["tool_choice"] == "required" for t in captured[1:]))
                    self.assertTrue(
                        all("prior_results" in t["messages"][-1]["content"] for t in captured[1:])
                    )
                    bad_choice = True
                    failed = self.api.post("/plan", json=payload)
                    self.assertEqual(failed.status_code, 503)
                    self.assertIn("unsupported tool", failed.json()["detail"])
            finally:
                server.shutdown()
                t.join()


if __name__ == "__main__":
    unittest.main(verbosity=2)
