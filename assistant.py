"""Read-only retail analytics and validated natural-language tool routing."""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RESULTS = Path(os.getenv("RETAIL_RESULTS", Path(__file__).parent / "results")).resolve()
Date = date


def database():
    conn = sqlite3.connect((RESULTS / "retail.db").as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def metadata():
    return json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))


class RetailQuery(BaseModel):
    """Retrieve sales, rankings, promotion groups or validation errors from the retail database."""

    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "total",
        "daily",
        "top_stores",
        "top_families",
        "compare_stores",
        "growth",
        "family_growth",
        "promotion",
        "weekly",
        "metrics",
        "unsupported",
    ]
    source: Literal["forecast", "history"] = "forecast"
    start: Date | None = None
    end: Date | None = None
    store: int | None = Field(default=None, ge=1)
    second_store: int | None = Field(default=None, ge=1)
    family: str | None = Field(default=None, min_length=1, max_length=60)
    limit: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def check(self):
        if (self.start is None) != (self.end is None) or (self.start and self.start > self.end):
            raise ValueError("Supply both dates in chronological order.")
        if self.action == "compare_stores" and (
            not self.store or not self.second_store or self.store == self.second_store
        ):
            raise ValueError("Choose two different stores.")
        if self.second_store and self.action != "compare_stores":
            raise ValueError("A second store is valid only for store comparisons.")
        if (
            self.action in {"growth", "family_growth", "weekly", "promotion"}
            and self.source != "forecast"
        ):
            raise ValueError("This report requires the forecast period.")
        if self.action == "metrics" and any(
            [self.start, self.store, self.family, self.source != "forecast"]
        ):
            raise ValueError("Metrics cover the complete backtest.")
        if self.action == "top_stores" and self.store is not None:
            raise ValueError("For a store ranking, choose all stores.")
        if self.action in {"top_families", "family_growth"} and self.family is not None:
            raise ValueError("For a family ranking, choose all families.")
        return self


def catalog():
    with closing(database()) as c:
        return {
            **metadata(),
            "stores": [
                r[0] for r in c.execute("SELECT DISTINCT store_nbr FROM forecast ORDER BY store_nbr")
            ],
            "families": [
                r[0] for r in c.execute("SELECT DISTINCT family FROM forecast ORDER BY family")
            ],
        }


def execute(q):
    """All SQL identifiers below are selected by the program. Values are bound to placeholders."""
    if q.action == "unsupported":
        raise ValueError(
            "I can answer sales and forecast questions using the saved data. Cost, profit, causal effects and order quantities need additional data."
        )
    m = catalog()
    if q.action == "metrics":
        with closing(database()) as c:
            rows = [
                dict(r)
                for r in c.execute(
                    "SELECT model,rmsle,mae,rmse FROM metrics WHERE fold='pooled' AND level='store_family' ORDER BY model"
                )
            ]
        return {
            "title": "Store-family backtest accuracy",
            "source": "validation",
            "start": m["folds"][0]["start"],
            "end": m["folds"][-1]["end"],
            "scope": "All stores and families",
            "rows": rows,
        }
    source = q.source
    low, high = [date.fromisoformat(m[f"{source}_{edge}"]) for edge in ("start", "end")]
    first, last = q.start or low, q.end or high
    if q.action == "weekly":
        if q.start and (last - first).days != 6:
            raise ValueError("A weekly report covers seven days.")
        last = first + timedelta(days=6)
    if first < low or last > high:
        raise ValueError(f"Available {source} dates are {low} through {high}.")
    filters, values, labels = [], [], []
    if q.store is not None:
        ids = [q.store, q.second_store] if q.action == "compare_stores" else [q.store]
        if any(i not in m["stores"] for i in ids):
            raise ValueError("A requested store is unavailable.")
        filters += ["store_nbr IN (" + ",".join("?" for _ in ids) + ")"]
        values += ids
        labels.append("Store " + " and ".join(map(str, ids)))
    if q.family is not None:
        family = q.family.strip().upper()
        if family not in m["families"]:
            raise ValueError("The requested family is unavailable.")
        filters.append("family = ?")
        values.append(family)
        labels.append(family)
    condition = " AND ".join(["date BETWEEN ? AND ?"] + filters)
    args = [str(first), str(last), *values]
    descriptions = {
        "total": "Sales total",
        "daily": "Daily sales",
        "top_stores": "Highest-volume stores",
        "top_families": "Highest-volume families",
        "compare_stores": "Store comparison",
        "growth": "Change from recent actual sales",
        "family_growth": "Families with the largest forecast unit increases",
        "promotion": "Sales by promotion status",
        "weekly": "Weekly demand report",
    }
    ans = {
        "title": descriptions[q.action],
        "source": source,
        "start": str(first),
        "end": str(last),
        "scope": " / ".join(labels) or "All stores and families",
    }
    with closing(database()) as c:

        def rows(sql, params=args):
            return [dict(row) for row in c.execute(sql, params)]

        if q.action in ("total", "weekly", "growth"):
            ans["rows"] = rows(f"SELECT SUM(sales) AS sales FROM {source} WHERE {condition}")
            if q.action == "weekly":
                ans["top_families"] = rows(
                    f"SELECT family, SUM(sales) AS sales FROM forecast WHERE {condition} GROUP BY family ORDER BY sales DESC, family LIMIT 3"
                )
            if q.action == "growth":
                # Anchor the reference period immediately before forecast origin, even for a later requested start.
                old_end = date.fromisoformat(m["cutoff"])
                old_start = old_end - (last - first)
                previous = rows(
                    f"SELECT SUM(sales) AS sales FROM history WHERE {condition}",
                    [str(old_start), str(old_end), *values],
                )[0]["sales"]
                current = ans["rows"][0]["sales"]
                ans["comparison"] = {
                    "start": str(old_start),
                    "end": str(old_end),
                    "actual": previous,
                    "delta": current - previous,
                    "percent": None if previous == 0 else 100 * (current / previous - 1),
                }
        elif q.action == "family_growth":
            old_end = date.fromisoformat(m["cutoff"])
            old_start = old_end - (last - first)
            ans["reference"] = {"start": str(old_start), "end": str(old_end)}
            ans["rows"] = rows(
                f"""WITH f AS (SELECT family, SUM(sales) AS predicted FROM forecast WHERE {condition} GROUP BY family),
                               h AS (SELECT family, SUM(sales) AS actual FROM history WHERE {condition} GROUP BY family)
                               SELECT f.family, f.predicted AS sales, h.actual, (f.predicted-h.actual) AS delta
                               FROM f JOIN h USING(family) WHERE f.predicted>h.actual ORDER BY delta DESC,f.family LIMIT ?""",
                args + [str(old_start), str(old_end), *values, q.limit],
            )
        elif q.action == "promotion":
            ans["rows"] = (
                rows(f"""SELECT CASE WHEN onpromotion>0 THEN 'With promotion' ELSE 'Without promotion' END AS status,
                                COUNT(*) AS series_days, SUM(sales) AS sales, AVG(sales) AS mean_sales
                                FROM forecast WHERE {condition} GROUP BY status ORDER BY status""")
            )
        else:
            group = {
                "daily": "date",
                "top_stores": "store_nbr",
                "compare_stores": "store_nbr",
                "top_families": "family",
            }[q.action]
            order = group if q.action in {"daily", "compare_stores"} else f"sales DESC, {group}"
            bound = q.limit if q.action.startswith("top_") else 56
            ans["rows"] = rows(
                f"SELECT {group}, SUM(sales) AS sales FROM {source} WHERE {condition} GROUP BY {group} ORDER BY {order} LIMIT ?",
                args + [bound],
            )
    return ans


def render(result):
    label = {"forecast": "Forecast", "history": "Observed sales", "validation": "Backtest"}[
        result["source"]
    ]
    head = f"{label} | {result['start']} to {result['end']} | {result['scope']}"

    def line(row):
        if "model" in row:
            return f"{row['model']} — RMSLE {row['rmsle']:.4f}, MAE {row['mae']:,.2f} units, RMSE {row['rmse']:,.2f} units"
        name = (
            f"Store {row['store_nbr']}"
            if "store_nbr" in row
            else next((str(row[k]) for k in ("family", "date", "status") if k in row), "Total")
        )
        txt = f"{name} — {row['sales']:,.1f} units"
        if "delta" in row:
            txt += f" forecast vs {row['actual']:,.1f} observed, a change of {row['delta']:+,.1f} units."
        if "series_days" in row:
            txt += (
                f" across {row['series_days']:,} store-family-days, mean {row['mean_sales']:,.1f} units."
            )
        return txt

    body = [head, result["title"], *[line(r) for r in result["rows"]]]
    if "reference" in result:
        body.append(
            f"Observed comparison dates: {result['reference']['start']} to {result['reference']['end']}."
        )
        if not result["rows"]:
            body.append("No family has a positive forecast increase in this scope.")
    if "comparison" in result:
        v = result["comparison"]
        pct = (
            "percentage unavailable (zero historical sales)"
            if v["percent"] is None
            else f"{v['percent']:+.1f}%"
        )
        body.append(
            f"Observed {v['start']} to {v['end']} — {v['actual']:,.1f} units. Forecast change {v['delta']:+,.1f} units ({pct})."
        )
    if "top_families" in result:
        body += ["Highest-volume families", *[line(r) for r in result["top_families"]]]
    return "\n".join(body)


EXAMPLES = [
    "How much will the chain sell?",
    "Top 3 stores",
    "Compare stores 44 and 45",
    "Weekly demand report",
    "Forecast for store 44 family BEVERAGES",
    "Show model accuracy",
    "Compare forecast with recent actuals",
    "Show sales by promotion status",
    "Which families are expected to grow?",
]


def offline_plan(question):
    text = question.strip().lower().rstrip("?.!").strip()
    fixed = {
        "how much will the chain sell": "total",
        "weekly demand report": "weekly",
        "show model accuracy": "metrics",
        "compare forecast with recent actuals": "growth",
        "show sales by promotion status": "promotion",
        "which families are expected to grow": "family_growth",
    }
    if text in fixed:
        return RetailQuery(action=fixed[text])
    if match := re.fullmatch(r"top (\d+) (stores|families)", text):
        return RetailQuery(
            action={"stores": "top_stores", "families": "top_families"}[match[2]], limit=int(match[1])
        )
    if match := re.fullmatch(r"compare stores (\d+) and (\d+)", text):
        return RetailQuery(action="compare_stores", store=int(match[1]), second_store=int(match[2]))
    if match := re.fullmatch(
        r"(forecast|history) for store (\d+)(?: family ([a-z0-9 /-]+?))?(?: from (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2}))?",
        text,
    ):
        return RetailQuery(
            action="total",
            source=match[1],
            store=int(match[2]),
            family=match[3],
            start=match[4],
            end=match[5],
        )
    return RetailQuery(action="unsupported")


def llm_plan(question):
    from langchain_openai import ChatOpenAI

    m = metadata()
    system = (
        f"Today in this archived dataset is {m['cutoff']}. Forecast dates are {m['forecast_start']} to {m['forecast_end']}. "
        f"History dates are {m['history_start']} to {m['history_end']}. Choose exactly one RetailQuery tool call. "
        "Use unsupported for ambiguity, order quantities, causal explanations, profit, mixed intents or unsupported comparisons. "
        "Preserve all dates, filters and ranking limits. Leave start/end null for the full saved period. "
        "Weekly defaults to the first seven forecast days. Growth compares a forecast with an equal-length actual period ending at the cutoff. "
        "Use family_growth to rank families by predicted unit growth. Use history for observed sales. Do not invent filters or answer in prose."
    )
    llm = ChatOpenAI(
        model=os.getenv("RETAIL_LLM_MODEL", "gpt-4o-mini"), temperature=0, timeout=25, max_retries=0
    )
    message = llm.bind_tools([RetailQuery], tool_choice="RetailQuery").invoke(
        [("system", system), ("human", question)]
    )
    if len(message.tool_calls) != 1 or message.tool_calls[0]["name"] != "RetailQuery":
        raise ValueError("The model did not return one supported retail query.")
    return RetailQuery.model_validate(message.tool_calls[0]["args"])


def ask(question, *, use_llm=False):
    if use_llm and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY on the API server to enable the language model.")
    plan = llm_plan(question) if use_llm else offline_plan(question)
    payload = execute(plan)
    return {
        "mode": "language model" if use_llm else "offline examples",
        "query": plan.model_dump(mode="json", exclude_none=True),
        "answer": render(payload),
        "evidence": payload,
    }
