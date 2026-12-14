"""Local tools for one store and product family. Quantities always come from these functions."""

import math
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import Booster
from pydantic import BaseModel, ConfigDict, Field, model_validator

from assistant import RESULTS, database, metadata
from features import recursive_predict


class Stock(BaseModel):
    """Stock at the opening of day one. Confirmed inbound is separate from the proposed order."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source: Literal["illustrative", "user"]
    on_hand: float = Field(ge=0, le=1e9)
    safety_stock: float = Field(ge=0, le=1e9)
    lead_days: int = Field(ge=0, le=15)
    pack_size: int = Field(ge=1, le=1_000_000)
    inbound_units: float = Field(default=0, ge=0, le=1e9)
    inbound_day: int | None = Field(default=None, ge=1, le=16)

    @model_validator(mode="after")
    def check_receipt(self):
        if (self.inbound_units > 0) != (self.inbound_day is not None):
            raise ValueError("Enter a receipt day only when confirmed inbound units are positive.")
        return self


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    store: int = Field(ge=1, le=54)
    family: str = Field(min_length=1, max_length=60)
    days: Literal[7, 16] = 16
    stock: Stock | None = None
    use_llm: bool = False
    focus: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def check_scope(self):
        self.family = self.family.upper()
        if self.stock:
            if self.stock.lead_days >= self.days:
                raise ValueError("The new delivery must arrive within the selected horizon.")
            if self.stock.inbound_day and self.stock.inbound_day > self.days:
                raise ValueError("Confirmed inbound day falls outside the selected horizon.")
        if self.focus and not self.use_llm:
            raise ValueError("Enable AI tool selection to supply a free-form focus.")
        return self


@dataclass
class Series:
    past: pd.DataFrame
    future: pd.DataFrame
    static: dict
    offset: int


def read_series(request):
    """Load model inputs, rather than using the forecast target as an input feature."""
    args = (request.store, request.family)
    with closing(database()) as conn:
        raw = conn.execute(
            "SELECT * FROM series_features WHERE store_nbr = ? AND family = ?", args
        ).fetchone()
        if raw is None:
            raise ValueError("This store and family combination is unavailable.")
        past = pd.read_sql_query(
            "SELECT date, sales FROM history WHERE store_nbr = ? AND family = ? ORDER BY date",
            conn,
            params=args,
            parse_dates=["date"],
        )
        future = pd.read_sql_query(
            """SELECT f.date, f.onpromotion, c.holiday
               FROM forecast AS f JOIN store_calendar AS c USING(date, store_nbr)
               WHERE f.store_nbr = ? AND f.family = ? ORDER BY f.date LIMIT ?""",
            conn,
            params=(*args, request.days),
            parse_dates=["date"],
        )
    meta = metadata()
    expected = pd.date_range(end=meta["cutoff"], periods=56)
    future_dates = pd.date_range(start=meta["forecast_start"], periods=request.days)
    if not expected.equals(pd.DatetimeIndex(past.date)) or not future_dates.equals(
        pd.DatetimeIndex(future.date)
    ):
        raise ValueError(
            "Planning requires the complete 56-day history and the selected forecast dates."
        )
    if past.sales.isna().any() or future.isna().any().any():
        raise ValueError("Missing model inputs. Rebuild the results folder.")
    # Iterating a SQLite Row directly yields values. Preserve the feature names and order.
    static = {key: np.array([value]) for key, value in dict(raw).items() if key != "family"}
    return Series(past, future, static, (expected[0] - pd.Timestamp(meta["start"])).days)


def forecast_series(data, comparison):
    """Rebuild all requested days with the persisted native LightGBM model."""
    model = Booster(model_file=str(RESULTS / "lightgbm.txt"))
    dates = pd.DatetimeIndex(pd.concat([data.past.date, data.future.date], ignore_index=True))
    observed = data.past.sales.to_numpy().reshape(-1, 1)
    n = len(data.future)
    promo = np.zeros((len(dates), 1), dtype=np.float32)
    holiday = np.zeros_like(promo)
    promo[-n:, 0] = data.future.onpromotion
    holiday[-n:, 0] = data.future.holiday

    def predict(features):
        return model.predict(features, num_threads=1, validate_features=True)

    def run(promo_counts):
        values = recursive_predict(
            predict, data.static, dates, promo_counts, holiday, observed, n, data.offset
        )[:, 0]
        if not np.isfinite(values).all():
            raise ValueError("The forecast contains invalid quantities.")
        return values

    demand = run(promo)
    if comparison == "zero_promotions":
        benchmark = run(np.zeros_like(promo))
    else:
        benchmark = np.resize(observed[-7:, 0], n)
    rows = [
        {
            "date": row.date.date().isoformat(),
            "forecast": float(value),
            "comparison": float(other),
            "promoted_items": int(row.onpromotion),
        }
        for row, value, other in zip(data.future.itertuples(), demand, benchmark)
    ]
    return {
        "rows": rows,
        "total": float(demand.sum()),
        "comparison": comparison,
        "comparison_total": float(benchmark.sum()),
        "peak": max(rows, key=lambda r: r["forecast"]),
    }


def analyze_series(request, forecast, method):
    data = read_series(request)
    n = request.days
    earlier = data.past.tail(n)
    recent = float(earlier.sales.sum())
    days = data.past.groupby(data.past.date.dt.dayofweek).sales
    medians = days.median()
    flags, weekend, weekdays = [], [], []
    for row in forecast["rows"]:
        weekday = date.fromisoformat(row["date"]).weekday()
        base = float(medians.loc[weekday])
        predicted = row["forecast"]
        (weekend if weekday >= 5 else weekdays).append(predicted)
        difference = predicted - base
        # Fixed minimum avoids flagging a 1-unit change for low-volume categories.
        if abs(difference) >= max(5.0, 0.25 * base):
            flags.append(
                {
                    "date": row["date"],
                    "forecast": predicted,
                    "weekday_median": base,
                    "difference": difference,
                    "promoted_items": row["promoted_items"],
                }
            )
    flags.sort(key=lambda x: abs(x["difference"]), reverse=True)
    if method == "weekday_profile":
        insight = (
            f"Mean weekend volume is {np.mean(weekend):,.1f} units per day, "
            f"compared with {np.mean(weekdays):,.1f} on weekdays."
        )
    else:
        top = sorted(forecast["rows"], key=lambda r: r["forecast"], reverse=True)[:3]
        total = sum(x["forecast"] for x in top)
        insight = f"The three busiest dates account for {total:,.1f} units in total."
    return {
        "previous": recent,
        "previous_start": str(earlier.date.iloc[0].date()),
        "previous_end": str(earlier.date.iloc[-1].date()),
        "delta": forecast["total"] - recent,
        "percent": 100 * (forecast["total"] / recent - 1) if recent else None,
        "flagged": flags,
        "insight": insight,
    }


def simulate(rows, stock, *, order=0, lead_days=None, multiplier=1.0, inbound_delay=0):
    """Receipts arrive at opening. Lost sales expire daily and never become backorders."""
    lead = stock.lead_days if lead_days is None else lead_days
    available = stock.on_hand
    schedule = []
    for day, row in enumerate(rows, 1):
        inbound = (
            stock.inbound_units
            if stock.inbound_day and day == stock.inbound_day + inbound_delay
            else 0.0
        )
        receipt = order if day == lead + 1 else 0
        available += inbound + receipt
        requested = multiplier * row["forecast"]
        lost = max(0.0, requested - available)
        available = max(0.0, available - requested)
        schedule.append(
            {
                "date": row["date"],
                "demand": requested,
                "inbound": inbound,
                "new_order": receipt,
                "closing": available,
                "unmet": lost,
            }
        )
    return {
        "daily": schedule,
        "first_gap": next((r["date"] for r in schedule if r["unmet"] > 1e-8), None),
        "first_below_buffer": next(
            (r["date"] for r in schedule if r["closing"] < stock.safety_stock), None
        ),
        "unmet": sum(r["unmet"] for r in schedule),
        "end_stock": available,
    }


def inventory_check(rows, stock, stress):
    base = simulate(rows, stock)
    if stress == "late_inbound":
        scenario = simulate(rows, stock, inbound_delay=2)
        label = "The confirmed receipt two days late"
    else:
        scenario = simulate(rows, stock, multiplier=1.10)
        label = "Demand 10% above forecast"
    return {
        "base": base,
        "stress": {"label": label, "unmet": scenario["unmet"], "first_gap": scenario["first_gap"]},
    }


def order_for(rows, stock, current, lead, buffer):
    """Find the smallest pack multiple holding the closing buffer on *every* day from receipt."""
    opening = current["daily"][lead - 1]["closing"] if lead else stock.on_hand
    balance = opening
    required = 0.0
    for item in current["daily"][lead:]:
        balance += item["inbound"] - item["demand"]
        required = max(required, buffer - balance)
    packs = math.ceil(required / stock.pack_size)
    quantity = packs * stock.pack_size
    projection = simulate(rows, stock, order=quantity, lead_days=lead)
    return {
        "units": quantity,
        "packs": packs,
        "arrival": rows[lead]["date"],
        "target_buffer": buffer,
        "unmet_before_arrival": sum(r["unmet"] for r in current["daily"][:lead]),
        "after": projection,
    }


def recommend(rows, stock, inventory, option):
    base = inventory["base"]
    candidate = order_for(rows, stock, base, stock.lead_days, stock.safety_stock)
    if option == "faster_delivery":
        other = order_for(rows, stock, base, max(0, stock.lead_days - 2), stock.safety_stock)
        label = "Delivery up to two days earlier"
    else:
        extra = sum(r["forecast"] for r in rows) / len(rows)
        other = order_for(rows, stock, base, stock.lead_days, stock.safety_stock + extra)
        label = "One extra average day of buffer"
    candidate["alternative"] = {
        "label": label,
        "units": other["units"],
        "arrival": other["arrival"],
        "packs": other["packs"],
        "target_buffer": other["target_buffer"],
        "unmet_before_arrival": other["unmet_before_arrival"],
        "after": other["after"],
    }
    return candidate
