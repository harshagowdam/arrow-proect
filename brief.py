"""Create the manager's PDF and daily export from exactly the same API response."""

from io import BytesIO

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

NAVY = "#17343B"
GREEN = "#076960"
MUTED = "#49636A"
LIGHT = "#EBF3F0"
ORANGE = "#A64D26"
SAND = "#F9EFE2"


def daily_export(plan):
    df = pd.DataFrame(plan["forecast"]["rows"])
    df.rename(columns={"comparison": plan["forecast"]["comparison"]}, inplace=True)
    req = plan["request"]
    df["store_nbr"] = req["store"]
    df["family"] = req["family"]
    df["inventory_source"] = req["stock"]["source"] if req.get("stock") else "none"
    if "inventory" in plan:
        base = pd.DataFrame(plan["inventory"]["base"]["daily"])
        after = pd.DataFrame(plan["recommendation"]["after"]["daily"])
        df["confirmed_inbound"] = base.inbound
        df["closing_without_order"] = base.closing
        df["unmet_without_order"] = base.unmet
        df["suggested_receipt"] = after.new_order
        df["closing_with_order"] = after.closing
        df["unmet_with_order"] = after.unmet
        option = plan["recommendation"]["alternative"]
        alternative = pd.DataFrame(option["after"]["daily"])
        df["alternative"] = option["label"]
        df["alternative_receipt"] = alternative.new_order
        df["closing_with_alternative"] = alternative.closing
        df["unmet_with_alternative"] = alternative.unmet
    return df


def plan_pdf(plan):
    output = BytesIO()
    pdf = Canvas(output, pagesize=A4)
    width, height = A4
    left, right = 38, width - 38
    req = plan["request"]
    stock = req.get("stock")
    forecast = plan["forecast"]
    rows = forecast["rows"]
    first, last = rows[0]["date"], rows[-1]["date"]
    scope = f"Store {req['store']}  /  {req['family']}  /  {first} to {last}"
    origin = "Demand only"
    if stock:
        origin = (
            "Illustrative stock assumptions"
            if stock["source"] == "illustrative"
            else "User-supplied stock assumptions"
        )
    pdf.setTitle(f"Favorita planning brief | Store {req['store']} | {req['family']}")

    def box(x, y, w, h, color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x, height - y - h, w, h, stroke=0, fill=1)

    def text(x, y, value, size=10, color=NAVY, bold=False, align_right=False):
        pdf.setFillColor(HexColor(color))
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        writer = pdf.drawRightString if align_right else pdf.drawString
        writer(x, height - y, str(value))

    def paragraph(y, value, size=10.2, color=NAVY):
        for row in simpleSplit(value, "Helvetica", size, right - left - 2):
            text(left, y, row, size, color)
            y += size + 3.5
        return y

    def heading(page, title):
        box(0, 0, width, 119, NAVY)
        text(left, 27, "FAVORITA    /    HISTORICAL SALES PLANNING", 8.7, "#BFE1DA", True)
        text(left, 65, title, 23, "#FFFFFF", True)
        text(left, 92, scope, 11, "#FFFFFF")
        box(left, 133, right - left, 27, SAND if stock else LIGHT)
        text(left + 9, 151, origin, 10, ORANGE if stock else GREEN, True)
        mode = "AI tool selection" if req["use_llm"] else "Local rules"
        text(right - 9, 151, mode, 9, MUTED, align_right=True)
        box(left, 798, right - left, 0.7, "#BBD1CD")
        text(
            left,
            816,
            "Favorita  /  Simulation in sales units  /  No purchase order was placed",
            8,
            MUTED,
        )
        text(right, 816, f"{page} / 2", 8, MUTED, align_right=True)

    heading(1, "Retail planning brief")
    y = 191
    for section in plan["report"]["sections"]:
        text(left, y, section["title"], 13.2, GREEN, True)
        y += 19
        for entry in section["lines"]:
            y = paragraph(y, entry) + 4
        y += 12
    text(left, y, "Planning assumptions", 13.2, GREEN, True)
    y += 19
    if stock:
        receipt = (
            f"{stock['inbound_units']:,.1f} units on day {stock['inbound_day']}"
            if stock["inbound_units"]
            else "none"
        )
        y = (
            paragraph(
                y,
                f"Opening inventory {stock['on_hand']:,.1f}. Safety stock {stock['safety_stock']:,.1f}. "
                f"Lead time {stock['lead_days']} days. Pack size {stock['pack_size']:,}. "
                f"Confirmed inbound is {receipt}.",
            )
            + 4
        )
        y = (
            paragraph(
                y,
                "Receipts arrive at opening. Each day's unmet units expire. The proposed order covers the "
                "remaining horizon and targets the closing safety buffer on every day from arrival.",
            )
            + 4
        )
        y = (
            paragraph(
                y,
                "Each family is treated as a single pool of interchangeable units for this scenario. "
                "Item-level purchasing requires SKU stock, case sizes and supplier constraints.",
            )
            + 4
        )
    y = paragraph(
        y,
        "LightGBM forecasts sales using the historical Favorita calendar. Flags mark differences of at least "
        "25% and 5 units from the median of the prior eight matching weekdays.",
        9.5,
        MUTED,
    )
    if stock:
        proposal = plan["recommendation"]
        alternative = proposal["alternative"]
        scenarios = [
            ("No new order", 0, plan["inventory"]["base"]),
            ("Proposed order", proposal["units"], proposal["after"]),
            (alternative["label"], alternative["units"], alternative["after"]),
        ]
        # Keep the closing comparison together and away from the footer.
        if y <= 671:
            y = max(642, y + 15)
            text(left, y, "Delivery scenarios", 13.2, GREEN, True)
            y += 10
            box(left, y, right - left, 20, GREEN)
            text(left + 6, y + 14, "Scenario", 9, "#FFFFFF", True)
            columns = [left + 278, left + 395, right - 6]
            for x, label in zip(columns, ["Order units", "Unmet units", "Final stock"]):
                text(x, y + 14, label, 9, "#FFFFFF", True, True)
            y += 20
            for i, (label, units, projection) in enumerate(scenarios):
                if i % 2 == 0:
                    box(left, y, right - left, 21, LIGHT)
                text(left + 6, y + 14, label, 9.5)
                values = [f"{units:,}", f"{projection['unmet']:,.1f}", f"{projection['end_stock']:,.1f}"]
                for x, number in zip(columns, values):
                    text(x, y + 14, number, 9.5, NAVY, align_right=True)
                y += 21
    pdf.showPage()

    heading(2, "Daily projection and agent choices")
    frame = daily_export(plan)
    if stock:
        fields = [
            "forecast",
            "confirmed_inbound",
            "unmet_without_order",
            "suggested_receipt",
            "closing_with_order",
            "unmet_with_order",
        ]
        labels = ["Demand", "Inbound", "Original gap", "New receipt", "End stock*", "New gap"]
    else:
        fields = ["forecast", forecast["comparison"], "promoted_items"]
        labels = ["Demand", "Comparison", "Promoted items"]
    span = (right - left - 73) / len(fields)
    box(left, 178, right - left, 21, GREEN)
    text(left + 5, 192, "Date", 8.3, "#FFFFFF", True)
    for i, label in enumerate(labels):
        text(left + 73 + (i + 1) * span - 4, 192, label, 8.2, "#FFFFFF", True, True)
    y = 199
    for i, row in frame.iterrows():
        if i % 2 == 0:
            box(left, y, right - left, 17, LIGHT)
        text(left + 5, y + 12, row["date"], 8.6)
        for j, field in enumerate(fields):
            value = row[field]
            number = f"{value:,.1f}" if field != "promoted_items" else str(int(value))
            shade = ORANGE if field.startswith("unmet") and value > 0 else NAVY
            size = min(8.3, (span - 7) / pdf.stringWidth(number, "Helvetica", 1))
            text(left + 73 + (j + 1) * span - 4, y + 12, number, size, shade, align_right=True)
        y += 17
    note = (
        "* End stock includes the suggested receipt once it arrives. Original and new gaps show unmet units "
        "without and with the new order. Both scenarios include scheduled inbound deliveries."
        if stock
        else (
            "The comparison repeats the last observed week."
            if forecast["comparison"] == "last_week"
            else "The comparison reruns the model with zero promotions."
        )
        + " Promoted items are the scheduled counts used for the main forecast."
    )
    y = paragraph(y + 16, note, 9, MUTED) + 16
    text(left, y, "Agent choices", 13.2, GREEN, True)
    y += 19
    for item in plan["trace"]:
        if item["role"] == "Supervisor":
            continue
        text(left, y, item["role"], 10, NAVY, True)
        text(left + 110, y, item["tool"].replace("_", " ").capitalize(), 10, NAVY)
        text(right, y, item["decision"], 9.2, MUTED, align_right=True)
        y += 20
    y = paragraph(
        y + 9,
        "Flagged forecast dates are candidates for review. The historical sales data does not "
        "contain observed inventory, replenishment records or realized future sales.",
        9.5,
        MUTED,
    )
    pdf.showPage()
    pdf.save()
    return output.getvalue()
