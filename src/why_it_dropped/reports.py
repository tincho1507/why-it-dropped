"""Write the 100 routine reports of the calendar with figures read from the database."""

import argparse
import csv
import sqlite3
from calendar import month_name
from datetime import date
from pathlib import Path

from why_it_dropped.documents import DOCS_DIR
from why_it_dropped.simulate import DB_PATH, ZONES

CALENDAR = Path(__file__).resolve().parents[2] / "answers" / "calendar.csv"


def _stock(db: sqlite3.Connection, day: date, zone: str, author: str) -> tuple[str, str]:
    """Each shift lead has a layout of their own."""
    rows = db.execute(
        "SELECT product_id, units_on_hand FROM stock WHERE snapshot_date = ? AND zone = ?"
        " ORDER BY product_id",
        (day.isoformat(), zone),
    ).fetchall()
    head = f"From: {author}, {zone.capitalize()} warehouse\nTo: Theo Lang, Warehouse\n\n"
    short, first = f"{month_name[day.month]} {day.day}", author.split()[0]
    if zone == "north":
        lines = "\n".join(f"{product} {units}" for product, units in rows)
        return f"count {short}", f"{head}Theo\n\nFriday count north\n\n{lines}\n\nWalt"
    if zone == "south":
        lines = "\n".join(f"- {product}: {units}" for product, units in rows)
        return f"South, stock on Friday, {short}", f"{head}Theo,\n\n{lines}\n\n{first}"
    if zone == "east":
        lines = "\n".join(f"| {product} | {units} |" for product, units in rows)
        table = f"| product | on hand |\n| --- | --- |\n{lines}"
        return (
            f"Stock east, {short}",
            f"{head}Hi Theo,\n\nOn hand this afternoon:\n\n{table}\n\n{first}",
        )
    lines = ", ".join(f"{product} {units}" for product, units in rows)
    return f"west stock {day.month}/{day.day}", f"{head}{lines}\n\n{first}"


def _monthly(db: sqlite3.Connection, day: date, template: str) -> tuple[str, str]:
    """Totals per zone for the month before, or for June 2026 on its last day."""
    if day == date(2026, 6, 30):
        year, month = 2026, 6
    else:
        year, month = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
    table, column = (
        ("sales", "sale_date") if template == "monthly_orders" else ("returns", "return_date")
    )
    totals = dict(
        db.execute(
            f"SELECT zone, SUM(units) FROM {table} WHERE substr({column}, 1, 7) = ? GROUP BY zone",
            (f"{year}-{month:02}",),
        )
    )
    name = f"{month_name[month]} {year}"
    if template == "monthly_orders":
        lines = "\n".join(f"{zone.capitalize()}: {totals[zone]:,}" for zone in ZONES)
        return (
            f"Units delivered, {name}",
            "From: Rob Keane, Sales\nTo: Lena Ortiz, Sales\n\n"
            f"Units delivered in {month_name[month]}, all products together.\n\n{lines}\n\nRob",
        )
    lines = "\n".join(f"- {zone}: {totals[zone]:,}" for zone in ZONES)
    return (
        f"Returns desk, {name}",
        "From: Paula Finch, Customer service\nTo: Priya Nair, Operations\n\n"
        f"Hello Priya,\n\nUnits booked as returned in {month_name[month]}:\n\n{lines}\n\n"
        f"Total {sum(totals.values()):,}.\n\nPaula",
    )


def render(row: dict[str, str], db: sqlite3.Connection) -> str:
    """Return the full text of one report, header included."""
    day = date.fromisoformat(row["date"])
    if row["template"] == "weekly_stock":
        title, body = _stock(db, day, row["zone"], row["people"])
    else:
        title, body = _monthly(db, day, row["template"])
    header = f"id: {row['id']}\ndate: {row['date']}\ntype: {row['type']}\ntitle: {title}"
    return f"---\n{header}\n---\n\n{body}\n"


def template_rows() -> list[dict[str, str]]:
    """Return the calendar rows that come from a template."""
    with CALENDAR.open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file) if row["template"]]


def main() -> None:
    """Write the reports of one or more templates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", nargs="+")
    args = parser.parse_args()
    db = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    for row in template_rows():
        if row["template"] in args.templates:
            path = DOCS_DIR / f"{row['id']}.md"
            path.write_text(render(row, db), encoding="utf-8")


if __name__ == "__main__":
    main()
