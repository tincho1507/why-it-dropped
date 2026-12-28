"""Every symptom must exist in SQL, stand out from noise and have no unplanned twin."""

import hashlib
from collections import defaultdict
from statistics import median, pstdev

import pytest

from why_it_dropped.simulate import build

MONTHS = [f"2025-{m:02}" for m in range(1, 13)] + [f"2026-{m:02}" for m in range(1, 7)]
ZONES = ("north", "south", "east", "west")


@pytest.fixture(scope="module")
def units(db):
    table = defaultdict(int)
    for product, zone, month, total in db.execute(
        "SELECT product_id, zone, substr(sale_date, 1, 7), SUM(units) FROM sales GROUP BY 1, 2, 3"
    ):
        table[product, zone, month] = total
    return table


@pytest.fixture(scope="module")
def products(db):
    return [row[0] for row in db.execute("SELECT product_id FROM products")]


def planned(product, zone, month):
    """Return whether a product, zone and month belongs to a planted event."""
    return (
        (product, zone, month) == ("A-200", "north", "2026-03")
        or (product, zone, month) == ("B-110", "south", "2025-11")
        or (zone == "east" and month >= "2026-02" and product != "A-200")
        or (zone == "north" and month == "2026-01")
        or (product, zone, month) == ("D-050", "south", "2025-06")
        or (product == "E-420" and month >= "2026-04")
        or (product, zone, month) == ("F-015", "west", "2025-10")
        or (product, zone, month) == ("A-200", "east", "2026-04")
    )


def ratio(units, product, zone, month):
    normal = [units[product, zone, m] for m in MONTHS if not planned(product, zone, m)]
    return units[product, zone, month] / median(normal)


def noise(units, products):
    return [
        ratio(units, p, z, m)
        for p in products for z in ZONES for m in MONTHS if not planned(p, z, m)
    ]  # fmt: skip


def margins(db):
    rows = db.execute("""
        SELECT s.month, revenue, revenue - cost - shipping, (revenue - cost - shipping) / revenue
        FROM (SELECT substr(sale_date, 1, 7) AS month, SUM(units * unit_price) AS revenue,
                     SUM(units * unit_cost) AS cost
              FROM sales JOIN products USING (product_id) GROUP BY 1) s
        JOIN (SELECT month, SUM(total_cost) AS shipping FROM shipping_costs GROUP BY 1) c
          ON c.month = s.month""")
    return {month: rest for month, *rest in rows}


def test_same_seed_same_data(db_path, tmp_path):
    build(tmp_path / "again.db")
    digest = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (db_path, tmp_path / "again.db")]
    assert digest[0] == digest[1]


def test_table_sizes(db):
    for table, count in (("products", 12), ("customers", 40), ("suppliers", 6)):
        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == count


@pytest.mark.parametrize(
    ("product", "zone", "month"),
    [
        ("A-200", "north", "2026-03"),
        ("B-110", "south", "2025-11"),
        ("F-015", "west", "2025-10"),
        ("A-200", "east", "2026-04"),
    ],
)
def test_product_zone_drops(units, products, product, zone, month):
    spread = pstdev(noise(units, products))
    value = ratio(units, product, zone, month)
    assert value < 0.65
    assert (1 - value) / spread > 5


def test_nothing_else_moves(units, products):
    """No product, zone or month outside the planted events drops noticeably."""
    values = noise(units, products)
    assert min(values) > 0.78
    assert pstdev(values) > 0.03  # Sales do vary from month to month.


def test_case_1_hold_only_touches_its_product_and_zone(db, units, products):
    supplied = db.execute("""SELECT product_id, zone FROM product_suppliers
        JOIN suppliers USING (supplier_id) WHERE name = 'Brightwell Manufacturing'""").fetchall()
    assert supplied == [("A-200", "north")]
    empty = db.execute("""SELECT DISTINCT product_id, zone FROM stock WHERE units_on_hand < 10
        AND snapshot_date BETWEEN '2026-03-01' AND '2026-04-15'""").fetchall()
    assert empty == [("A-200", "north")]
    for zone in ("south", "east", "west"):
        assert ratio(units, "A-200", zone, "2026-03") > 0.85


def test_case_2_price_goes_back_up_only_there(db):
    rows = db.execute("""SELECT product_id, zone, list_price FROM prices
        WHERE valid_from BETWEEN '2025-10-01' AND '2025-11-30'""").fetchall()
    assert rows == [("B-110", "south", 62.0)]
    fixed = db.execute("""SELECT list_price FROM prices WHERE product_id = 'B-110'
        AND zone = 'south' AND valid_from = '2025-12-01'""").fetchone()
    assert fixed == (54.0,)


def test_case_3_east_drops_because_one_customer_leaves(db, units, products):
    def total(zone, month):
        return sum(units[p, zone, month] for p in products)

    assert total("east", "2026-02") < 0.7 * total("east", "2026-01")
    for zone in ("south", "west"):
        assert total(zone, "2026-02") > 0.9 * total(zone, "2026-01")
    last, bought_a200 = db.execute("""SELECT MAX(sale_date), SUM(product_id = 'A-200')
        FROM sales JOIN customers USING (customer_id) WHERE name = 'Hartnell Stores'""").fetchone()
    assert last <= "2026-01-31"
    assert bought_a200 == 0
    active = db.execute("""SELECT COUNT(DISTINCT customer_id) FROM sales
        WHERE sale_date >= '2026-02-01' AND sale_date < '2026-03-01'""").fetchone()[0]
    assert active == 39


def test_case_4_returns(db):
    def returned(product, zone):
        rows = dict(db.execute("""SELECT substr(return_date, 1, 7), SUM(units) FROM returns
            WHERE product_id = ? AND zone = ? GROUP BY 1""", (product, zone)))  # fmt: skip
        return [rows.get(m, 0) for m in MONTHS]

    august = MONTHS.index("2025-08")
    west = returned("C-310", "west")
    others = west[:august] + west[august + 1 :]
    assert west[august] > 2.5 * max(others)
    for zone in ("north", "south", "east"):
        assert returned("C-310", zone)[august] < 20
    assert returned("C-301", "west")[august] < 20


def test_case_5_margin(db):
    data = margins(db)
    before = [data[m] for m in MONTHS[:11]]
    revenue, amount, rate = data["2025-12"]
    assert revenue > median(row[0] for row in before)
    assert amount < 0.85 * min(row[1] for row in before)
    assert (median(row[2] for row in before) - rate) / pstdev(row[2] for row in before) > 5


def test_case_5_sql_shows_only_the_shipping_total(db):
    columns = [row[1] for row in db.execute("PRAGMA table_info(shipping_costs)")]
    assert columns == ["month", "zone", "total_cost"]


def test_case_5_shipping_is_the_only_driver(db, units, products):
    """Mix, prices and unit costs hold still, so gross margin before shipping does not move."""
    gross = dict(
        db.execute("""SELECT substr(sale_date, 1, 7),
        1 - SUM(units * unit_cost) / SUM(units * unit_price)
        FROM sales JOIN products USING (product_id) GROUP BY 1""")
    )
    assert abs(gross["2025-12"] - gross["2025-10"]) < 0.01


def test_case_6_all_products_only_north(units, products):
    for product in products:
        assert ratio(units, product, "north", "2026-01") < 0.55
        assert ratio(units, product, "north", "2026-02") > 0.8
        for zone in ("south", "east", "west"):
            assert ratio(units, product, zone, "2026-01") > 0.8


def test_case_7_july_is_normal_and_june_is_not(db):
    rows = dict(
        db.execute("""SELECT substr(sale_date, 1, 7), SUM(units) FROM sales
        WHERE product_id = 'D-050' GROUP BY 1""")
    )
    usual = median(rows[m] for m in MONTHS[:5])
    assert rows["2025-07"] < 0.65 * rows["2025-06"]
    assert 0.9 < rows["2025-07"] / usual < 1.1
    raised = db.execute("""SELECT DISTINCT valid_from FROM prices WHERE product_id = 'D-050'
        AND valid_from > '2025-01-01'""").fetchall()
    assert raised == [("2025-08-01",)]


def test_case_8_every_zone_runs_out(units, db):
    total = sum(units["E-420", z, "2026-05"] for z in ZONES)
    april = sum(units["E-420", z, "2026-04"] for z in ZONES)
    assert total < 0.2 * april
    left = db.execute("""SELECT MAX(units_on_hand) FROM stock WHERE product_id = 'E-420'
        AND snapshot_date > '2026-05-10'""").fetchone()[0]
    assert left < 15


@pytest.mark.parametrize(
    ("product", "zone", "month", "previous"),
    [("F-015", "west", "2025-10", "2025-09"), ("A-200", "east", "2026-04", "2026-03")],
)
def test_unexplained_cases_look_normal_otherwise(db, product, zone, month, previous):
    changed = db.execute("""SELECT COUNT(*) FROM prices WHERE product_id = ? AND zone = ?
        AND valid_from > '2025-01-01'""", (product, zone)).fetchone()[0]  # fmt: skip
    assert changed == 0

    levels = [
        row[0] for row in db.execute("""SELECT units_on_hand FROM stock WHERE product_id = ?
        AND zone = ? AND substr(snapshot_date, 1, 7) != ?""", (product, zone, month))
    ]  # fmt: skip
    current = [
        row[0] for row in db.execute("""SELECT units_on_hand FROM stock WHERE product_id = ?
        AND zone = ? AND substr(snapshot_date, 1, 7) = ?""", (product, zone, month))
    ]  # fmt: skip
    assert min(current) > 30
    assert median(current) >= 0.8 * median(levels)

    def by_customer(which):
        query = """SELECT customer_id, SUM(units) FROM sales WHERE product_id = ?
            AND zone = ? AND substr(sale_date, 1, 7) = ? GROUP BY 1"""
        return dict(db.execute(query, (product, zone, which)))

    then, now = by_customer(previous), by_customer(month)
    assert set(then) == set(now)
    assert all(now[c] < 0.85 * then[c] for c in then)
