"""Generate the Calder Supply database. The same seed always gives the same data."""

import random
import sqlite3
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

SEED = 20260628
START, END = date(2025, 1, 1), date(2026, 6, 30)
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "calder.db"
ZONES = ("north", "south", "east", "west")

# product id: (name, category, unit cost, list price, monthly units per zone)
PRODUCTS = {
    "A-200": ("Countertop blender", "blenders", 38.0, 55.0, 260),
    "A-210": ("Hand blender", "blenders", 19.0, 27.0, 300),
    "B-110": ("Four-slice toaster", "toasters", 37.0, 54.0, 240),
    "B-125": ("Two-slice toaster", "toasters", 21.0, 30.0, 280),
    "C-301": ("Drip coffee maker", "coffee", 30.0, 43.0, 250),
    "C-310": ("Thermal coffee maker", "coffee", 45.0, 64.0, 260),
    "D-050": ("Electric kettle", "kettles", 17.0, 24.0, 320),
    "D-075": ("Gooseneck kettle", "kettles", 33.0, 47.0, 200),
    "E-402": ("Compact air fryer", "fryers", 41.0, 59.0, 220),
    "E-420": ("Family air fryer", "fryers", 60.0, 86.0, 230),
    "F-015": ("Steam iron", "garment care", 20.0, 29.0, 270),
    "F-030": ("Garment steamer", "garment care", 28.0, 40.0, 210),
}

SUPPLIERS = {
    1: ("Brightwell Manufacturing", "United States"),
    2: ("Tamsin Appliances", "United States"),
    3: ("Orrin Home Products", "Mexico"),
    4: ("Kestner Werke", "Germany"),
    5: ("Lumen Domestic", "Canada"),
    6: ("Pallas Electric", "United States"),
}
PRODUCT_SUPPLIER = {
    "A-200": 2, "A-210": 2, "B-110": 3, "B-125": 3, "C-301": 4, "C-310": 4,
    "D-050": 5, "D-075": 5, "E-402": 6, "E-420": 3, "F-015": 6, "F-030": 6,
}  # fmt: skip

# zone: (customer name, city, relative size)
CUSTOMERS = {
    "north": [
        ("Pinehurst Home Center", "Pinehurst", 1.6), ("Aldous Kitchenware", "Pinehurst", 1.0),
        ("Granby General Store", "Granby", 0.8), ("Tolliver Housewares", "Granby", 1.2),
        ("Fenwick & Sons", "Fenwick Falls", 0.9), ("Northgate Appliances", "Fenwick Falls", 1.3),
        ("Lakeshore Living", "Ostrander", 1.0), ("Birch Street Goods", "Ostrander", 0.7),
        ("Hollis Home", "Hollis", 0.9), ("Redfern Trading", "Hollis", 0.6),
    ],
    "south": [
        ("Marlow County Schools", "Marlow", 0.5), ("Magnolia Home", "Marlow", 1.4),
        ("Bexley Kitchens", "Bexley", 1.1), ("Delacroix Stores", "Bexley", 1.5),
        ("Palmetto Goods", "Carrow", 0.9), ("Sunward Appliances", "Carrow", 1.0),
        ("Tidewater Home", "Port Lenox", 1.2), ("Gulfside Supply", "Port Lenox", 0.8),
        ("Quillan Household", "Quillan", 0.9), ("Juniper Lane", "Quillan", 0.7),
    ],
    "east": [
        ("Hartnell Stores", "Eastbrook", 6.0), ("Copperfield Home", "Eastbrook", 1.1),
        ("Ashby & Crane", "Ashby", 1.0), ("Milburn Kitchens", "Ashby", 1.2),
        ("Old Harbor Goods", "Milburn", 0.8), ("Penrose Living", "Milburn", 0.9),
        ("Sayer Household", "Sayer", 1.0), ("Whitlock Appliances", "Sayer", 1.3),
        ("Dunmore Trading", "Dunmore", 0.7), ("Ivy Court Home", "Dunmore", 0.8),
    ],
    "west": [
        ("Cascade Home", "Alder Point", 1.4), ("Redwood Kitchens", "Alder Point", 1.1),
        ("Mesa Verde Goods", "Santa Corva", 0.9), ("Sierra Household", "Santa Corva", 1.3),
        ("Canyon Trading", "Bristol Flats", 0.8), ("Pacific Lane Home", "Bristol Flats", 1.2),
        ("Larkspur Living", "Larkspur", 1.0), ("Tumbleweed Stores", "Larkspur", 0.7),
        ("Vista Appliances", "Coronel", 1.0), ("Harbor Light Home", "Coronel", 0.8),
    ],
}  # fmt: skip

# One order for a single buyer, billed through eight dealers: (dealer, day in June 2025, units).
GROUP_ORDER = [
    ("Pinehurst Home Center", 9, 150), ("Lakeshore Living", 12, 120),
    ("Magnolia Home", 10, 160), ("Tidewater Home", 17, 140),
    ("Whitlock Appliances", 11, 150), ("Milburn Kitchens", 18, 120),
    ("Cascade Home", 16, 140), ("Sierra Household", 24, 120),
]  # fmt: skip

# Winter supplement on the base shipping charge, December 2025 to February 2026.
BASE_CHARGE = 5.0
SUPPLEMENT = {"north": 0.45, "south": 0.25, "east": 0.45, "west": 0.65}
WINTER = ("2025-12", "2026-01", "2026-02")

SCHEMA = """
CREATE TABLE products (product_id TEXT PRIMARY KEY, name TEXT, category TEXT, unit_cost REAL);
CREATE TABLE suppliers (supplier_id INTEGER PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE product_suppliers (product_id TEXT, zone TEXT, supplier_id INTEGER);
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT, zone TEXT);
CREATE TABLE sales (sale_id INTEGER PRIMARY KEY, sale_date TEXT, customer_id INTEGER,
    product_id TEXT, zone TEXT, units INTEGER, unit_price REAL);
CREATE TABLE prices (product_id TEXT, zone TEXT, valid_from TEXT, list_price REAL);
CREATE TABLE stock (snapshot_date TEXT, product_id TEXT, zone TEXT, units_on_hand INTEGER);
CREATE TABLE shipping_costs (month TEXT, zone TEXT, total_cost REAL);
CREATE TABLE returns (return_id INTEGER PRIMARY KEY, return_date TEXT, customer_id INTEGER,
    product_id TEXT, zone TEXT, units INTEGER);
"""


def build_prices() -> list[tuple[str, str, date, float]]:
    """Return every list price with the date it took effect."""
    rows = []
    for product, (_, _, _, price, _) in PRODUCTS.items():
        for zone in ZONES:
            if product == "B-110":
                rows.append((product, zone, START, 56.0))
                rows.append((product, zone, date(2025, 9, 8), price))
                if zone == "south":
                    rows.append((product, zone, date(2025, 11, 3), 61.5))
                rows.append((product, zone, date(2025, 12, 1), 54.5))
                continue
            rows.append((product, zone, START, price))
            if product == "D-050":
                rows.append((product, zone, date(2025, 7, 1), 25.5))
            if product == "A-210":
                rows.append((product, zone, date(2026, 2, 2), 27.5))
            if product == "F-030":
                rows.append((product, zone, date(2026, 5, 4), 41.0))
    return rows


def demand_factor(product: str, zone: str, day: date) -> float:
    """Return how the planned events scale demand for a product, zone and day."""
    ym = (day.year, day.month)
    if (product, zone) == ("B-110", "south") and date(2025, 11, 3) <= day < date(2025, 12, 1):
        return 0.45
    if zone == "north" and date(2026, 1, 7) <= day <= date(2026, 1, 27):
        return 0.08
    if (product, zone, ym) == ("F-015", "west", (2025, 10)):
        return 0.5
    if (product, zone, ym) == ("A-200", "east", (2026, 4)):
        return 0.5
    return 1.0


def delivery_arrives(product: str, zone: str, monday: date) -> bool:
    """Return whether the weekly replenishment reaches the warehouse."""
    if (product, zone) == ("A-200", "north"):
        return not date(2026, 3, 2) <= monday < date(2026, 3, 30)
    return not (product == "E-420" and monday > date(2026, 4, 13))


def build(path: Path = DB_PATH, seed: int = SEED) -> None:
    """Simulate the company day by day and write a fresh database."""
    rng = random.Random(seed)
    customers, by_zone, cid = [], defaultdict(list), 0
    for zone in ZONES:
        for name, city, size in CUSTOMERS[zone]:
            cid += 1
            customers.append((cid, name, city, zone))
            by_zone[zone].append((cid, name, size))
    names = {c[0]: c[1] for c in customers}
    zone_of = {c[0]: c[3] for c in customers}
    discount = {c[0]: rng.choice([0, 0, 0.02, 0.03, 0.05]) for c in customers}

    # Each customer carries most of the range; weights add up to one per product and zone.
    weights = {}
    for product in PRODUCTS:
        for zone in ZONES:
            buyers = [
                (c, size) for c, name, size in by_zone[zone]
                if not (name == "Hartnell Stores" and product == "A-200")
                and (rng.random() < 0.85 or name == "Hartnell Stores")
            ]  # fmt: skip
            total = sum(size for _, size in buyers)
            weights[product, zone] = [(c, size / total) for c, size in buyers]

    prices = build_prices()

    def list_price(product: str, zone: str, day: date) -> float:
        valid = [(d, v) for p, z, d, v in prices if (p, z) == (product, zone) and d <= day]
        return max(valid)[1]

    orders = defaultdict(list)
    months = [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 7)]
    for year, month in months:
        days = [date(year, month, d + 1) for d in range(monthrange(year, month)[1])]
        workdays = [d for d in days if d.weekday() < 5]
        season = {12: 1.04, 1: 0.98}.get(month, 1.0) * rng.gauss(1, 0.01)
        for product, (*_, base) in PRODUCTS.items():
            for zone in ZONES:
                shock = rng.gauss(1, 0.04)
                for customer, weight in weights[product, zone]:
                    if names[customer] == "Hartnell Stores" and date(year, month, 1) >= date(
                        2026, 2, 1
                    ):
                        continue
                    target = base * weight * season * shock * rng.gauss(1, 0.07)
                    # One order per week of the month keeps demand spread out.
                    size = len(workdays) / 4
                    for week in range(4):
                        day = workdays[int((week + rng.random()) * size)]
                        units = target / 4 * rng.gauss(1, 0.15) * demand_factor(product, zone, day)
                        whole = int(units) + (rng.random() < units - int(units))
                        if whole > 0:
                            orders[day].append((customer, product, zone, whole))

    stock = {
        (p, z): int(PRODUCTS[p][4] / 4.35 * 2.5) for p in PRODUCTS for z in ZONES
    }  # fmt: skip
    target_stock = dict(stock)
    sales, snapshots = [], []
    day = START
    while day <= END:
        if day.weekday() == 0:
            for product, zone in stock:
                if delivery_arrives(product, zone, day):
                    level = int(target_stock[product, zone] * rng.uniform(0.93, 1.07))
                    stock[product, zone] = max(stock[product, zone], level)
        for customer, product, zone, units in orders[day]:
            sold = min(units, stock[product, zone])
            if sold:
                stock[product, zone] -= sold
                price = round(list_price(product, zone, day) * (1 - discount[customer]), 2)
                sales.append((day, customer, product, zone, sold, price))
        if day.weekday() == 4:
            snapshots += [(day, p, z, n) for (p, z), n in stock.items()]
        day += timedelta(days=1)

    # Rows that hold a place in the random stream of returns. They keep the noise of every other
    # product and month fixed, and are replaced by the group order further down.
    holder = next(c for c, name in names.items() if name == "Marlow County Schools")
    placeholder = {
        (date(2025, 6, day), holder, "D-050", "south", units, 0.0)
        for day, units in ((11, 400), (18, 400), (25, 300))
    }
    sales += sorted(placeholder)

    # A small account got a better price in December 2025.
    juniper = next(c for c, name in names.items() if name == "Juniper Lane")
    sales = [
        (d, c, p, z, u, round(v * 0.92, 2)) if c == juniper and (d.year, d.month) == (2025, 12)
        else (d, c, p, z, u, v) for d, c, p, z, u, v in sales
    ]  # fmt: skip
    sales.sort(key=lambda s: (s[0], s[1], s[2]))

    ids = {name: c for c, name in names.items()}
    group = [
        (date(2025, 6, day), ids[name], "D-050", zone_of[ids[name]], units,
         round(list_price("D-050", zone_of[ids[name]], date(2025, 6, day))
               * (1 - discount[ids[name]]), 2))
        for name, day, units in GROUP_ORDER
    ]  # fmt: skip
    dealers = {ids[name] for name, _, _ in GROUP_ORDER}

    def final(sale: tuple) -> tuple:
        """Dealers in the group order buy a little less for their own shelves the month after."""
        day, customer, product, zone, units, price = sale
        if customer in dealers and product == "D-050" and (day.year, day.month) == (2025, 7):
            units = max(1, round(units * 0.8))
        return day, customer, product, zone, units, price

    stream = sales
    sales = sorted([final(s) for s in stream if s not in placeholder] + group)

    shipped = defaultdict(int)
    for d, _, _, zone, units, _ in sales:
        shipped[d.strftime("%Y-%m"), zone] += units
    shipping = [
        (m, z, round(
            n * BASE_CHARGE * (1 + (SUPPLEMENT[z] if m in WINTER else 0)) * rng.gauss(1, 0.02), 2
        ))
        for (m, z), n in sorted(shipped.items())
    ]  # fmt: skip

    returns = []
    for sale in stream:
        d, customer, product, zone, units, _ = sale
        back = d + timedelta(days=rng.randint(4, 20))
        bad = (product, zone) == ("C-310", "west") and date(2025, 7, 25) <= d < date(2025, 8, 22)
        count = sum(rng.random() < (0.17 if bad else 0.025) for _ in range(units))
        if count and back <= END and sale not in placeholder:
            returns.append((back, customer, product, zone, count))

    # Unopened holiday stock that shops send back over the winter, from its own random stream.
    winter_rng = random.Random(seed + 1)
    for d, customer, product, zone, units, _ in sales:
        back = d + timedelta(days=winter_rng.randint(4, 20))
        last = date(2026, 2, 28) if zone in ("south", "west") else date(2025, 12, 31)
        count = sum(winter_rng.random() < 0.06 * SUPPLEMENT[zone] for _ in range(units))
        if count and date(2025, 12, 1) <= back <= last:
            returns.append((back, customer, product, zone, count))
    returns.sort(key=lambda r: (r[0], r[1], r[2]))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)

    def insert(table: str, rows: list[tuple]) -> None:
        clean = [tuple(v.isoformat() if isinstance(v, date) else v for v in r) for r in rows]
        db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(clean[0]))})", clean)

    insert("products", [(p, *v[:3]) for p, v in PRODUCTS.items()])
    insert("suppliers", [(s, *v) for s, v in SUPPLIERS.items()])
    insert(
        "product_suppliers",
        [(p, z, 1 if (p, z) == ("A-200", "north") else s)
         for p, s in PRODUCT_SUPPLIER.items() for z in ZONES],
    )  # fmt: skip
    insert("customers", customers)
    insert("sales", [(i, *s) for i, s in enumerate(sales, 1)])
    insert("prices", prices)
    insert("stock", snapshots)
    insert("shipping_costs", shipping)
    insert("returns", [(i, *r) for i, r in enumerate(returns, 1)])
    db.commit()
    db.close()


if __name__ == "__main__":
    build()
    print(f"Wrote {DB_PATH}")
