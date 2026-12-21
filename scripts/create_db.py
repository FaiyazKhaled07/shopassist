"""
Create the fake ShopNest database (SQLite).

Run from the project folder:
    python scripts/create_db.py

Creates data/shop.db with three tables: customers, orders, refund_requests.
Dates are calculated relative to TODAY, so the test scenarios
(e.g. "delivered 2 days ago") stay correct whenever you regenerate the database.
"""

import os
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("SHOP_DB_PATH", PROJECT_ROOT / "data" / "shop.db"))

random.seed(42)  # same "random" orders every time we run the script
TODAY = date.today()


def days_ago(n):
    """Return the date n days before today as 'YYYY-MM-DD' text."""
    return (TODAY - timedelta(days=n)).isoformat()


# ---------------------------------------------------------------------------
# Fake data
# ---------------------------------------------------------------------------
# (customer_id, name, phone, email, city)
CUSTOMERS = [
    ("C001", "Rahim Uddin", "01700000001", "rahim@example.com", "Dhaka"),
    ("C002", "Nusrat Jahan", "01700000002", "nusrat@example.com", "Dhaka"),
    ("C003", "Tanvir Hasan", "01700000003", "tanvir@example.com", "Chattogram"),
    ("C004", "Farzana Akter", "01700000004", "farzana@example.com", "Sylhet"),
    ("C005", "Sabbir Ahmed", "01700000005", "sabbir@example.com", "Dhaka"),
    ("C006", "Mithila Rahman", "01700000006", "mithila@example.com", "Rajshahi"),
    ("C007", "Arif Hossain", "01700000007", "arif@example.com", "Khulna"),
    ("C008", "Sadia Islam", "01700000008", "sadia@example.com", "Dhaka"),
]
CUSTOMER_CITY = {c[0]: c[4] for c in CUSTOMERS}

# product_name: (category, unit_price_bdt)
PRODUCTS = {
    "Wireless Earbuds": ("Electronics", 2500),
    "Smart Watch": ("Electronics", 4500),
    "Laptop": ("Electronics", 65000),
    "Power Bank 10000mAh": ("Electronics", 1800),
    "Cotton Panjabi": ("Fashion", 1800),
    "Women's Kurti": ("Fashion", 1500),
    "Leather Wallet": ("Fashion", 900),
    "Backpack": ("Fashion", 2200),
    "Rice Cooker": ("Home Appliances", 3800),
    "Electric Kettle": ("Home Appliances", 1600),
    "Table Fan": ("Home Appliances", 3200),
    "Organic Honey 500g": ("Groceries", 650),
    "Premium Tea 400g": ("Groceries", 450),
    "Face Cream": ("Beauty & Personal Care", 1200),
    "Gift Card 1000 BDT": ("Gift Cards", 1000),
}

PAYMENT_METHODS = ["bKash", "Nagad", "Card", "Cash on Delivery"]


def make_order(order_id, customer_id, product, qty, payment, status,
               order_age_days, delivered_age_days=None):
    """Build one order row. Ages are 'how many days ago'."""
    category, price = PRODUCTS[product]
    delivery_date = days_ago(delivered_age_days) if delivered_age_days is not None else None
    return (
        order_id, customer_id, product, category, qty, price, price * qty,
        payment, status, days_ago(order_age_days), delivery_date,
        CUSTOMER_CITY[customer_id],
    )


# Hand-made scenario orders: each one tests a specific policy rule.
SCENARIO_ORDERS = [
    # 1041: delivered 5 days ago -> change-of-mind return still allowed (within 7 days)
    make_order(1041, "C002", "Cotton Panjabi", 1, "Nagad", "delivered", 8, 5),
    # 1042: delivered 2 days ago -> damaged item, eligible for full refund
    make_order(1042, "C001", "Wireless Earbuds", 1, "bKash", "delivered", 5, 2),
    # 1043: delivered 20 days ago -> OUTSIDE the 7-day return window
    make_order(1043, "C003", "Rice Cooker", 1, "Card", "delivered", 25, 20),
    # 1044: shipped yesterday, not delivered yet -> "where is my order?"
    make_order(1044, "C004", "Smart Watch", 1, "bKash", "shipped", 2),
    # 1045: processing (ordered today) -> can still be cancelled
    make_order(1045, "C005", "Backpack", 1, "Cash on Delivery", "processing", 0),
    # 1046: already cancelled
    make_order(1046, "C006", "Table Fan", 1, "Nagad", "cancelled", 10),
    # 1047: groceries delivered yesterday -> NOT returnable for change of mind
    make_order(1047, "C008", "Organic Honey 500g", 2, "bKash", "delivered", 4, 1),
    # 1048: expensive laptop delivered 3 days ago, paid by card -> high-value refund case
    make_order(1048, "C007", "Laptop", 1, "Card", "delivered", 8, 3),
]


def random_order(order_id):
    """Generate a realistic random order (fixed seed keeps it repeatable)."""
    customer_id = random.choice(CUSTOMERS)[0]
    product = random.choice(list(PRODUCTS))
    qty = random.choice([1, 1, 1, 2])
    payment = random.choice(PAYMENT_METHODS)
    status = random.choices(
        ["delivered", "shipped", "processing", "cancelled"],
        weights=[60, 15, 15, 10],
    )[0]

    # Delivery takes 2-3 days in Dhaka, 3-5 days outside Dhaka
    city = CUSTOMER_CITY[customer_id]
    transit_days = random.randint(2, 3) if city == "Dhaka" else random.randint(3, 5)

    if status == "delivered":
        order_age = random.randint(transit_days + 1, 60)
        return make_order(order_id, customer_id, product, qty, payment, status,
                          order_age, order_age - transit_days)
    if status == "shipped":
        order_age = random.randint(1, transit_days - 1)
    elif status == "processing":
        order_age = random.randint(0, 1)
    else:  # cancelled
        order_age = random.randint(1, 30)
    return make_order(order_id, customer_id, product, qty, payment, status, order_age)


# ---------------------------------------------------------------------------
# Database schema
# ---------------------------------------------------------------------------
SCHEMA = """
DROP TABLE IF EXISTS refund_requests;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    phone       TEXT NOT NULL,
    email       TEXT NOT NULL,
    city        TEXT NOT NULL
);

CREATE TABLE orders (
    order_id       INTEGER PRIMARY KEY,
    customer_id    TEXT NOT NULL REFERENCES customers(customer_id),
    product_name   TEXT NOT NULL,
    category       TEXT NOT NULL,
    quantity       INTEGER NOT NULL,
    unit_price_bdt INTEGER NOT NULL,
    total_bdt      INTEGER NOT NULL,
    payment_method TEXT NOT NULL,
    status         TEXT NOT NULL,   -- processing | shipped | delivered | cancelled
    order_date     TEXT NOT NULL,   -- YYYY-MM-DD
    delivery_date  TEXT,            -- NULL until delivered
    delivery_city  TEXT NOT NULL
);

CREATE TABLE refund_requests (
    refund_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    INTEGER NOT NULL REFERENCES orders(order_id),
    reason      TEXT NOT NULL,
    amount_bdt  INTEGER NOT NULL,
    status      TEXT NOT NULL,      -- approved | rejected (decided by a human)
    created_at  TEXT NOT NULL,
    reviewed_by TEXT,               -- who approved/rejected it
    review_note TEXT                -- reason given by the reviewer
);
"""

def main(db_path=DB_PATH):
    random.seed(42)  # same orders on every call, even when called twice in one process
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    random_orders = [random_order(i) for i in range(1001, 1041)]
    all_orders = random_orders + SCENARIO_ORDERS

    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", CUSTOMERS)
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            all_orders,
        )

        # Quick summary so we can check it worked
        n_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        n_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        print(f"Database created: {db_path}")
        print(f"Customers: {n_customers} | Orders: {n_orders} | Today: {TODAY}")

        print("\nOrders by status:")
        for status, count in conn.execute(
            "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY status"
        ):
            print(f"  {status:<11} {count}")

        print("\nScenario orders (1041-1048):")
        for row in conn.execute(
            "SELECT order_id, product_name, status, order_date, delivery_date, total_bdt "
            "FROM orders WHERE order_id >= 1041 ORDER BY order_id"
        ):
            print(f"  #{row[0]}  {row[1]:<20} {row[2]:<11} "
                  f"ordered {row[3]}  delivered {row[4] or '-':<10}  {row[5]} BDT")
    conn.close()


if __name__ == "__main__":
    main()