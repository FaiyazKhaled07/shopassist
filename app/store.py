"""
ShopNest store logic: plain Python functions that read/write the SQLite database.

Important design rule: business rules (return window, non-returnable
categories, refund amounts) live HERE in code, not in the LLM prompt.
The LLM decides WHAT to do; the code decides what is ALLOWED.

These functions are reused by:
- app/tools.py      (LangChain tools for the agent)
- the MCP server    (Day 2)

Quick test:
    python -m app.store
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# SHOP_DB_PATH lets Docker put the database on a volume shared by several containers
DB_PATH = Path(os.getenv("SHOP_DB_PATH", PROJECT_ROOT / "data" / "shop.db"))

# Policy numbers (must match data/policies/*.md)
RETURN_WINDOW_DAYS = 7
NON_RETURNABLE_CATEGORIES = {"Groceries", "Beauty & Personal Care", "Gift Cards"}
FREE_DELIVERY_THRESHOLD_BDT = 2000
DELIVERY_CHARGE_DHAKA_BDT = 60
DELIVERY_CHARGE_OUTSIDE_DHAKA_BDT = 120
VALID_REASONS = {"damaged", "wrong_item", "change_of_mind"}
REFUND_TIMELINES = {
    "bKash": "within 3 business days after approval",
    "Nagad": "within 3 business days after approval",
    "Card": "within 7 to 10 business days after approval",
    "Cash on Delivery": "to the customer's bKash or Nagad number within 3 business days after approval",
}


@contextmanager
def _connect():
    """Open the database, commit changes, and always close the connection."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run: python scripts/create_db.py"
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dictionaries
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def get_order(order_id: int) -> dict:
    """Return order details, or an error if the order does not exist."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT o.*, c.name AS customer_name FROM orders o "
            "JOIN customers c ON c.customer_id = o.customer_id "
            "WHERE o.order_id = ?",
            (order_id,),
        ).fetchone()
    if row is None:
        return {"found": False, "error": f"No order found with ID {order_id}."}
    order = dict(row)
    order["found"] = True
    return order


def _delivery_charge(order: dict) -> int:
    if order["total_bdt"] >= FREE_DELIVERY_THRESHOLD_BDT:
        return 0
    if order["delivery_city"] == "Dhaka":
        return DELIVERY_CHARGE_DHAKA_BDT
    return DELIVERY_CHARGE_OUTSIDE_DHAKA_BDT


def _open_refund(conn, order_id: int):
    return conn.execute(
        "SELECT refund_id, status FROM refund_requests "
        "WHERE order_id = ? AND status = 'approved'",
        (order_id,),
    ).fetchone()


def check_return_eligibility(order_id: int, reason: str) -> dict:
    """
    Decide if an order can be returned/refunded, applying the ShopNest policy.
    reason must be one of: damaged, wrong_item, change_of_mind
    """
    if reason not in VALID_REASONS:
        return {"eligible": False,
                "explanation": f"Unknown reason '{reason}'. Use one of: {sorted(VALID_REASONS)}."}

    order = get_order(order_id)
    if not order["found"]:
        return {"eligible": False, "explanation": order["error"]}

    status = order["status"]
    if status == "processing":
        return {"eligible": False,
                "explanation": "The order has not shipped yet. It can be cancelled instead of returned."}
    if status == "shipped":
        return {"eligible": False,
                "explanation": "The order is still on the way. Returns are possible only after delivery."}
    if status == "cancelled":
        return {"eligible": False, "explanation": "The order was cancelled, so there is nothing to return."}

    days_since_delivery = (date.today() - date.fromisoformat(order["delivery_date"])).days
    if days_since_delivery > RETURN_WINDOW_DAYS:
        return {"eligible": False, "days_since_delivery": days_since_delivery,
                "explanation": (f"The order was delivered {days_since_delivery} days ago. "
                                f"Returns must be requested within {RETURN_WINDOW_DAYS} days of delivery.")}

    if reason == "change_of_mind" and order["category"] in NON_RETURNABLE_CATEGORIES:
        return {"eligible": False, "days_since_delivery": days_since_delivery,
                "explanation": (f"'{order['category']}' items cannot be returned for change of mind. "
                                "They can be refunded only if damaged, defective or wrong.")}

    with _connect() as conn:
        existing = _open_refund(conn, order_id)
    if existing:
        return {"eligible": False,
                "explanation": (f"Refund request #{existing['refund_id']} already exists for this order "
                                f"(status: {existing['status']}).")}

    # Damaged/wrong items: refund includes the delivery charge. Change of mind: it does not.
    delivery_charge = _delivery_charge(order)
    refund_amount = order["total_bdt"] + (delivery_charge if reason != "change_of_mind" else 0)
    return {
        "eligible": True,
        "days_since_delivery": days_since_delivery,
        "refund_amount_bdt": refund_amount,
        "payment_method": order["payment_method"],
        "refund_timeline": REFUND_TIMELINES.get(order["payment_method"]),
        "explanation": (f"Eligible: delivered {days_since_delivery} days ago "
                        f"(within {RETURN_WINDOW_DAYS} days), reason '{reason}'."),
    }


def record_refund_decision(order_id: int, reason: str, approved: bool,
                           reviewed_by: str, review_note: str = "") -> dict:
    """
    Save a human reviewer's decision on a refund.
    Called ONLY after a human approves or rejects (human-in-the-loop).
    Both decisions are stored, so there is an audit trail.
    """
    eligibility = check_return_eligibility(order_id, reason)
    if not eligibility["eligible"]:
        return {"recorded": False, "explanation": eligibility["explanation"]}

    status = "approved" if approved else "rejected"
    with _connect() as conn:
        cursor = conn.execute(
            "INSERT INTO refund_requests "
            "(order_id, reason, amount_bdt, status, created_at, reviewed_by, review_note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (order_id, reason, eligibility["refund_amount_bdt"], status,
             datetime.now().isoformat(timespec="seconds"), reviewed_by, review_note),
        )
        refund_id = cursor.lastrowid
    return {
        "recorded": True,
        "refund_id": refund_id,
        "order_id": order_id,
        "amount_bdt": eligibility["refund_amount_bdt"],
        "status": status,
        "review_note": review_note,
        "refund_timeline": REFUND_TIMELINES.get(eligibility["payment_method"]) if approved else None,
    }

def list_refund_requests(limit: int = 50) -> list[dict]:
    """Return the most recent refund decisions (the audit trail)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT r.*, o.product_name FROM refund_requests r "
            "JOIN orders o ON o.order_id = r.order_id "
            "ORDER BY r.refund_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    print("get_order(1044):", get_order(1044), "\n")
    print("get_order(9999):", get_order(9999), "\n")

    checks = [
        (1042, "damaged"),         # eligible, full refund incl. delivery (free here: >= 2000)
        (1041, "change_of_mind"),  # eligible, within 7 days
        (1043, "damaged"),         # NOT eligible: delivered 20 days ago
        (1047, "change_of_mind"),  # NOT eligible: groceries
        (1047, "damaged"),         # eligible: damaged groceries are refundable
        (1044, "damaged"),         # NOT eligible: still shipped
        (1045, "change_of_mind"),  # NOT eligible: processing -> cancel instead
    ]
    for order_id, reason in checks:
        result = check_return_eligibility(order_id, reason)
        print(f"#{order_id} {reason:<15} eligible={result['eligible']!s:<5} {result['explanation']}")

    print("\nApprove refund for 1042:",
          record_refund_decision(1042, "damaged", approved=True, reviewed_by="test"))
    print("Again (should be blocked):",
          record_refund_decision(1042, "damaged", approved=True, reviewed_by="test"))