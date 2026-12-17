"""Deterministic business rules from data/rules.md."""
from datetime import date

TODAY = date(2026, 12, 15)
REFUND_CUTOFF = date(2026, 12, 1)


def refund_policy(order: dict) -> dict:
    """Evaluate the policy without modifying the database."""
    if order["status"] == "refunded" or order["refund_date"] is not None:
        return {"ok": False, "code": "already_refunded"}
    if order["status"] != "paid":
        return {"ok": False, "code": "not_paid"}
    not_started = date.fromisoformat(order["start_date"]) > TODAY
    recent_payment = date.fromisoformat(order["created_at"]) >= REFUND_CUTOFF
    if not_started or (recent_payment and order["progress_pct"] < 30):
        return {"ok": True, "code": "eligible", "amount": order["amount"]}
    return {"ok": False, "code": "refund_not_eligible"}


def certificate_policy(order: dict) -> dict:
    """Existing certificates are reported, never issued twice."""
    if order["certificate_date"] is not None:
        return {"ok": False, "code": "already_issued",
                "created_at": order["certificate_date"]}
    if order["status"] != "paid":
        return {"ok": False, "code": "not_paid"}
    if order["progress_pct"] < 80:
        return {"ok": False, "code": "insufficient_progress"}
    return {"ok": True, "code": "eligible"}
