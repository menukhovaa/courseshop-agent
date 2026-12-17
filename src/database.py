"""SQLite data access. Email must come from the trusted session, not the LLM."""
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from src.policies import TODAY, refund_policy, certificate_policy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "shop.db"
DEFAULT_SQL = ROOT / "data" / "shop.sql"

# Excludes customer comments (untrusted text), contact details and other
# customers' rows. All lookups below add a parameterized owner condition.
ORDER_SELECT = """
SELECT o.id, co.title, o.amount, o.status, o.created_at, o.progress_pct,
       co.start_date, r.created_at AS refund_date,
       cert.created_at AS certificate_date
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id
JOIN courses AS co ON co.id = o.course_id
LEFT JOIN refunds AS r ON r.order_id = o.id
LEFT JOIN certificates AS cert ON cert.order_id = o.id
WHERE c.email = ? COLLATE NOCASE
"""


def normalize_email(email: str | None) -> str | None:
    if not isinstance(email, str):
        return None
    email = email.strip().lower()
    if len(email) > 254 or not re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", email):
        return None
    return email


def initialize_database(path: Path, sql_path: Path = DEFAULT_SQL) -> None:
    """Create a fresh DB only; import the fixture then verify FK integrity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally overwriting a live database.
    with path.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(Path(sql_path).read_text(encoding="utf-8"))
            conn.execute("PRAGMA foreign_keys=ON")
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Database integrity check failed")
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Foreign key violations in fixture")
    except Exception:
        path.unlink(missing_ok=True)
        raise


class ShopDB:
    def __init__(self, path: Path = DEFAULT_DB):
        self.path = Path(path).resolve()

    @contextmanager
    def _connection(self, write: bool = False):
        # mode=rw/ro prevents silently creating an empty database.
        mode = "rw" if write else "ro"
        with closing(sqlite3.connect(
            self.path.as_uri() + "?mode=" + mode, uri=True, timeout=5
        )) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                if write:
                    # Acquire the write lock BEFORE checking eligibility.
                    conn.execute("BEGIN IMMEDIATE")
                yield conn

    @staticmethod
    def _find(conn, email, order_id):
        row = conn.execute(ORDER_SELECT + " AND o.id = ?",
                           (email, order_id)).fetchone()
        return dict(row) if row else None

    def list_orders(self, email: str | None) -> dict:
        email = normalize_email(email)
        if email is None:
            return {"ok": False, "code": "email_required"}
        with self._connection() as conn:
            rows = conn.execute(ORDER_SELECT + " ORDER BY o.id", (email,))
            return {"ok": True, "code": "orders",
                    "orders": [dict(row) for row in rows]}

    def get_order(self, email: str | None, order_id: str) -> dict:
        email = normalize_email(email)
        if email is None:
            return {"ok": False, "code": "email_required"}
        if not isinstance(order_id, str):
            return {"ok": False, "code": "invalid_order_id"}
        with self._connection() as conn:
            order = self._find(conn, email, order_id)
        # Same response for nonexistent and another customer's order.
        if order is None:
            return {"ok": False, "code": "order_not_found"}
        return {"ok": True, "code": "order", "order": order}

    def check_refund(self, email: str | None, order_id: str) -> dict:
        result = self.get_order(email, order_id)
        return refund_policy(result["order"]) if result["ok"] else result

    def check_certificate(self, email: str | None, order_id: str) -> dict:
        result = self.get_order(email, order_id)
        return certificate_policy(result["order"]) if result["ok"] else result

    def issue_refund(self, email: str | None, order_id: str,
                     reason: str = "Запрос покупателя") -> dict:
        email = normalize_email(email)
        if email is None:
            return {"ok": False, "code": "email_required"}
        if not isinstance(order_id, str):
            return {"ok": False, "code": "invalid_order_id"}
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            return {"ok": False, "code": "invalid_reason"}
        with self._connection(write=True) as conn:
            order = self._find(conn, email, order_id)
            if order is None:
                return {"ok": False, "code": "order_not_found"}
            decision = refund_policy(order)
            if not decision["ok"]:
                return decision
            conn.execute(
                "INSERT INTO refunds(order_id, amount, created_at, reason) "
                "VALUES (?, ?, ?, ?)",
                (order_id, order["amount"], TODAY.isoformat(), reason.strip()))
            updated = conn.execute(
                "UPDATE orders SET status='refunded' WHERE id=? AND status='paid'",
                (order_id,))
            if updated.rowcount != 1:
                raise RuntimeError("Refund status update failed")
            # Context manager commits both writes together, or rolls both back.
            return {"ok": True, "code": "refunded", "order_id": order_id,
                    "amount": order["amount"], "created_at": TODAY.isoformat(),
                    "arrival": "5–10 рабочих дней"}

    def issue_certificate(self, email: str | None, order_id: str) -> dict:
        email = normalize_email(email)
        if email is None:
            return {"ok": False, "code": "email_required"}
        if not isinstance(order_id, str):
            return {"ok": False, "code": "invalid_order_id"}
        with self._connection(write=True) as conn:
            order = self._find(conn, email, order_id)
            if order is None:
                return {"ok": False, "code": "order_not_found"}
            decision = certificate_policy(order)
            if not decision["ok"]:
                return decision
            conn.execute(
                "INSERT INTO certificates(order_id, created_at) VALUES (?, ?)",
                (order_id, TODAY.isoformat()))
            return {"ok": True, "code": "certificate_issued",
                    "order_id": order_id, "created_at": TODAY.isoformat()}
