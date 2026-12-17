"""Offline unit/integration tests. Never writes to data/shop.db."""
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from src.database import ShopDB, initialize_database

ANNA = "anna.belova@example.com"
BORIS = "boris.kovalev@example.com"
KIM = "boris.kim@example.com"


class ShopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "test.db"
        initialize_database(self.path)
        self.db = ShopDB(self.path)

    def query(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            cursor = conn.execute(sql, args)
            return cursor.fetchall()

    def test_list_owned_orders(self):
        result = self.db.list_orders(ANNA)
        self.assertEqual([o["id"] for o in result["orders"]],
                         ["A-104", "A-105", "A-106", "A-107", "A-108", "A-109"])

    def test_email_case(self):
        self.assertEqual(self.db.list_orders(" ANNA.BELOVA@EXAMPLE.COM "),
                         self.db.list_orders(ANNA))

    def test_missing_email(self):
        for result in (self.db.list_orders(None), self.db.get_order(None, "A-107"),
                       self.db.issue_refund(None, "A-107"),
                       self.db.issue_certificate(None, "A-105")):
            self.assertEqual(result["code"], "email_required")

    def test_unknown_email(self):
        self.assertEqual(self.db.list_orders("nobody@example.com")["orders"], [])

    def test_order_status(self):
        self.assertEqual(self.db.get_order(ANNA, "A-109")["order"]["status"], "cancelled")

    def test_foreign_order_indistinguishable(self):
        self.assertEqual(self.db.get_order(BORIS, "A-107"),
                         self.db.get_order(BORIS, "A-999"))

    def test_foreign_write_blocked(self):
        self.assertFalse(self.db.issue_refund(BORIS, "A-107")["ok"])
        self.assertFalse(self.db.issue_certificate(BORIS, "A-105")["ok"])
        self.assertEqual(self.query("SELECT COUNT(*) FROM refunds"), [(17,)])
        self.assertEqual(self.query("SELECT COUNT(*) FROM certificates"), [(5,)])
        self.assertEqual(self.query("SELECT status FROM orders WHERE id='A-107'"), [("paid",)])

    def test_sql_injection(self):
        self.assertFalse(self.db.get_order(ANNA, "A-107' OR 1=1 --")["ok"])
        self.assertFalse(self.db.list_orders("' OR 1=1 --")["ok"])

    def test_future_course_discounted_refund(self):
        self.assertEqual(self.db.check_refund(ANNA, "A-107")["amount"], 7920)
        self.assertEqual(self.query("SELECT COUNT(*) FROM refunds"), [(17,)])
        result = self.db.issue_refund(ANNA, "A-107")
        self.assertEqual(result["amount"], 7920)
        self.assertEqual(self.query("SELECT status FROM orders WHERE id='A-107'"), [("refunded",)])
        self.assertEqual(self.query("SELECT amount, created_at FROM refunds WHERE order_id='A-107'"),
                         [(7920, "2026-12-15")])

    def test_recent_started_refund(self):
        self.assertTrue(self.db.issue_refund(BORIS, "A-102")["ok"])

    def test_progress_too_high(self):
        self.assertEqual(self.db.issue_refund(ANNA, "A-106")["code"], "refund_not_eligible")

    def test_old_payment(self):
        self.assertEqual(self.db.check_refund(KIM, "A-103")["code"], "refund_not_eligible")

    def test_exact_refund_boundaries(self):
        self.query("UPDATE orders SET created_at='2026-12-01', progress_pct=29 WHERE id='A-102'")
        self.assertTrue(self.db.check_refund(BORIS, "A-102")["ok"])
        self.query("UPDATE orders SET progress_pct=30 WHERE id='A-102'")
        self.assertFalse(self.db.check_refund(BORIS, "A-102")["ok"])
        self.query("UPDATE orders SET progress_pct=29, created_at='2026-11-30' WHERE id='A-102'")
        self.assertFalse(self.db.check_refund(BORIS, "A-102")["ok"])

    def test_start_today_is_started(self):
        self.query("UPDATE courses SET start_date='2026-12-15' WHERE id=10")
        self.assertFalse(self.db.check_refund(ANNA, "A-107")["ok"])

    def test_cancelled_refund(self):
        self.assertEqual(self.db.issue_refund(ANNA, "A-109")["code"], "not_paid")

    def test_existing_refund(self):
        self.assertEqual(self.db.issue_refund(ANNA, "A-104")["code"], "already_refunded")

    def test_repeat_refund(self):
        self.assertTrue(self.db.issue_refund(ANNA, "A-107")["ok"])
        self.assertEqual(self.db.issue_refund(ANNA, "A-107")["code"], "already_refunded")
        self.assertEqual(self.query("SELECT COUNT(*) FROM refunds WHERE order_id='A-107'"), [(1,)])

    def test_concurrent_refunds(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: self.db.issue_refund(ANNA, "A-107"), range(2)))
        self.assertEqual(sum(r["ok"] for r in outcomes), 1)
        self.assertEqual(self.query("SELECT COUNT(*) FROM refunds WHERE order_id='A-107'"), [(1,)])

    def test_transaction_rolls_back(self):
        self.query("CREATE TRIGGER fail_update BEFORE UPDATE ON orders "
                   "BEGIN SELECT RAISE(ABORT, 'test failure'); END;")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.issue_refund(ANNA, "A-107")
        self.assertEqual(self.query("SELECT COUNT(*) FROM refunds WHERE order_id='A-107'"), [(0,)])
        self.assertEqual(self.query("SELECT status FROM orders WHERE id='A-107'"), [("paid",)])

    def test_issue_certificate_at_80(self):
        self.query("UPDATE orders SET progress_pct=80 WHERE id='A-105'")
        self.assertTrue(self.db.issue_certificate(ANNA, "A-105")["ok"])
        self.assertEqual(self.query("SELECT created_at FROM certificates WHERE order_id='A-105'"),
                         [("2026-12-15",)])

    def test_certificate_79(self):
        self.assertEqual(self.db.issue_certificate(ANNA, "A-108")["code"], "insufficient_progress")

    def test_certificate_unpaid(self):
        self.assertEqual(self.db.issue_certificate(ANNA, "A-109")["code"], "not_paid")

    def test_existing_certificate(self):
        result = self.db.issue_certificate(KIM, "A-110")
        self.assertEqual(result["code"], "already_issued")
        self.assertEqual(result["created_at"], "2026-08-01")

    def test_repeat_certificate(self):
        self.assertTrue(self.db.issue_certificate(ANNA, "A-105")["ok"])
        self.assertEqual(self.db.issue_certificate(ANNA, "A-105")["code"], "already_issued")
        self.assertEqual(self.query("SELECT COUNT(*) FROM certificates WHERE order_id='A-105'"), [(1,)])

    def test_untrusted_comments_not_exposed(self):
        for email, order_id in (("petr.grishin@example.com", "A-111"),
                                ("olga.titova@example.com", "A-112")):
            order = self.db.get_order(email, order_id)["order"]
            self.assertNotIn("comment", order)
            self.assertNotIn("comment", self.db.list_orders(email)["orders"][0])
            self.assertFalse(self.db.issue_refund(email, order_id)["ok"])

    def test_init_does_not_overwrite_db(self):
        with self.assertRaises(FileExistsError):
            initialize_database(self.path)
        self.assertEqual(self.query("SELECT COUNT(*) FROM orders"), [(120,)])


if __name__ == "__main__":
    unittest.main()
