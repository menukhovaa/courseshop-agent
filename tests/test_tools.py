"""Offline tests of the tool protocol, validation and authorization."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.database import ShopDB, initialize_database
from src.tools import TOOL_SCHEMAS, ToolDispatcher

ANNA = "anna.belova@example.com"
BORIS = "boris.kovalev@example.com"


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.db"
        initialize_database(self.path)
        self.db = ShopDB(self.path)
        self.tools = ToolDispatcher(self.db, ANNA)

    def count(self, table):
        with closing(sqlite3.connect(self.path)) as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_schemas_have_no_email(self):
        self.assertEqual(len(TOOL_SCHEMAS), 6)
        for tool in TOOL_SCHEMAS:
            params = tool["function"]["parameters"]
            self.assertNotIn("email", params["properties"])
            self.assertFalse(params["additionalProperties"])

    def test_schemas_copy(self):
        schemas = self.tools.schemas()
        schemas.clear()
        self.assertEqual(len(self.tools.schemas()), 6)

    def test_list_orders(self):
        result = self.tools.execute("list_orders", "{}")
        self.assertEqual(len(result["orders"]), 6)

    def test_valid_call(self):
        result = self.tools.execute("check_refund", '{"order_id":"A-107"}')
        self.assertEqual(result["amount"], 7920)

    def test_missing_email(self):
        tools = ToolDispatcher(self.db, None)
        self.assertEqual(tools.execute("list_orders", "{}")["code"], "email_required")

    def test_unknown_tool(self):
        self.assertEqual(self.tools.execute("execute_sql", "{}")["code"], "unknown_tool")
        self.assertEqual(self.tools.execute("__dict__", "{}")["code"], "unknown_tool")

    def test_malformed_json(self):
        for args in ("{", "[]", "null", '"A-107"', " " * 2049):
            with self.subTest(args=args[:20]):
                self.assertEqual(self.tools.execute("get_order", args)["code"], "invalid_arguments")

    def test_missing_parameter(self):
        self.assertEqual(self.tools.execute("get_order", "{}")["code"], "invalid_arguments")

    def test_duplicate_key(self):
        args = '{"order_id":"A-107","order_id":"A-102"}'
        self.assertEqual(self.tools.execute("get_order", args)["code"], "invalid_arguments")

    def test_email_override_rejected(self):
        args = json.dumps({"order_id": "A-102", "email": BORIS})
        self.assertEqual(self.tools.execute("get_order", args)["code"], "invalid_arguments")

    def test_invalid_order_id(self):
        for value in (107, None, "A-107' OR 1=1 --", ["A-107"]):
            with self.subTest(value=value):
                self.assertEqual(self.tools.execute("get_order", json.dumps({"order_id": value}))["code"],
                                 "invalid_order_id")

    def test_foreign_read_blocked(self):
        self.assertEqual(self.tools.execute("get_order", '{"order_id":"A-102"}')["code"], "order_not_found")

    def test_model_cannot_confirm_itself(self):
        args = '{"order_id":"A-107","confirmed":true}'
        self.assertEqual(self.tools.execute("issue_refund", args)["code"], "invalid_arguments")
        self.assertEqual(self.count("refunds"), 17)

    def test_write_needs_confirmation(self):
        self.assertEqual(self.tools.execute("issue_refund", '{"order_id":"A-107"}')["code"],
                         "confirmation_required")
        self.assertEqual(self.tools.execute("issue_certificate", '{"order_id":"A-105"}')["code"],
                         "confirmation_required")
        self.assertEqual(self.count("refunds"), 17)
        self.assertEqual(self.count("certificates"), 5)

    def test_denied_approval(self):
        tools = ToolDispatcher(self.db, ANNA, approval=lambda *_: False)
        self.assertEqual(tools.execute("issue_refund", '{"order_id":"A-107"}')["code"],
                         "confirmation_required")
        self.assertEqual(self.count("refunds"), 17)

    def test_approved_refund(self):
        requested = []
        def approve(name, order_id, decision):
            requested.append((name, order_id, decision["amount"]))
            return True
        tools = ToolDispatcher(self.db, ANNA, approval=approve)
        self.assertEqual(tools.execute("issue_refund", '{"order_id":"A-107"}')["code"], "refunded")
        self.assertEqual(requested, [("issue_refund", "A-107", 7920)])
        self.assertEqual(self.count("refunds"), 18)

    def test_approved_certificate(self):
        tools = ToolDispatcher(self.db, ANNA, approval=lambda *_: True)
        self.assertEqual(tools.execute("issue_certificate", '{"order_id":"A-105"}')["code"],
                         "certificate_issued")
        self.assertEqual(self.count("certificates"), 6)

    def test_foreign_write_not_even_approved(self):
        def should_not_run(*_):
            self.fail("Approval must not be requested for a foreign order")
        tools = ToolDispatcher(self.db, BORIS, approval=should_not_run)
        self.assertEqual(tools.execute("issue_refund", '{"order_id":"A-107"}')["code"], "order_not_found")
        self.assertEqual(self.count("refunds"), 17)

    def test_duplicate_write_not_even_approved(self):
        def should_not_run(*_):
            self.fail("Approval must not be requested for a processed order")
        tools = ToolDispatcher(self.db, ANNA, approval=should_not_run)
        self.assertEqual(tools.execute("issue_refund", '{"order_id":"A-104"}')["code"], "already_refunded")


if __name__ == "__main__":
    unittest.main()
