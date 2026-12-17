"""Offline RAG and error-fix tests."""
import json
import tempfile
import unittest
from pathlib import Path

from src.agent import Agent
from src.database import ShopDB, initialize_database
from src.improved import ImprovedToolDispatcher
from src.prompts import improved_prompt
from src.retrieval import DocumentIndex


class ImprovedTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"test.db"
        initialize_database(self.path)
        self.db=ShopDB(self.path)
        self.index=DocumentIndex()

    def test_retrieval_exact_sections(self):
        for query, source, heading in [
            ("Что нужно знать перед Docker и Kubernetes? Память","courses.md","Docker и Kubernetes"),
            ("На какой СУБД практика SQL с нуля?","courses.md","SQL с нуля"),
            ("Через сколько рабочих дней после возврата поступят деньги на карту?","rules.md","Возврат")]:
            with self.subTest(query=query):
                hits=self.index.search(query)
                self.assertEqual((hits[0]["source"],hits[0]["heading"]),(source,heading))

    def test_public_search_without_email(self):
        d=ImprovedToolDispatcher(self.db,None,index=self.index)
        out=d.execute("search_documents",json.dumps({"query":"Docker Kubernetes"}))
        self.assertTrue(out["ok"])
        self.assertEqual(out["hits"][0]["source"],"courses.md")

    def test_search_rejects_path_argument(self):
        d=ImprovedToolDispatcher(self.db,None,index=self.index)
        self.assertEqual(d.execute("search_documents",'{"query":"SQL","path":"secret.txt"}')["code"],"invalid_arguments")

    def test_search_no_match(self):
        self.assertEqual(self.index.search("zzzzqqqq"),[])

    def test_cancelled_order_normalized_only_in_tool_result(self):
        d=ImprovedToolDispatcher(self.db,"anna.belova@example.com",index=self.index)
        result=d.execute("get_order",'{"order_id":"A-109"}')["order"]
        self.assertEqual((result["payment_status"],result["amount"],result["created_at"]),("not_paid",0,None))
        self.assertEqual(self.db.get_order("anna.belova@example.com","A-109")["order"]["amount"],1900)

    def test_cancelled_list(self):
        d=ImprovedToolDispatcher(self.db,"anna.belova@example.com",index=self.index)
        order=next(o for o in d.execute("list_orders","{}")["orders"] if o["id"]=="A-109")
        self.assertEqual(order["payment_status"],"not_paid")

    def test_denial_explicit_not_pending(self):
        d=ImprovedToolDispatcher(self.db,"anna.belova@example.com",lambda *_:False,self.index)
        result=d.execute("issue_refund",'{"order_id":"A-107"}')
        self.assertEqual(result["code"],"confirmation_required")
        self.assertFalse(result["pending"])
        self.assertFalse(result["operation_performed"])
        self.assertEqual(self.db.get_order("anna.belova@example.com","A-107")["order"]["status"],"paid")

    def test_fresh_refund_facts(self):
        d=ImprovedToolDispatcher(self.db,"anna.belova@example.com",lambda *_:True,self.index)
        self.assertEqual(d.execute("issue_refund",'{"order_id":"A-107"}')["code"],"refunded")
        out=d.execute("check_refund",'{"order_id":"A-107"}')
        self.assertEqual(out["code"],"already_refunded")
        self.assertEqual(out["order_facts"]["status"],"refunded")

    def test_prompt_no_full_docs_and_fresh_call(self):
        prompt=improved_prompt()
        self.assertIn("свежего вызова",prompt)
        self.assertIn("search_documents",prompt)
        self.assertNotIn("Преподаватель: Глеб Романов",prompt)

    def test_foreign_order_still_blocked(self):
        d=ImprovedToolDispatcher(self.db,"boris.kovalev@example.com",index=self.index)
        self.assertEqual(d.execute("check_refund",'{"order_id":"A-107"}')["code"],"order_not_found")


if __name__=="__main__":
    unittest.main()
