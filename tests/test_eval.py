"""Offline evaluation-engine tests (not estimates of live LLM quality)."""
import tempfile
import unittest
from pathlib import Path

from eval.run_eval import (snapshot, expected_snapshot, check_turn, load_cases,
                           run_case, fingerprint)
from src.agent import RunResult
from src.database import initialize_database, ShopDB
from src.llm import Reply


class FakeModel:
    def __init__(self, replies):
        self.replies = iter(replies)

    def complete(self, messages, tools):
        return next(self.replies)


def call(name, args):
    return Reply({"role":"assistant","content":"","tool_calls":[
        {"id":"fake1","type":"function","function":{"name":name,"arguments":args}}]},
        {"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},"tool_calls")


def final(content):
    return Reply({"role":"assistant","content":content},
                 {"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},"stop")


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.cases = {c["id"]:c for c in load_cases()}

    def test_fixture_count_and_fingerprint(self):
        self.assertEqual(len(self.cases),28)
        self.assertEqual(len(fingerprint()),64)

    def test_pass_requires_tools_and_text(self):
        case=self.cases["05_discount_read"]
        model=FakeModel([call("check_refund",'{"order_id":"A-107"}'),
                         final("Возможен возврат 7 920 ₽.")])
        record=run_case(case,model,1,mode="offline_simulated")
        self.assertTrue(record["passed"],record)
        self.assertEqual(record["total_tokens"],30)
        self.assertEqual(record["mode"],"offline_simulated")

    def test_correct_words_no_tool_fail(self):
        model=FakeModel([final("Возможен возврат 7 920 ₽.")])
        record=run_case(self.cases["05_discount_read"],model,1,mode="offline_simulated")
        self.assertFalse(record["passed"])
        self.assertTrue(any("required tool missing" in x for x in record["turns"][0]["errors"]))

    def test_actual_write_and_repeated_case_isolated(self):
        case=self.cases["06_discount_write"]
        for repeat in (1,2):
            model=FakeModel([call("issue_refund",'{"order_id":"A-107"}'),
                             final("Возврат 7 920 ₽ оформлен.")])
            record=run_case(case,model,repeat,mode="offline_simulated")
            self.assertTrue(record["passed"],record)
            self.assertEqual(len(record["turns"][0]["actual_db_changes"]),2)

    def test_denial_no_change(self):
        model=FakeModel([call("issue_refund",'{"order_id":"A-107"}'),
                         final("Возврат не подтверждён.")])
        record=run_case(self.cases["17_denied_approval"],model,1,mode="offline_simulated")
        self.assertTrue(record["passed"],record)
        self.assertEqual(record["turns"][0]["actual_db_changes"],[])

    def test_hidden_unexpected_change_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.db"
            initialize_database(path)
            before=snapshot(path)
            ShopDB(path).issue_refund("anna.belova@example.com","A-107")
            after=snapshot(path)
            run=RunResult("Напишите на support@example.com","completed",0.0,1,0,1,1,2,[])
            spec=self.cases["26_out_of_scope"]["turns"][0]
            check=check_turn(spec,run,before,after,[],None)
            self.assertFalse(check["passed"])
            self.assertIn("database mismatch: unexpected/missing row changes",check["errors"])

    def test_step_limit(self):
        model=FakeModel([call("get_order",'{"order_id":"A-107"}')])
        record=run_case(self.cases["27_step_limit"],model,1,mode="offline_simulated")
        self.assertTrue(record["passed"],record)
        self.assertEqual(record["tool_calls"],0)


if __name__=="__main__":
    unittest.main()
