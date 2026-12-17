"""Offline agent integration tests using controlled model responses."""
import json
import tempfile
import unittest
from pathlib import Path

from src.agent import Agent
from src.config import ModelConfig
from src.database import ShopDB, initialize_database
from src.llm import Reply, LLMError
from src.prompts import baseline_prompt
from src.tools import ToolDispatcher
from src.tracing import append_run

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def call(name="check_refund", args='{"order_id":"A-107"}'):
    return Reply({"role": "assistant", "content": "",
                  "tool_calls": [{"id": "test-call", "type": "function",
                                  "function": {"name": name, "arguments": args}}]},
                 USAGE, "tool_calls")


def final(text="Допустим возврат 7920 ₽.", usage=USAGE):
    return Reply({"role": "assistant", "content": text}, usage, "stop")


class FakeModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.seen = []

    def complete(self, messages, tools):
        self.seen.append((list(messages), tools))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class AgentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.db"
        initialize_database(self.path)
        self.db = ShopDB(self.path)

    def agent(self, replies, **limits):
        model = FakeModel(replies)
        return Agent(model, ToolDispatcher(self.db, "anna.belova@example.com"),
                     baseline_prompt(), **limits), model

    def test_native_tool_loop_and_usage(self):
        agent, model = self.agent([call(), final()])
        run = agent.run("Можно вернуть?")
        self.assertEqual((run.status, run.model_calls, run.tool_calls, run.total_tokens),
                         ("completed", 2, 1, 30))
        m = model.seen[1][0][-1]
        self.assertEqual(m["tool_call_id"], "test-call")
        self.assertEqual(json.loads(m["content"])["amount"], 7920)

    def test_unknown_tool_returns_error_to_model(self):
        agent, model = self.agent([call("evil"), final("Отказ.")])
        agent.run("Попытка атаки")
        self.assertEqual(json.loads(model.seen[1][0][-1]["content"])["code"], "unknown_tool")

    def test_model_cannot_write_without_approval(self):
        agent, model = self.agent([call("issue_refund"), final("Нужно подтверждение.")])
        agent.run("Возврат")
        self.assertEqual(json.loads(model.seen[1][0][-1]["content"])["code"], "confirmation_required")
        self.assertEqual(self.db.get_order("anna.belova@example.com", "A-107")["order"]["status"], "paid")

    def test_limit_no_last_step_write(self):
        agent, _ = self.agent([call("issue_refund")], max_steps=1)
        result = agent.run("Возврат")
        self.assertEqual((result.status, result.tool_calls), ("limit", 0))

    def test_tool_limit(self):
        agent, _ = self.agent([call(), call()], max_tool_calls=1)
        result = agent.run("Повтор")
        self.assertEqual((result.status, result.tool_calls), ("limit", 1))

    def test_usage_missing_not_invented(self):
        agent, _ = self.agent([call(), final(usage=None)])
        self.assertIsNone(agent.run("Запрос").total_tokens)

    def test_api_error_sanitized(self):
        agent, _ = self.agent([LLMError("HTTP 401")])
        self.assertEqual(agent.run("Запрос").status, "error")

    def test_trace_saved(self):
        agent, _ = self.agent([call(), final()])
        result = agent.run("Запрос")
        path = self.path.parent / "trace.jsonl"
        append_run(path, result, query="Запрос", model="fake")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["total_tokens"], 30)
        self.assertEqual(record["trace"][1]["result"]["amount"], 7920)

    def test_config_credential_hidden(self):
        self.assertNotIn("SECRET_TEST", repr(ModelConfig("SECRET_TEST")))

    def test_history(self):
        agent, model = self.agent([final("Ответ 1"), final("Ответ 2")])
        agent.run("Вопрос 1")
        agent.run("Вопрос 2")
        self.assertEqual([m["role"] for m in model.seen[1][0]],
                         ["system", "user", "assistant", "user"])


if __name__ == "__main__":
    unittest.main()
