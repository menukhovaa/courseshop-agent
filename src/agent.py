"""Agent loop. Model chooses actions; dispatcher validates and executes them."""
import json
import time
from dataclasses import dataclass, asdict, field
from typing import Protocol

from src.llm import Reply, LLMError
from src.tools import ToolDispatcher


class Model(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> Reply: ...


@dataclass
class RunResult:
    answer: str
    status: str
    elapsed_seconds: float
    model_calls: int
    tool_calls: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    trace: list[dict] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class Agent:
    def __init__(self, model: Model, dispatcher: ToolDispatcher, system_prompt: str,
                 max_steps: int = 6, max_tool_calls: int = 10):
        if max_steps < 1 or max_tool_calls < 1:
            raise ValueError("Limits must be positive")
        self.model = model
        self.dispatcher = dispatcher
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.history: list[dict] = []

    def run(self, query: str) -> RunResult:
        start = time.perf_counter()
        context = "Email текущей сессии задан." if self.dispatcher.email else "Email текущей сессии отсутствует."
        messages = [{"role": "system", "content": self.system_prompt + "\n" + context},
                    *self.history, {"role": "user", "content": query}]
        trace = []
        writes = []
        calls = executions = 0
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        known = {key: True for key in totals}

        def finish(answer, status):
            if status != "completed" and writes:
                answer += "\nУже выполненные операции: " + "; ".join(writes)
            if status == "completed":
                self.history = messages[1:]
            return RunResult(answer, status, round(time.perf_counter() - start, 4),
                             calls, executions,
                             *[totals[k] if calls and known[k] else None for k in totals],
                             trace)

        for step in range(1, self.max_steps + 1):
            t0 = time.perf_counter()
            calls += 1
            try:
                reply = self.model.complete(messages, self.dispatcher.schemas())
            except LLMError as error:
                for key in known:
                    known[key] = False
                trace.append({"step": step, "event": "model_error", "error": str(error)})
                return finish(f"Не удалось получить ответ модели ({error}).", "error")
            usage = reply.usage or {}
            for key in totals:
                value = usage.get(key)
                if type(value) is int and value >= 0:
                    totals[key] += value
                else:
                    known[key] = False
            msg = reply.message
            tools = msg.get("tool_calls") or []
            trace.append({"step": step, "event": "model", "usage": usage,
                          "finish_reason": reply.finish_reason,
                          "requested_tools": len(tools) if isinstance(tools, list) else None,
                          "seconds": round(time.perf_counter() - t0, 4)})
            if not isinstance(tools, list):
                return finish("Модель вернула некорректный формат инструментов.", "error")
            if not tools:
                answer = msg.get("content")
                if reply.finish_reason == "length":
                    return finish("Модель не завершила ответ: достигнут лимит генерации.", "limit")
                if not isinstance(answer, str) or not answer.strip():
                    return finish("Модель не вернула завершённый ответ.", "error")
                messages.append(msg)
                return finish(answer.strip(), "completed")

            # Validate entire batch before executing any side effects.
            ids = set()
            valid = []
            for call in tools:
                if not isinstance(call, dict) or call.get("type") != "function":
                    return finish("Модель вернула неизвестный тип вызова.", "error")
                id_ = call.get("id")
                fn = call.get("function")
                if (not isinstance(id_, str) or not id_ or id_ in ids
                    or not isinstance(fn, dict) or not isinstance(fn.get("name"), str)
                    or not isinstance(fn.get("arguments"), str)):
                    return finish("Модель вернула некорректный вызов инструмента.", "error")
                ids.add(id_)
                valid.append((id_, fn["name"], fn["arguments"]))
            if step == self.max_steps or executions + len(valid) > self.max_tool_calls:
                trace.append({"step": step, "event": "limit", "reason": "steps_or_tools"})
                return finish("Не удалось закончить запрос в пределах лимита шагов или инструментов.", "limit")

            messages.append(msg)
            for id_, name, args in valid:
                t0 = time.perf_counter()
                executions += 1
                try:
                    result = self.dispatcher.execute(name, args)
                except Exception as error:
                    # Do not expose raw exception text or any local secret.
                    result = {"ok": False, "code": "tool_error", "error_type": type(error).__name__}
                trace.append({"step": step, "event": "tool", "name": name, "id": id_,
                              "arguments": args, "result": result,
                              "seconds": round(time.perf_counter() - t0, 4)})
                if result.get("ok") and result.get("code") in {"refunded", "certificate_issued"}:
                    writes.append(f"{name} {result['order_id']}, {result['code']}")
                messages.append({"role": "tool", "tool_call_id": id_,
                                 "content": json.dumps(result, ensure_ascii=False)})
        return finish("Достигнут лимит шагов.", "limit")
