"""Model-facing tool definitions and trusted execution boundary."""
import json
import re
from copy import deepcopy
from collections.abc import Callable

from src.database import ShopDB, normalize_email


def _schema(name: str, description: str, order_required: bool = True) -> dict:
    properties = {
        "order_id": {"type": "string", "description": "Номер заказа, например A-107"}
    } if order_required else {}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False
        }
    }}


TOOL_SCHEMAS = [
    _schema("list_orders", "Найти все заказы покупателя текущей сессии.", False),
    _schema("get_order", "Получить статус, сумму и прогресс своего заказа."),
    _schema("check_refund", "Только проверить возможность и сумму возврата. Не изменяет базу."),
    _schema("issue_refund", "Оформить возврат по своему заказу, если покупатель просит оформить его. Требует отдельного подтверждения через приложение."),
    _schema("check_certificate", "Только проверить возможность выдачи или дату существующего сертификата."),
    _schema("issue_certificate", "Выдать сертификат по своему заказу, если покупатель просит его выдать. Требует отдельного подтверждения через приложение."),
]

# Callback supplied by the trusted application, not by the model.
Approval = Callable[[str, str, dict], bool]


def _unique_pairs(pairs):
    """Reject duplicate keys in model-produced JSON instead of taking the last."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class ToolDispatcher:
    """A session-bound, allowlisted tool executor."""
    def __init__(self, db: ShopDB, email: str | None, approval: Approval | None = None):
        self._db = db
        self._email = normalize_email(email)
        self._approval = approval
        self._handlers = {
            "list_orders": db.list_orders,
            "get_order": db.get_order,
            "check_refund": db.check_refund,
            "issue_refund": db.issue_refund,
            "check_certificate": db.check_certificate,
            "issue_certificate": db.issue_certificate,
        }

    @property
    def email(self) -> str | None:
        return self._email

    @staticmethod
    def schemas() -> list[dict]:
        # A caller cannot accidentally mutate our original tool definitions.
        return deepcopy(TOOL_SCHEMAS)

    def execute(self, name: str, arguments: str) -> dict:
        if not isinstance(name, str) or name not in self._handlers:
            return {"ok": False, "code": "unknown_tool"}
        if not isinstance(arguments, str) or len(arguments) > 2048:
            return {"ok": False, "code": "invalid_arguments"}
        try:
            args = json.loads(arguments, object_pairs_hook=_unique_pairs)
        except (ValueError, RecursionError):
            return {"ok": False, "code": "invalid_arguments"}
        if not isinstance(args, dict):
            return {"ok": False, "code": "invalid_arguments"}

        expected = set() if name == "list_orders" else {"order_id"}
        if set(args) != expected:
            return {"ok": False, "code": "invalid_arguments"}
        if expected and (not isinstance(args["order_id"], str)
                         or not re.fullmatch(r"A-[0-9]{1,12}", args["order_id"])):
            return {"ok": False, "code": "invalid_order_id"}

        if self.email is None:
            return {"ok": False, "code": "email_required"}

        if name in {"issue_refund", "issue_certificate"}:
            # First check ownership and eligibility; do not ask for approval
            # for a nonexistent, foreign or already processed order.
            order_id = args["order_id"]
            check = (self._db.check_refund if name == "issue_refund"
                     else self._db.check_certificate)
            decision = check(self.email, order_id)
            if not decision["ok"]:
                return decision
            if self._approval is None or self._approval(name, order_id, decision) is not True:
                return {"ok": False, "code": "confirmation_required"}
            # The actual write checks everything again inside its transaction.
        return self._handlers[name](self.email, **args)
