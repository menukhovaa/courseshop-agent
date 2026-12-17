"""Improved variant: document retrieval plus more explicit tool evidence."""
import json

from src.retrieval import DocumentIndex
from src.tools import ToolDispatcher, _unique_pairs

SEARCH_SCHEMA = {"type":"function", "function":{
    "name":"search_documents",
    "description":"Ищи справочные сведения о курсах и правилах магазина в rules.md и courses.md. Передавай название курса и конкретные ключевые слова. Доступно без email.",
    "parameters":{"type":"object","properties":{"query":{"type":"string",
        "description":"Поисковый запрос с названием курса или темой правил"}},
        "required":["query"],"additionalProperties":False}}}


def display_order(order):
    """Do not present nominal amount or order date as payment for cancelled orders."""
    cleaned = dict(order)
    if cleaned["status"] == "cancelled":
        cleaned["payment_status"] = "not_paid"
        cleaned["amount"] = 0
        cleaned["created_at"] = None
        cleaned["display_note"] = "Отменён, не оплачен. Возвращать нечего."
    return cleaned


class ImprovedToolDispatcher(ToolDispatcher):
    def __init__(self, db, email, approval=None, index=None):
        super().__init__(db,email,approval)
        self.index = index if index is not None else DocumentIndex()

    @staticmethod
    def schemas():
        return ToolDispatcher.schemas() + [SEARCH_SCHEMA]

    def execute(self, name, arguments):
        if name == "search_documents":
            if not isinstance(arguments,str) or len(arguments)>2048:
                return {"ok":False,"code":"invalid_arguments"}
            try:
                args=json.loads(arguments,object_pairs_hook=_unique_pairs)
            except (ValueError,RecursionError):
                return {"ok":False,"code":"invalid_arguments"}
            if (not isinstance(args,dict) or set(args)!={"query"}
                    or not isinstance(args["query"],str)
                    or not 1<=len(args["query"].strip())<=500):
                return {"ok":False,"code":"invalid_arguments"}
            hits=self.index.search(args["query"])
            return {"ok":True,"code":"documents","hits":hits}

        result=super().execute(name,arguments)
        if result.get("code")=="confirmation_required":
            # Callback is synchronous: by this point it has returned or was absent.
            result=dict(result,confirmation_state="declined" if self._approval is not None else "not_provided",
                        pending=False,operation_performed=False,
                        message="Операция не выполнена. Никакой запрос не ожидает подтверждения. Для новой попытки нужен новый запрос пользователя.")
        if name=="list_orders" and result.get("ok"):
            result=dict(result,orders=[display_order(o) for o in result["orders"]])
        if name=="get_order" and result.get("ok"):
            result=dict(result,order=display_order(result["order"]))
        # Attach minimal current facts to policy outcomes; avoid an extra model round
        # and retain the original result codes for the frozen eval.
        if name in {"check_refund","issue_refund","check_certificate","issue_certificate"} and result.get("code") in {
            "eligible","refund_not_eligible","already_refunded","not_paid","insufficient_progress","already_issued"}:
            oid=json.loads(arguments)["order_id"]
            found=self._db.get_order(self.email,oid)
            if found.get("ok"):
                o=found["order"]
                details={k:o[k] for k in ("id","status","start_date","created_at","progress_pct","refund_date","certificate_date")}
                if o["status"]=="cancelled":
                    details["created_at"]=None
                    details["status_explanation"]="Отменён, не оплачен."
                result=dict(result,order_facts=details)
        return result
