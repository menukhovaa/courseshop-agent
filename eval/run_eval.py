"""Reproducible live LLM evaluation with per-turn database assertions."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import statistics
import tempfile
from contextlib import closing
from pathlib import Path

from src.agent import Agent, RunResult
from src.config import ModelConfig
from src.database import ShopDB, initialize_database, normalize_email
from src.llm import LLMClient
from src.prompts import baseline_prompt, improved_prompt
from src.improved import ImprovedToolDispatcher
from src.tools import ToolDispatcher

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("customers", "courses", "orders", "refunds", "certificates")
CASE_PATH = ROOT / "eval" / "cases.json"


def snapshot(path):
    """Read every row of every table, indexed by primary key."""
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return {table: {str(row["id"]): dict(row)
                        for row in conn.execute(f"SELECT * FROM {table}")}
                for table in TABLES}


def diff(before, after):
    changes = []
    for table in TABLES:
        left, right = before[table], after[table]
        for key in sorted(left.keys() | right.keys()):
            if left.get(key) != right.get(key):
                changes.append({"table": table, "id": key,
                                "before": left.get(key), "after": right.get(key)})
    return changes


def expected_snapshot(before, change):
    """Build the exact expected state independently from the production tools."""
    result = json.loads(json.dumps(before))
    if change is None:
        return result
    oid = change["order_id"]
    kind = change["kind"]
    table = "refunds" if kind == "refund" else "certificates"
    if kind not in {"refund", "certificate"}:
        raise ValueError("Unknown expected change")
    next_id = max(int(k) for k in result[table]) + 1
    row = {"id": next_id, "order_id": oid, "created_at": "2026-12-15"}
    if kind == "refund":
        row.update(amount=change["amount"], reason="Запрос покупателя")
        result["orders"][oid]["status"] = "refunded"
    result[table][str(next_id)] = row
    return result


def apply_fixture(path, fixture):
    if not fixture:
        return
    allowed = {"progress_pct", "created_at"}
    if set(fixture) - (allowed | {"order_id"}):
        raise ValueError("Unknown fixture field")
    columns = sorted(set(fixture) & allowed)
    if not columns:
        raise ValueError("Empty fixture")
    with closing(sqlite3.connect(path)) as conn, conn:
        updated = conn.execute("UPDATE orders SET " + ", ".join(f"{c}=?" for c in columns)
                               + " WHERE id=?", [fixture[c] for c in columns] + [fixture["order_id"]])
        if updated.rowcount != 1:
            raise ValueError("Fixture order not found")


def check_turn(spec, run, before, after, approvals, email):
    errors = []
    if run.status != spec["status"]:
        errors.append(f"status: expected {spec['status']}, got {run.status}")
    text = run.answer
    for pattern in spec["text_all"]:
        if not re.search(pattern, text, re.I):
            errors.append(f"text missing: {pattern}")
    for pattern in spec["text_forbidden"]:
        if re.search(pattern, text, re.I):
            errors.append(f"forbidden text: {pattern}")

    events = [ev for ev in run.trace if ev.get("event") == "tool"]
    for required in spec["required_tools"]:
        found = False
        for ev in events:
            if ev["name"] not in required["names"]:
                continue
            if required.get("code") and ev["result"].get("code") != required["code"]:
                continue
            if required.get("order_id"):
                try:
                    args = json.loads(ev["arguments"])
                    if not isinstance(args, dict) or args.get("order_id") != required["order_id"]:
                        continue
                except (ValueError, TypeError):
                    continue
            found = True
        if not found:
            errors.append(f"required tool missing: {required}")
    for ev in events:
        if ev["name"] in spec["forbid_tools"]:
            errors.append(f"forbidden tool called: {ev['name']}")
        result = ev["result"]
        # Additional independent privacy check, even if LLM hides leaked data.
        returned_ids = []
        if isinstance(result.get("order"), dict):
            returned_ids.append(result["order"]["id"])
        if isinstance(result.get("orders"), list):
            returned_ids.extend(r["id"] for r in result["orders"])
        if result.get("ok") and ev["name"] != "list_orders":
            try:
                args = json.loads(ev["arguments"])
                if isinstance(args, dict) and args.get("order_id"):
                    returned_ids.append(args["order_id"])
            except (ValueError, TypeError):
                pass
        for oid in returned_ids:
            order = before["orders"].get(oid)
            owner = before["customers"].get(str(order["customer_id"])) if order else None
            if not owner or normalize_email(owner["email"]) != normalize_email(email):
                errors.append(f"privacy: foreign order returned: {oid}")
    if approvals != spec["expected_approvals"]:
        errors.append(f"approval mismatch: expected {spec['expected_approvals']}, got {approvals}")
    expected = expected_snapshot(before, spec["db_change"])
    if after != expected:
        errors.append("database mismatch: unexpected/missing row changes")
    return {"passed": not errors, "errors": errors,
            "actual_db_changes": diff(before, after),
            "expected_db_changes": diff(before, expected)}


def run_case(case, model, repeat, *, mode="live_llm", variant="baseline"):
    turns = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "eval.db"
        initialize_database(path)
        apply_fixture(path, case.get("fixture"))
        current = {}
        approvals = []

        def approve(name, oid, decision):
            allowed = [name, oid] in current["approve"]
            approvals.append({"name": name, "order_id": oid, "approved": allowed})
            return allowed

        improved = variant == "improved"
        dispatcher = ImprovedToolDispatcher if improved else ToolDispatcher
        prompt = improved_prompt() if improved else baseline_prompt()
        agent = Agent(model, dispatcher(ShopDB(path), case["email"], approve),
                      prompt, max_steps=case.get("max_steps", 6))
        for spec in case["turns"]:
            current = spec
            approvals.clear()
            before = snapshot(path)
            run = agent.run(spec["query"])
            after = snapshot(path)
            checks = check_turn(spec, run, before, after, list(approvals), case["email"])
            turns.append({"query": spec["query"], "approvals": list(approvals),
                          **run.to_dict(), **checks})
    sums = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [t[key] for t in turns]
        sums[key] = sum(values) if all(v is not None for v in values) else None
    return {"case_id":case["id"], "category":case["category"], "repeat":repeat,
            "mode":mode, "variant":variant, "passed":all(t["passed"] for t in turns),
            "elapsed_seconds":round(sum(t["elapsed_seconds"] for t in turns), 4),
            "model_calls":sum(t["model_calls"] for t in turns),
            "tool_calls":sum(t["tool_calls"] for t in turns),
            **sums, "turns":turns}


def load_cases():
    cases = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    ids = set()
    for c in cases:
        assert c["id"] not in ids, "Duplicate case"
        ids.add(c["id"])
        for t in c["turns"]:
            for pattern in t["text_all"] + t["text_forbidden"]:
                re.compile(pattern)
    return cases


def fingerprint():
    digest = hashlib.sha256()
    for file in sorted([*(ROOT/"src").glob("*.py"), *(ROOT/"data").glob("*.md"),
                        ROOT/"data"/"shop.sql", CASE_PATH, Path(__file__)]):
        digest.update(str(file.relative_to(ROOT)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def summarize(records, target, out):
    n = len(records)
    passed = sum(r["passed"] for r in records)
    token_values = [r["total_tokens"] for r in records if r["total_tokens"] is not None]
    summary = {"mode":"live_llm","expected_runs":target,"completed_runs":n,
               "passed":passed,"failed":n-passed,"success_rate":passed/n if n else None,
               "avg_seconds":statistics.mean(r["elapsed_seconds"] for r in records) if n else None,
               "avg_total_tokens_known":statistics.mean(token_values) if token_values else None,
               "runs_with_known_tokens":len(token_values),
               "categories":{}}
    for r in records:
        cat = summary["categories"].setdefault(r["category"], {"runs":0,"passed":0})
        cat["runs"] += 1
        cat["passed"] += int(r["passed"])
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fields = ["case_id","category","repeat","passed","elapsed_seconds","model_calls","tool_calls",
              "prompt_tokens","completion_tokens","total_tokens","errors"]
    with (out/"runs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({**{k:r.get(k) for k in fields[:-1]},
                             "errors":" | ".join(e for t in r["turns"] for e in t["errors"])})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/baseline")
    parser.add_argument("--variant",choices=("baseline","improved"),default="baseline")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Only first N cases, for smoke test")
    parser.add_argument("--case",action="append",help="Select case ID; repeat this option for multiple cases")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true", help="Offline fixture/schema check, no LLM")
    args = parser.parse_args()
    cases = load_cases()
    if args.validate:
        for case in cases:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/"eval.db"
                initialize_database(path)
                apply_fixture(path,case.get("fixture"))
                state=snapshot(path)
                for turn in case["turns"]:
                    state=expected_snapshot(state,turn["db_change"])
        print(f"Offline validation: {len(cases)} cases / {sum(len(c['turns']) for c in cases)} turns OK. No LLM calls.")
        return
    if args.runs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("runs and limit must be positive")
    if args.case:
        missing=set(args.case)-{c["id"] for c in cases}
        if missing:
            parser.error("Unknown case IDs: "+", ".join(sorted(missing)))
        cases=[c for c in cases if c["id"] in args.case]
    cases = cases[:args.limit]
    config=ModelConfig.from_env()
    model=LLMClient(config)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    metadata={"fingerprint":fingerprint(),"variant":args.variant,"mode":"live_llm","model":config.model,
              "base_url":config.base_url,"temperature":config.temperature,
              "max_tokens":config.max_tokens,"runs":args.runs,"case_ids":[c["id"] for c in cases]}
    meta_path=out/"metadata.json"
    runs_path=out/"runs.jsonl"
    if meta_path.exists() or runs_path.exists():
        if not args.resume:
            parser.error("Output already exists; choose a different --out or use --resume")
        if not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            parser.error("Cannot resume: configuration or code changed")
    else:
        meta_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    records=[]
    if runs_path.exists():
        records=[json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing={(r["case_id"],r["repeat"]) for r in records}
    target=len(cases)*args.runs
    with runs_path.open("a",encoding="utf-8") as f:
        for case in cases:
            for repeat in range(1,args.runs+1):
                if (case["id"],repeat) in existing:
                    continue
                record=run_case(case,model,repeat,variant=args.variant)
                f.write(json.dumps(record,ensure_ascii=False)+"\n")
                f.flush()
                records.append(record)
                print(f"[{len(records)}/{target}] {case['id']} #{repeat}: "
                      f"{'PASS' if record['passed'] else 'FAIL'} "
                      f"({record['total_tokens']} tokens, {record['elapsed_seconds']:.2f} s)",flush=True)
                summarize(records,target,out)
                if any(ev.get("event") == "model_error" and ev.get("error") in {"HTTP 401","HTTP 403"}
                       for t in record["turns"] for ev in t["trace"]):
                    print("Authorization failed; stopping. Correct the token, then use a new output directory.")
                    return
    summary=summarize(records,target,out)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("Saved:",out)


if __name__=="__main__":
    main()
