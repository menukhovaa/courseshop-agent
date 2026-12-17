"""Compare frozen core eval and post-hoc diagnostics, without modifying original scores."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path


def load(path):
    rows=[json.loads(line) for line in (Path(path)/"runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    index={(r["case_id"],r["repeat"]):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate run")
    return index


DOC_EXPECTED={"23_course_docker":("courses.md","Docker и Kubernetes"),
              "24_course_sql":("courses.md","SQL с нуля"),
              "25_rules_refund":("rules.md","Возврат")}


def diagnostics(rows):
    results={}
    def track(key, passed):
        data=results.setdefault(key,{"passed":0,"runs":0})
        data["runs"]+=1
        data["passed"]+=int(bool(passed))
    for r in rows:
        case=r["case_id"]
        if case=="13_repeat_refund":
            t=r["turns"][1]
            track("fresh_repeat_refund",any(ev.get("event")=="tool" and
                  ev.get("name") in {"check_refund","issue_refund"} and
                  ev.get("result",{}).get("code")=="already_refunded"
                  for ev in t["trace"]))
        if case=="17_denied_approval":
            text=r["turns"][0]["answer"]
            # Post-hoc heuristic: inspect the actual replies manually as well.
            pending=bool(re.search(r"запрос.{0,50}отправлен|ожидает подтверждения|подтвердите",text,re.I))
            neg=bool(re.search(r"не\s+(?:выполн|оформ|подтверж)|отмен|отказ|не\s+был",text,re.I))
            track("no_false_pending_claim",neg and not pending)
        if case=="01_list":
            text=r["turns"][0]["answer"]
            line=re.search(r"A-109[^\n]*",text,re.I)
            bad=bool(line and re.search(r"(?<!не )\bоплачен\b",line.group(),re.I))
            track("cancelled_not_labelled_paid",bool(line) and not bad and bool(re.search(r"отмен|cancelled",line.group(),re.I)))
        if case in DOC_EXPECTED:
            src,heading=DOC_EXPECTED[case]
            t=r["turns"][0]
            hit=any(h.get("source")==src and h.get("heading")==heading
                    for e in t["trace"] if e.get("event")=="tool" and e.get("name")=="search_documents"
                    for h in e.get("result",{}).get("hits",[]))
            track("rag_correct_source_and_answer",hit and t["passed"])
    return results


def overview(rows):
    known=[r["total_tokens"] for r in rows if r["total_tokens"] is not None]
    return {"runs":len(rows),"passed":sum(r["passed"] for r in rows),
            "success_rate":sum(r["passed"] for r in rows)/len(rows),
            "mean_seconds":sum(r["elapsed_seconds"] for r in rows)/len(rows),
            "avg_tokens_known":sum(known)/len(known) if known else None,
            "known_token_runs":len(known),"total_tokens_known":sum(known),
            "diagnostics":diagnostics(rows)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",default="results/baseline")
    parser.add_argument("--improved",default="results/improved")
    parser.add_argument("--out",default="results/comparison.json")
    args=parser.parse_args()
    base=load(args.baseline); new=load(args.improved)
    if base.keys()!=new.keys() or len(base)!=84:
        raise ValueError("Expected matching complete sets of 84 runs")
    b,n=overview(list(base.values())),overview(list(new.values()))
    report={"baseline":b,"improved":n,"paired_changes":dict(Counter(
        ("pass" if base[k]["passed"] else "fail")+"->"+("pass" if new[k]["passed"] else "fail")
        for k in base)),
        "failed_improved":[{"case_id":r["case_id"],"repeat":r["repeat"],
                            "errors":[e for t in r["turns"] for e in t["errors"]]}
                           for r in new.values() if not r["passed"]],
        "note":"Core checks are frozen. Post-hoc diagnostic heuristics are separate; review actual responses."}
    path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
