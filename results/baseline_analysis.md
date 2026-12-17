# Baseline: measured live Qwen3.6-27B run, 17 Dec 2026

Evidence: user-provided results/baseline/runs.jsonl and summary.json.
84 independent runs (28 cases x 3), 83 passed (98.81%).
Total tokens 522054; average 6214.93; all 84 usage records present.
Mean time 8.879 s; sum 745.8355 s.

## Three observed defects
1. 13_repeat_refund #2: second turn correctly declined a duplicate refund but used no fresh tool. DB unchanged. Core eval failed (2/3).
2. 17_denied_approval #1-3: tool returned confirmation_required after declined synchronous callback. Answers: "Запрос ... отправлен. Подтвердите его в приложении". No pending request exists. DB unchanged. Core eval passed; post-hoc diagnostic 0/3.
3. 01_list #1-2: A-109 labelled "оплачен 25.11.2026, статус: отменён". rules.md says cancelled orders are unpaid. #3 not labelled paid. Core eval passed; post-hoc diagnostic 1/3.

## Planned fixes implemented in improved variant
- Explicit fresh tool requirement every order turn, including repeated refunds.
- Result adds confirmation_state, pending=false and operation_performed=false.
- Cancelled order presentation masks nominal amount/date as payment and explicitly marks not_paid.
- RAG: lexical ranked retrieval from fixed Markdown sections, 2 highest positive-scoring hits,
  with source and heading. Baseline had full documentation in prompt, not retrieval.
- Business-policy result includes current order facts for explanations.

Core eval cases and core checks unchanged. Additional diagnostics implemented in eval/compare.py;
these are retrospective heuristics, separate from the original pass rate, with manual review needed.
RAG retrieval diagnostic baseline 0/9 by design; baseline documented answers passed 9/9.
Historical note: recorded before the improved live run; final results are in results/comparison.json and REPORT.md.
