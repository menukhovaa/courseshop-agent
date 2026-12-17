"""Local JSONL trace sink. No API credentials are included in run records."""
import json
from pathlib import Path
from datetime import datetime, timezone

from src.agent import RunResult


def append_run(path: Path, result: RunResult, *, query: str, model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(),
              "model": model, "query": query, **result.to_dict()}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
