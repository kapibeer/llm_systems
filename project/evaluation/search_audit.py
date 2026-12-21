"""Measure compact search on recorded agent outputs, without inferring answer quality."""

import json
from collections import Counter

from domain.entities.search import SearchResult
from evaluation.submission import RUNS
from usecases.search import compact_output, grouped_output


def audit(results):
    totals = Counter()
    for result in results.values():
        seen = set()
        changed = False
        for step in result["trace"]:
            if (
                step.get("tool") not in {"search_rules", "search_symbols"}
                or step.get("status") != "ok"
            ):
                continue
            hits = SearchResult.model_validate(step["output"])
            before = grouped_output(hits)
            after = compact_output(before, seen)
            changed |= before != after
            totals["full_bytes"] += len(before.encode())
            totals["compact_bytes"] += len(after.encode())
            totals["returned"] += len(hits.rules)
        totals["questions"] += 1
        totals["changed"] += int(changed)
        totals["unique"] += len(seen)
    return dict(totals)


if __name__ == "__main__":
    print(audit(json.loads((RUNS / "agent.json").read_text())["results"]))
