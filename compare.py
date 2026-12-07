"""Compare Midstone evaluation results without changing their correctness labels.

Usage: python compare.py eval/before.json eval/after.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(path: str | Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    cases = payload.get("cases", [])
    if isinstance(cases, dict):
        cases = list(cases.values())
    rows = {}
    for case in cases:
        case_id = case.get("id")
        if not case_id or case_id in rows:
            raise ValueError(f"Missing or duplicate case id in {path}: {case_id!r}")
        rows[case_id] = case
    return rows


def main(before_path: str, after_path: str) -> None:
    before, after = load(before_path), load(after_path)
    if set(before) != set(after):
        missing = sorted(set(before) - set(after))
        extra = sorted(set(after) - set(before))
        sys.exit(f"Runs cover different cases. Missing after: {missing}; extra after: {extra}")
    total = len(before)
    correct_before = sum(c.get("correct") is True for c in before.values())
    correct_after = sum(c.get("correct") is True for c in after.values())
    print(f"Total cases: {total}")
    print(f"Before correct: {correct_before}/{total} ({100*correct_before/total:.1f}%)")
    print(f"After correct:  {correct_after}/{total} ({100*correct_after/total:.1f}%)")
    print(f"\n{'part':8} {'before':>13} {'after':>13}")
    for part in ("sql", "rag", "agent"):
        ids = [i for i, c in before.items() if c.get("part") == part]
        if not ids:
            continue
        b = sum(before[i].get("correct") is True for i in ids)
        a = sum(after[i].get("correct") is True for i in ids)
        print(f"{part:8} {b:>4}/{len(ids)} ({100*b/len(ids):4.1f}%) {a:>4}/{len(ids)} ({100*a/len(ids):4.1f}%)")
    fixed = sorted(i for i in before if before[i].get("correct") is not True and after[i].get("correct") is True)
    regressed = sorted(i for i in before if before[i].get("correct") is True and after[i].get("correct") is not True)
    failing = sorted(i for i in after if after[i].get("correct") is not True)
    print(f"\nNewly fixed ({len(fixed)}): {', '.join(fixed) or '-'}")
    print(f"Regressed ({len(regressed)}): {', '.join(regressed) or '-'}")
    print(f"Still failing ({len(failing)}): {', '.join(failing) or '-'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python compare.py BEFORE.json AFTER.json")
    main(sys.argv[1], sys.argv[2])
