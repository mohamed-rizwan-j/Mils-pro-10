"""Collect and validate genuine ratings for the preserved Midstone baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
TEST_SET = ROOT / "eval" / "test_set.json"
BASELINE = ROOT / "eval" / "before.json"
FEEDBACK = ROOT / "eval" / "feedback.jsonl"


def load_cases() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cases = json.loads(TEST_SET.read_text(encoding="utf-8"))
    ids = [case.get("id") for case in cases]
    if not cases or len(ids) != len(set(ids)) or any(not isinstance(i, str) for i in ids):
        raise ValueError("Test set must contain uniquely identified cases.")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    rows = baseline.get("cases", [])
    by_id = {row.get("id"): row for row in rows if isinstance(row, dict)}
    missing = sorted(set(ids) - set(by_id))
    if missing:
        raise ValueError(f"Baseline responses are missing for {len(missing)} test case(s).")
    return cases, by_id


def _valid_record(row: Any, case_ids: set[str]) -> bool:
    return (
        isinstance(row, dict)
        and isinstance(row.get("case_id"), str)
        and row["case_id"] in case_ids
        and isinstance(row.get("rating"), int)
        and not isinstance(row.get("rating"), bool)
        and 1 <= row["rating"] <= 5
        and isinstance(row.get("comment"), str)
        and bool(row["comment"].strip())
        and isinstance(row.get("from"), str)
        and bool(row["from"].strip())
    )


def audit_feedback() -> tuple[int, int, int, int]:
    """Return (valid unique ratings, participants, invalid lines, duplicates)."""
    cases, _ = load_cases()
    case_ids = {case["id"] for case in cases}
    valid = invalid = duplicates = 0
    participants: set[str] = set()
    seen: set[tuple[str, str]] = set()
    if FEEDBACK.exists():
        with FEEDBACK.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    invalid += 1
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    invalid += 1
                    continue
                if not _valid_record(row, case_ids):
                    invalid += 1
                    continue
                key = (row["from"].strip().casefold(), row["case_id"])
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                valid += 1
                participants.add(key[0])
    return valid, len(participants), invalid, duplicates


def validate_feedback() -> bool:
    valid, participants, invalid, duplicates = audit_feedback()
    complete = valid >= 10 and participants >= 3 and invalid == 0 and duplicates == 0
    print(f"Valid unique ratings: {valid}")
    print(f"Distinct participant identifiers: {participants}")
    print(f"Invalid entries: {invalid}")
    print(f"Duplicate participant/case entries: {duplicates}")
    print("Completion criteria: " + ("MET" if complete else "NOT MET"))
    print("Note: structural checks cannot independently verify that a participant is a real person.")
    return complete


def _show_response(case: dict[str, Any], row: dict[str, Any]) -> None:
    output = row.get("output") if isinstance(row.get("output"), dict) else {}
    part = case["part"]
    print("\nOriginal Midstone 8 baseline response:")
    if part == "sql":
        print("Answer:", output.get("answer") or "(no answer recorded)")
        if output.get("sql"):
            print("Generated SQL:", output["sql"])
    elif part == "rag":
        print("Answer:", output.get("answer") or "(no answer recorded)")
        print("Citations:", ", ".join(output.get("citations") or []) or "(none)")
        print("Refused:", output.get("refused"))
    else:
        report = output.get("report") or row.get("report")
        print(report if isinstance(report, str) and report.strip() else "(no report recorded)")


def _existing_keys(case_ids: set[str]) -> set[tuple[str, str]]:
    valid, _participants, invalid, duplicates = audit_feedback()
    if invalid or duplicates:
        raise ValueError("Existing feedback has invalid or duplicate entries; validate and resolve them before appending.")
    keys: set[tuple[str, str]] = set()
    if FEEDBACK.exists():
        with FEEDBACK.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    keys.add((row["from"].strip().casefold(), row["case_id"]))
    return keys


def collect() -> None:
    cases, baseline = load_cases()
    case_ids = {case["id"] for case in cases}
    existing = _existing_keys(case_ids)
    print("Rate only a response you have personally reviewed.")
    print("Use your honest assessment; do not copy a rating or comment from someone else.")
    print("1 = unusable, 2 = poor, 3 = mixed, 4 = useful, 5 = excellent.")
    print("The case prompt and original baseline response will be shown; expected answers are withheld.")
    print("Use a stable identifier belonging to a real participant (a class ID is fine).")
    if input("Are you a real participant submitting your own honest feedback? Type YES to continue: ").strip() != "YES":
        print("No entry saved.")
        return
    participant = input("Your real participant identifier: ").strip()
    if not participant or any(ch in participant for ch in "\r\n\x00"):
        print("A nonempty, single-line participant identifier is required; no entry saved.")
        return

    print("\nAvailable test cases:")
    for case in cases:
        prompt = case.get("question") or case.get("task") or "(prompt unavailable)"
        print(f"{case['id']} [{case['part']}]: {prompt}")

    while True:
        case_id = input("Case ID (or q to finish): ").strip()
        if case_id.casefold() == "q":
            break
        if case_id not in case_ids:
            print("Unknown case ID; choose one listed above.")
            continue
        if (participant.casefold(), case_id) in existing:
            print("This participant already rated that case; duplicate not saved.")
            continue
        case = next(item for item in cases if item["id"] == case_id)
        print(f"\n{case_id} [{case['part']}]: {case.get('question') or case.get('task')}")
        _show_response(case, baseline[case_id])
        while True:
            raw = input("Your integer rating (1–5): ").strip()
            try:
                rating = int(raw)
            except ValueError:
                rating = 0
            if 1 <= rating <= 5:
                break
            print("Enter a whole number from 1 to 5.")
        comment = input("Your own comment about this response: ").strip()
        if not comment or any(ch in comment for ch in "\x00"):
            print("A nonempty comment is required; no entry saved.")
            continue
        record = {"case_id": case_id, "rating": rating, "comment": comment, "from": participant}
        with FEEDBACK.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
        existing.add((participant.casefold(), case_id))
        print("Saved your entry.")
    validate_feedback()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="audit existing JSONL without collecting or changing it")
    args = parser.parse_args()
    if args.validate:
        raise SystemExit(0 if validate_feedback() else 1)
    collect()
