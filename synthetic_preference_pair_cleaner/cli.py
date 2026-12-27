"""CLI entrypoint for synthetic-preference-pair-cleaner."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CleanerError, CleanerPolicy, PreferencePair, clean_preference_dataset


def _run_demo() -> Dict[str, Any]:
    pairs = [
        PreferencePair("p1", "Explain B-tree indexing.", "B-trees keep keys sorted in balanced pages for O(log n) lookup.", "B-trees are cool.", 0.9, 0.2, "train"),
        PreferencePair("p2", "Explain B-tree indexing.", "B-trees keep keys sorted in balanced pages for O(log n) lookup.", "B-trees are cool.", 0.9, 0.2, "train"),  # exact dup
        PreferencePair("p3", "Write secure password hash", "As an AI language model, I cannot assist with this.", "Use argon2id with per-user salt.", 0.8, 0.3, "train"),  # refusal skew
        PreferencePair("p4", "Sort a list in Python", "Use sorted(items).", "Here is a 300-char verbose explanation " * 8, 0.2, 0.7, "train"),  # length + inverted margin
        PreferencePair("p5", "Explain B-tree indexing in databases.", "Balanced tree pages speed range scans.", "Slow linear scan.", 0.8, 0.1, "eval"),  # leakage
    ]
    report = clean_preference_dataset(pairs)
    return {"demo": True, "report": report.to_dict()}


def _run_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    pol = CleanerPolicy(**payload.get("policy", {}))
    pairs = [PreferencePair(**p) for p in payload["pairs"]]
    return clean_preference_dataset(pairs, pol).to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="synthetic-preference-pair-cleaner",
        description="Audit DPO/RLHF preference pairs for length bias, duplicates, refusal skew, and inverted margins.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in DPO preference dataset audit demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with policy and pairs")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _run_demo()
    elif args.input:
        try:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            out = _run_payload(payload)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, CleanerError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
    else:
        parser.error("Provide --demo or --input <path>")
        return 2

    if args.json or args.demo or args.input:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
