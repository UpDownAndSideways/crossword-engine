#!/usr/bin/env python3
"""Convert a plain or semicolon-scored wordlist into the Crossword Engine dictionary.json schema.

Supported input line formats:
  - Plain word:          ASTEROID
  - Scored word:         ASTEROID;85
  - Scored + tagged:     ASTEROID;85;word,theme

Usage:
  python3 scripts/build_dict.py --in raw_words.txt --out data/english_core.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

VALID_TAGS = {"word", "acronym", "contraction", "multiword", "abbr", "proper", "theme"}


def normalize_entry(raw: str) -> str:
    """Strip non-alpha characters and uppercase to A-Z."""
    return re.sub(r"[^A-Za-z]", "", raw).upper()


def convert_wordlist(
    input_path: Path,
    output_path: Path,
    default_score: int = 50,
    min_length: int = 3,
    max_length: int = 15,
) -> int:
    """Convert a text wordlist into deduplicated dictionary.json entries."""
    seen: dict[str, dict] = {}
    for line in input_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        display = parts[0]
        entry = normalize_entry(display)
        if not (min_length <= len(entry) <= max_length):
            continue

        score = default_score
        if len(parts) >= 2 and parts[1]:
            try:
                score = max(0, min(100, int(parts[1])))
            except ValueError:
                score = default_score

        if len(parts) >= 3 and parts[2]:
            tags = [t.strip() for t in parts[2].split(",") if t.strip() in VALID_TAGS]
        else:
            tags = []
            if "'" in display:
                tags.append("contraction")
            elif " " in display or "-" in display:
                tags.append("multiword")
            else:
                tags.append("word")

        if not tags:
            tags = ["word"]

        record = {
            "entry": entry,
            "display": display.upper(),
            "score": score,
            "tags": tags,
            "stem": entry.lower(),
        }
        # Keep the highest-scored record if duplicates exist
        if entry not in seen or record["score"] > seen[entry]["score"]:
            seen[entry] = record

    entries = sorted(seen.values(), key=lambda r: (len(r["entry"]), r["entry"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dictionary.json from a raw wordlist.")
    parser.add_argument("--in", dest="input_path", required=True, type=Path)
    parser.add_argument("--out", dest="output_path", required=True, type=Path)
    parser.add_argument("--default-score", type=int, default=50)
    parser.add_argument("--min-length", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=15)
    args = parser.parse_args()

    count = convert_wordlist(
        args.input_path,
        args.output_path,
        default_score=args.default_score,
        min_length=args.min_length,
        max_length=args.max_length,
    )
    print(f"Wrote {count} entries to {args.output_path}")


if __name__ == "__main__":
    main()
