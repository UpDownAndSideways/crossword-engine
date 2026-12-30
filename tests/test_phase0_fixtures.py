"""Phase 0 verification tests: fixture dictionary schema, test masks, and wordlist converter."""

from __future__ import annotations

import json
import re
from collections import Counter, deque
from pathlib import Path

import pytest

from scripts.build_dict import convert_wordlist

ROOT = Path(__file__).resolve().parent.parent
MINI_DICT_PATH = ROOT / "tests" / "fixtures" / "mini_dict.json"
MASKS_DIR = ROOT / "masks"

VALID_TAGS = {"word", "acronym", "contraction", "multiword", "abbr", "proper", "theme"}
EXPECTED_MASKS = ["5x5_open.txt", "7x7_sym.txt", "11x11_dense_a.txt"]


def _load_mask(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_runs(rows: list[str]) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    h, w = len(rows), len(rows[0])
    across: list[list[tuple[int, int]]] = []
    for r in range(h):
        run: list[tuple[int, int]] = []
        for c in range(w):
            if rows[r][c] != "#":
                run.append((r, c))
            else:
                if run:
                    across.append(run)
                    run = []
        if run:
            across.append(run)

    down: list[list[tuple[int, int]]] = []
    for c in range(w):
        run = []
        for r in range(h):
            if rows[r][c] != "#":
                run.append((r, c))
            else:
                if run:
                    down.append(run)
                    run = []
        if run:
            down.append(run)

    return across, down


def test_mini_dict_schema_and_coverage() -> None:
    assert MINI_DICT_PATH.exists(), "mini_dict.json fixture is missing"
    data = json.loads(MINI_DICT_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) >= 300, f"Expected at least 300 fixture entries, got {len(data)}"

    seen_entries: set[str] = set()
    lengths_seen: set[int] = set()
    tags_seen: set[str] = set()
    stem_counts: Counter[str] = Counter()

    for idx, item in enumerate(data):
        entry = item.get("entry")
        display = item.get("display")
        score = item.get("score")
        tags = item.get("tags")
        stem = item.get("stem")

        assert isinstance(entry, str) and len(entry) >= 3, f"Invalid entry at {idx}: {item}"
        assert re.fullmatch(r"[A-Z]+", entry), f"Entry not normalized A-Z: {entry}"
        assert entry not in seen_entries, f"Duplicate entry: {entry}"
        seen_entries.add(entry)
        lengths_seen.add(len(entry))

        assert isinstance(display, str) and len(display) >= 3, f"Invalid display at {idx}: {item}"
        assert isinstance(score, int) and 0 <= score <= 100, f"Invalid score at {idx}: {item}"
        assert isinstance(tags, list) and len(tags) >= 1, f"Empty tags at {idx}: {item}"
        assert set(tags) <= VALID_TAGS, f"Unknown tags at {idx}: {tags}"
        tags_seen.update(tags)

        if stem is not None:
            assert isinstance(stem, str) and len(stem) > 0
            stem_counts[stem] += 1

    # Lengths 3..11 all covered
    assert set(range(3, 12)) <= lengths_seen, f"Missing lengths: {set(range(3, 12)) - lengths_seen}"
    # All tag types represented
    assert VALID_TAGS <= tags_seen, f"Missing tag types: {VALID_TAGS - tags_seen}"
    # Intentional duplicate stems present (e.g., star -> STAR + STARS)
    dup_stems = {s: c for s, c in stem_counts.items() if c >= 2}
    assert len(dup_stems) >= 3, f"Expected intentional duplicate stems, found: {dup_stems}"


@pytest.mark.parametrize("mask_name", EXPECTED_MASKS)
def test_masks_valid_connected_symmetric_and_checked(mask_name: str) -> None:
    path = MASKS_DIR / mask_name
    assert path.exists(), f"Missing mask: {path}"
    rows = _load_mask(path)
    assert len(rows) >= 5
    w = len(rows[0])
    assert all(len(r) == w for r in rows), f"{mask_name} is not rectangular"
    assert all(ch in {"#", "."} for r in rows for ch in r), f"{mask_name} has invalid chars"

    h = len(rows)
    # 180-degree rotational symmetry
    for r in range(h):
        for c in range(w):
            assert rows[r][c] == rows[h - 1 - r][w - 1 - c], (
                f"{mask_name} breaks 180° symmetry at ({r},{c})"
            )

    # Connectivity of white cells
    whites = {(r, c) for r in range(h) for c in range(w) if rows[r][c] == "."}
    assert whites, f"{mask_name} has no white cells"
    start = next(iter(whites))
    visited = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt in whites and nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    assert visited == whites, f"{mask_name} is not connected"

    # Zero stubs < 3 and all white cells checked in both directions
    across, down = _extract_runs(rows)
    assert all(len(run) >= 3 for run in across), f"{mask_name} has Across stub < 3"
    assert all(len(run) >= 3 for run in down), f"{mask_name} has Down stub < 3"

    across_cells = {cell for run in across for cell in run}
    down_cells = {cell for run in down for cell in run}
    assert across_cells == whites, f"{mask_name} has unchecked Across cells"
    assert down_cells == whites, f"{mask_name} has unchecked Down cells"


def test_build_dict_converter(tmp_path: Path) -> None:
    raw = tmp_path / "raw.txt"
    raw.write_text(
        "# comment\n"
        "ASTEROID;90;word,theme\n"
        "ISN'T;65\n"
        "GO TIME;70\n"
        "AB;50\n",
        encoding="utf-8",
    )
    out = tmp_path / "dict.json"
    count = convert_wordlist(raw, out)
    assert count == 3
    parsed = json.loads(out.read_text(encoding="utf-8"))
    by_entry = {e["entry"]: e for e in parsed}
    assert by_entry["ASTEROID"]["score"] == 90
    assert by_entry["ASTEROID"]["tags"] == ["word", "theme"]
    assert by_entry["ISNT"]["tags"] == ["contraction"]
    assert by_entry["GOTIME"]["tags"] == ["multiword"]
