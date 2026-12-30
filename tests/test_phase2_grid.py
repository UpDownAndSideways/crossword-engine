"""Phase 2 verification tests: grid parser, numbering, crossings, validation, and pre-flight checks."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from engine.dictionary import load_dictionary
from engine.grid import (
    PreFlightError,
    load_mask_file,
    parse_and_validate_grid,
    run_preflight,
)

ROOT = Path(__file__).resolve().parent.parent
MINI_DICT_PATH = ROOT / "tests" / "fixtures" / "mini_dict.json"
MASKS_DIR = ROOT / "masks"


def test_5x5_open_numbering_and_crossings() -> None:
    rows = load_mask_file(MASKS_DIR / "5x5_open.txt")
    grid = parse_and_validate_grid(rows, min_slot_length=3, require_all_checked=True)

    assert grid.height == 5 and grid.width == 5
    slot_ids = [s.slot_id for s in grid.slots]
    assert slot_ids == ["1A", "1D", "2D", "3D", "4D", "5D", "6A", "7A", "8A", "9A"]

    across = [s for s in grid.slots if s.direction == "A"]
    down = [s for s in grid.slots if s.direction == "D"]
    assert len(across) == 5 and len(down) == 5

    # Every slot in 5x5 open crosses all 5 perpendicular slots
    for slot in grid.slots:
        assert len(grid.crossings[slot.slot_id]) == 5


def test_disconnected_grid_rejected() -> None:
    mask = [
        "...#...",
        "...#...",
        "...#...",
        "...#...",
        "...#...",
    ]
    with pytest.raises(PreFlightError) as exc_info:
        parse_and_validate_grid(mask, min_slot_length=3)
    assert exc_info.value.code == "DISCONNECTED_GRID"


def test_two_letter_stub_rejected() -> None:
    mask = [
        ".....",
        ".....",
        "..#..",
        ".....",
        ".....",
    ]
    with pytest.raises(PreFlightError) as exc_info:
        parse_and_validate_grid(mask, min_slot_length=3)
    assert exc_info.value.code == "ILLEGAL_STUB"


def test_unchecked_cell_rejected_when_required() -> None:
    # Cell (0, 0) has a 3-letter Down run but only a 1-letter Across run
    mask = [
        ".####",
        ".....",
        ".....",
        ".....",
        ".....",
    ]
    with pytest.raises(PreFlightError) as exc_info:
        parse_and_validate_grid(mask, min_slot_length=3, require_all_checked=True)
    assert exc_info.value.code in {"ILLEGAL_STUB", "UNCHECKED_CELLS"}


def test_contradictory_pinned_seeds_fail_preflight_under_1ms() -> None:
    idx = load_dictionary(MINI_DICT_PATH, min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "5x5_open.txt"))

    t0 = time.perf_counter()
    with pytest.raises(PreFlightError) as exc_info:
        run_preflight(
            grid,
            idx,
            theme_seeds=[
                {"slot_id": "1A", "entry": "HEART"},
                {"slot_id": "1D", "entry": "STARS"},  # 'H' vs 'S' at (0, 0)
            ],
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert exc_info.value.code == "SEED_CROSSING_CONFLICT"
    assert elapsed_ms < 1.0, f"Pre-flight took {elapsed_ms:.3f} ms (expected < 1 ms)"


def test_empty_length_coverage_fails_preflight_under_1ms() -> None:
    # Filter out all length-11 words by setting min_word_score=100
    idx = load_dictionary(MINI_DICT_PATH, min_word_score=100)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "11x11_dense_a.txt"))

    t0 = time.perf_counter()
    with pytest.raises(PreFlightError) as exc_info:
        run_preflight(grid, idx)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert exc_info.value.code == "INSUFFICIENT_LENGTH_COVERAGE"
    assert elapsed_ms < 1.0, f"Pre-flight took {elapsed_ms:.3f} ms (expected < 1 ms)"


def test_valid_preflight_populates_initial_domains() -> None:
    # Self-contained 5x5 double word square (10 distinct words):
    #   S T A R E      Down: S P A R S (1D), T A L E S (2D), A L O N E (3D), R E N T S (4D), E D G E S (5D)
    #   P A L E D  ->  Across: STARE, PALED, ALONG, RENTS, SSSSS?
    # Exact 10-word square:
    #   C A R E S      1D: C R A N E
    #   R E L A Y      2D: A E I O U (no) -> let's use exact crossings:
    #   S A T E S      1D: S P A R E
    #   P A N E L      2D: A A N E D
    # Build exact 10 distinct 5-letter entries from a 5x5 matrix:
    matrix = [
        "STARE",
        "TONER",
        "ANGEL",
        "REALM",
        "SOLOS",
    ]
    across_words = matrix
    down_words = ["".join(matrix[r][c] for r in range(5)) for c in range(5)]
    raw = [
        {"entry": w, "display": w, "score": 80, "tags": ["word"], "stem": w.lower()}
        for w in across_words + down_words
    ]
    idx = load_dictionary(raw_entries=raw, min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "5x5_open.txt"))

    checked = run_preflight(
        grid,
        idx,
        theme_seeds=[{"slot_id": "1A", "entry": "STARE"}],
    )
    assert checked.pinned_seeds == {"1A": "STARE"}
    assert len(checked.initial_domains) == 10
    assert checked.initial_domains["1A"].bit_count() == 1
    assert all(dom > 0 for dom in checked.initial_domains.values())
    assert checked.preflight_ms < 5.0
    # STARE bit must be cleared from other 5-letter slots
    stare_bit = 1 << idx.get_index("STARE")
    for sid, dom in checked.initial_domains.items():
        if sid != "1A":
            assert (dom & stare_bit) == 0
