"""Phase 3 verification tests: CSP/WFC solver, zero-gibberish invariant, determinism, and termination."""

from __future__ import annotations

from pathlib import Path

from engine.dictionary import load_dictionary
from engine.grid import load_mask_file, parse_and_validate_grid, run_preflight
from engine.solver import solve_grid, validate_solution_invariants

ROOT = Path(__file__).resolve().parent.parent
MINI_DICT_PATH = ROOT / "tests" / "fixtures" / "mini_dict.json"
MASKS_DIR = ROOT / "masks"


def _build_solvable_5x5_dict() -> list[dict]:
    """Return 20 distinct real-like 5-letter words containing 2 valid 5x5 double squares."""
    squares = [
        ["STARE", "TONER", "ANGEL", "REALM", "SOLOS"],
        ["BREAD", "READY", "EAGER", "ADEPT", "DRESS"],
    ]
    seen: set[str] = set()
    raw: list[dict] = []
    for sq in squares:
        across = sq
        down = ["".join(sq[r][c] for r in range(5)) for c in range(5)]
        for i, w in enumerate(across + down):
            if w not in seen:
                seen.add(w)
                raw.append({"entry": w, "display": w, "score": 70 + (i % 20), "tags": ["word"], "stem": w.lower()})
    return raw


def _build_solvable_7x7_dict() -> list[dict]:
    """Return a clean dictionary guaranteed to solve 7x7_sym.txt (with extra distractors)."""
    # 7x7_sym.txt layout:
    # ....###
    # .......
    # .......
    # ...#...
    # .......
    # .......
    # ###....
    filled = [
        "STAR###",
        "PLANETS",
        "ORBITAL",
        "SUN#ACE",
        "SOLARIS",
        "METEORS",
        "###MOON",
    ]
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "7x7_sym.txt"))
    words: set[str] = set()
    for slot in grid.slots:
        words.add("".join(filled[r][c] for r, c in slot.cells))
    raw = [
        {"entry": w, "display": w, "score": 80, "tags": ["word"], "stem": w.lower()}
        for w in sorted(words)
    ]
    # Add extra words from mini_dict.json so the solver has real branching choices
    base_idx = load_dictionary(MINI_DICT_PATH, min_word_score=50)
    for group in base_idx.entries_by_length.values():
        for e in group:
            if e.entry not in words:
                raw.append(
                    {
                        "entry": e.entry,
                        "display": e.display,
                        "score": e.score,
                        "tags": list(e.tags),
                        "stem": e.stem,
                    }
                )
    return raw


def test_solve_5x5_open_under_200ms_and_zero_gibberish() -> None:
    idx = load_dictionary(raw_entries=_build_solvable_5x5_dict(), min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "5x5_open.txt"))
    checked = run_preflight(grid, idx)

    res = solve_grid(checked, idx, seed=42, max_backtracks=5_000)
    assert res.solved, f"Expected 5x5 solve, got {res.reason} ({res.bottlenecks})"
    assert res.solve_ms < 200.0, f"5x5 solve took {res.solve_ms:.1f} ms"
    assert res.master_grid is not None

    violations = validate_solution_invariants(
        res.master_grid,
        idx,
        min_slot_length=3,
        require_all_checked=True,
        grid_spec=checked,
    )
    assert violations == [], f"Invariant violations: {violations}"


def test_solve_7x7_sym_under_200ms_and_zero_gibberish() -> None:
    idx = load_dictionary(raw_entries=_build_solvable_7x7_dict(), min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "7x7_sym.txt"))
    checked = run_preflight(grid, idx, theme_seeds=[{"slot_id": "1A", "entry": "STAR"}])

    res = solve_grid(checked, idx, seed=7, max_backtracks=5_000)
    assert res.solved, f"Expected 7x7 solve, got {res.reason} ({res.bottlenecks})"
    assert res.solve_ms < 200.0, f"7x7 solve took {res.solve_ms:.1f} ms"
    assert res.master_grid is not None

    violations = validate_solution_invariants(
        res.master_grid,
        idx,
        min_slot_length=3,
        require_all_checked=True,
        pinned_seeds=checked.pinned_seeds,
        grid_spec=checked,
    )
    assert violations == [], f"Invariant violations: {violations}"


def test_determinism_same_seed_identical_master_grid() -> None:
    idx = load_dictionary(raw_entries=_build_solvable_5x5_dict(), min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "5x5_open.txt"))
    checked = run_preflight(grid, idx)

    res1 = solve_grid(checked, idx, seed=12345, max_backtracks=5_000)
    res2 = solve_grid(checked, idx, seed=12345, max_backtracks=5_000)
    assert res1.solved and res2.solved
    assert res1.master_grid == res2.master_grid
    assert res1.entries == res2.entries


def test_impossible_grid_terminates_cleanly_with_bottlenecks() -> None:
    # Build a 5x5 dictionary that passes initial AC-3 (every position has overlapping letters)
    # but has no 10-distinct-word 5x5 solution, forcing backtracking and bottleneck tracking.
    words = [
        "AAAAA", "AAAAB", "AAABA", "AABAA", "ABAAA", "BAAAA",
        "BBBBB", "BBBBA", "BBBAB", "BBABB", "BABBB", "ABBBB",
    ]
    # Remove AAAAA/BBBBB so no uniform square exists, while keeping A/B at every position
    words = [w for w in words if w not in {"AAAAA", "BBBBB"}]
    raw = [
        {"entry": w, "display": w, "score": 70, "tags": ["word"], "stem": w.lower()}
        for w in words
    ]
    idx = load_dictionary(raw_entries=raw, min_word_score=50)
    grid = parse_and_validate_grid(load_mask_file(MASKS_DIR / "5x5_open.txt"))
    checked = run_preflight(grid, idx)

    res = solve_grid(checked, idx, seed=42, max_backtracks=25)
    assert not res.solved
    assert res.reason in {"backtrack_limit", "exhausted"}
    assert res.backtracks <= 25
    assert len(res.bottlenecks) > 0
    assert all("slot_id" in b and b["fail_count"] > 0 for b in res.bottlenecks)
