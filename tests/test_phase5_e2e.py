"""Phase 5 verification tests: symmetric mask generator (100 consecutive), auto-relax ladder, and E2E smoke test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from engine.dictionary import load_dictionary
from engine.engine import run_engine
from engine.grid import generate_symmetric_mask, parse_and_validate_grid
from engine.solver import validate_solution_invariants

ROOT = Path(__file__).resolve().parent.parent
MASKS_DIR = ROOT / "masks"


def test_mask_generator_100_consecutive_valid_masks() -> None:
    for seed in range(1, 101):
        size = 7 if seed % 2 == 0 else 9
        rows = generate_symmetric_mask(
            size=size,
            target_white_pct=0.80,
            min_slot_length=3,
            require_all_checked=True,
            seed=seed,
        )
        assert len(rows) == size
        assert all(len(r) == size for r in rows)
        # 180-degree rotational symmetry
        for r in range(size):
            for c in range(size):
                assert rows[r][c] == rows[size - 1 - r][size - 1 - c]
        # Full grid integrity validation (connectivity, zero stubs < 3, all-checked)
        spec = parse_and_validate_grid(rows, min_slot_length=3, require_all_checked=True)
        assert len(spec.slots) >= 2 * size


def test_auto_relax_ladder_advances_and_logs_relaxations() -> None:
    # Build a 5x5 square where all entries have score=60 and one has tag="acronym",
    # then request an impossible strict config: min_word_score=99, no acronyms.
    sq = ["STARE", "TONER", "ANGEL", "REALM", "SOLOS"]
    across = sq
    down = ["".join(sq[r][c] for r in range(5)) for c in range(5)]
    raw = []
    for i, w in enumerate(across + down):
        tags = ["acronym"] if i == 0 else ["word"]
        raw.append({"entry": w, "display": w, "score": 60, "tags": tags, "stem": w.lower()})

    config = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {
            "raw_entries": raw,
            "min_word_score": 99,
            "allowed_tags": ["word", "theme"],
            "exclude_tags": ["acronym", "contraction", "multiword"],
        },
        "search": {
            "preset": "bullet",
            "base_seed": 42,
            "max_attempts": 5,
            "auto_relax": True,
        },
    }

    res = run_engine(config, log_stream=None)
    assert res["status"] == "ok"
    assert res["relax_level"] == 4
    assert len(res["relaxations_applied"]) == 4
    assert any("acronym" in msg for msg in res["relaxations_applied"])
    assert any("min_word_score" in msg for msg in res["relaxations_applied"])


def test_end_to_end_cli_to_independent_verifier(tmp_path: Path) -> None:
    filled = [
        "STAR###",
        "PLANETS",
        "ORBITAL",
        "SUN#ACE",
        "SOLARIS",
        "METEORS",
        "###MOON",
    ]
    grid = parse_and_validate_grid(
        ["".join("#" if ch == "#" else "." for ch in row) for row in filled]
    )
    raw = [
        {
            "entry": "".join(filled[r][c] for r, c in s.cells),
            "display": "".join(filled[r][c] for r, c in s.cells),
            "score": 82,
            "tags": ["word"],
            "stem": "".join(filled[r][c] for r, c in s.cells).lower(),
        }
        for s in grid.slots
    ]
    dict_path = tmp_path / "e2e_dict.json"
    dict_path.write_text(json.dumps(raw), encoding="utf-8")

    cfg_path = tmp_path / "e2e_config.json"
    out_path = tmp_path / "e2e_result.json"
    cfg = {
        "grid": {"mask_path": str(MASKS_DIR / "7x7_sym.txt"), "min_slot_length": 3},
        "dictionary": {"base_path": str(dict_path), "min_word_score": 50},
        "theme": {
            "seeds": [{"slot_id": "1A", "entry": "STAR", "display": "STAR", "required": True}],
            "bonus_words": [{"entry": "PLANETS", "display": "PLANETS", "score_boost": 15, "tags": ["theme"]}],
        },
        "search": {"preset": "bullet", "base_seed": 42, "max_attempts": 5, "multi_pv": 3},
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "engine.cli", "--config", str(cfg_path), "--out", str(out_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["status"] == "ok"
    assert result["relax_level"] == 0
    winner = result["solutions"][0]

    # Independent full-grid invariant verification
    idx = load_dictionary(
        base_path=dict_path,
        min_word_score=50,
        theme_seeds=cfg["theme"]["seeds"],
        theme_bonus_words=cfg["theme"]["bonus_words"],
    )
    violations = validate_solution_invariants(
        winner["master_grid"],
        idx,
        min_slot_length=3,
        require_all_checked=True,
        pinned_seeds={"1A": "STAR"},
        grid_spec=grid,
    )
    assert violations == []
    assert winner["eval"]["theme_hits"] >= 2
