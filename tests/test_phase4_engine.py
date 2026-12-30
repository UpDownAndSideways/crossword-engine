"""Phase 4 verification tests: GridEval, Multi-PV deduplication, presets, CLI replay, and SIGINT atomic save."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from engine.engine import evaluate_grid, run_engine

ROOT = Path(__file__).resolve().parent.parent
MASKS_DIR = ROOT / "masks"


def _build_multi_square_dict() -> list[dict]:
    """Build a dictionary with 8 distinct 5x5 double word squares (varying scores) for Multi-PV tests."""
    squares = [
        (["STARE", "TONER", "ANGEL", "REALM", "SOLOS"], 60),
        (["BREAD", "READY", "EAGER", "ADEPT", "DRESS"], 70),
        (["LASER", "ARENA", "SENSE", "ENSUE", "RATES"], 80),
        (["SHARE", "HAVEN", "AVERT", "RERAN", "ENTER"], 85),
        (["PLANE", "LINER", "ANGLE", "NEEDS", "ERASE"], 90),
        (["CRANE", "RULER", "ALONE", "NERVY", "ERECT"], 75),
        (["FLAME", "LATER", "ATONE", "MENDS", "ERASE"], 65),
        (["STONE", "TONIC", "ONION", "NICER", "ECZEM"], 92),
    ]
    seen: dict[str, dict] = {}
    for sq, base_score in squares:
        across = sq
        down = ["".join(sq[r][c] for r in range(5)) for c in range(5)]
        for i, w in enumerate(across + down):
            score = min(100, base_score + (i % 5))
            if w not in seen or score > seen[w]["score"]:
                seen[w] = {
                    "entry": w,
                    "display": w,
                    "score": score,
                    "tags": ["word"],
                    "stem": w.lower(),
                }
    return list(seen.values())


def test_grid_eval_duplicate_stem_penalty_and_breakdown() -> None:
    master_grid = ["STAR#", "STARS"]
    entries_with_dup = [
        {"entry": "STAR", "score": 85, "tags": ["word"], "stem": "star", "theme_boost": 0},
        {"entry": "STARS", "score": 85, "tags": ["word", "theme"], "stem": "star", "theme_boost": 10},
    ]
    entries_no_dup = [
        {"entry": "STAR", "score": 85, "tags": ["word"], "stem": "star", "theme_boost": 0},
        {"entry": "MOON", "score": 85, "tags": ["word", "theme"], "stem": "moon", "theme_boost": 10},
    ]
    ev_dup = evaluate_grid(master_grid, entries_with_dup)
    ev_clean = evaluate_grid(master_grid, entries_no_dup)

    assert ev_dup["duplicate_stems"] == 1
    assert ev_clean["duplicate_stems"] == 0
    assert ev_dup["theme_hits"] == 1
    assert ev_clean["total"] - ev_dup["total"] == 25.0


def test_multi_pv_returns_distinct_grids_sorted_descending() -> None:
    config = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {"raw_entries": _build_multi_square_dict(), "min_word_score": 50},
        "search": {
            "preset": "rapid",
            "base_seed": 1,
            "max_attempts": 40,
            "time_budget_sec": 5.0,
            "multi_pv": 5,
        },
    }
    res = run_engine(config, log_stream=None)
    assert res["status"] == "ok"
    sols = res["solutions"]
    assert 2 <= len(sols) <= 5

    # Distinct master_grids
    grid_keys = [tuple(s["master_grid"]) for s in sols]
    assert len(grid_keys) == len(set(grid_keys))

    # Sorted descending by eval.total
    totals = [s["eval"]["total"] for s in sols]
    assert totals == sorted(totals, reverse=True)


def test_rapid_at_least_as_good_as_single_seed_bullet() -> None:
    raw = _build_multi_square_dict()
    bullet_cfg = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {"raw_entries": raw, "min_word_score": 50},
        "search": {"preset": "bullet", "base_seed": 10, "max_attempts": 1},
    }
    rapid_cfg = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {"raw_entries": raw, "min_word_score": 50},
        "search": {"preset": "rapid", "base_seed": 10, "max_attempts": 30, "time_budget_sec": 5.0},
    }
    res_bullet = run_engine(bullet_cfg, log_stream=None)
    res_rapid = run_engine(rapid_cfg, log_stream=None)

    assert res_bullet["status"] == "ok"
    assert res_rapid["status"] == "ok"
    assert res_rapid["solutions"][0]["eval"]["total"] >= res_bullet["solutions"][0]["eval"]["total"]


def test_cli_deterministic_replay_and_sigint_atomic_save(tmp_path: Path) -> None:
    dict_path = tmp_path / "dict.json"
    dict_path.write_text(json.dumps(_build_multi_square_dict()), encoding="utf-8")

    # 1. Normal CLI run + deterministic replay
    cfg_path = tmp_path / "config.json"
    out_path = tmp_path / "result.json"
    replay_path = tmp_path / "replay.json"

    cfg = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {"base_path": str(dict_path), "min_word_score": 50},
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
    res = json.loads(out_path.read_text(encoding="utf-8"))
    assert res["status"] == "ok"
    winner = res["solutions"][0]

    # Replay exact winning seed
    proc_replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "engine.cli",
            "--config",
            str(cfg_path),
            "--out",
            str(replay_path),
            "--seed",
            str(winner["seed"]),
            "--relax-level",
            str(winner["relax_level"]),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_replay.returncode == 0, proc_replay.stderr
    replayed = json.loads(replay_path.read_text(encoding="utf-8"))
    assert replayed["solutions"][0]["master_grid"] == winner["master_grid"]

    # 2. SIGINT mid-run writes valid, non-truncated JSON with best_so_far
    sigint_cfg_path = tmp_path / "sigint_config.json"
    sigint_out_path = tmp_path / "sigint_result.json"
    sigint_cfg = {
        "grid": {"mask_path": str(MASKS_DIR / "5x5_open.txt"), "min_slot_length": 3},
        "dictionary": {"base_path": str(dict_path), "min_word_score": 50},
        "search": {
            "preset": "deep",
            "base_seed": 1,
            "max_attempts": 100_000,
            "time_budget_sec": 60.0,
            "multi_pv": 5,
        },
    }
    sigint_cfg_path.write_text(json.dumps(sigint_cfg), encoding="utf-8")

    p = subprocess.Popen(
        [sys.executable, "-m", "engine.cli", "--config", str(sigint_cfg_path), "--out", str(sigint_out_path)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Wait briefly so at least a few solutions are found, then send SIGINT
    time.sleep(0.35)
    p.send_signal(signal.SIGINT)
    _, stderr = p.communicate(timeout=5)
    assert p.returncode == 0, f"Expected clean exit on SIGINT, got {p.returncode}: {stderr}"
    assert sigint_out_path.exists()
    assert not sigint_out_path.with_suffix(".json.tmp").exists()
    sigint_res = json.loads(sigint_out_path.read_text(encoding="utf-8"))
    assert sigint_res["status"] == "ok"
    assert len(sigint_res["solutions"]) >= 1
