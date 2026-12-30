"""Anytime Multi-PV engine runner, GridEval scorer, and atomic SIGINT persistence (Phase 4)."""

from __future__ import annotations

import copy
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from engine.dictionary import load_dictionary
from engine.grid import (
    PreFlightError,
    generate_symmetric_mask,
    load_mask_file,
    parse_and_validate_grid,
    run_preflight,
)
from engine.solver import solve_grid, validate_solution_invariants

EFFORT_PRESETS: dict[str, dict[str, Any]] = {
    "bullet": {
        "time_budget_sec": 2.0,
        "max_attempts": 10,
        "max_backtracks_per_seed": 3_000,
        "multi_pv": 3,
    },
    "rapid": {
        "time_budget_sec": 15.0,
        "max_attempts": 50,
        "max_backtracks_per_seed": 10_000,
        "multi_pv": 5,
    },
    "classical": {
        "time_budget_sec": 60.0,
        "max_attempts": 250,
        "max_backtracks_per_seed": 25_000,
        "multi_pv": 5,
    },
    "deep": {
        "time_budget_sec": 300.0,
        "max_attempts": 1_000,
        "max_backtracks_per_seed": 50_000,
        "multi_pv": 10,
    },
}

DEFAULT_EVAL_WEIGHTS: dict[str, float] = {
    "mean_word_score": 1.0,
    "min_word_score": 1.5,
    "theme_bonus_hit": 2.0,
    "letter_variety": 0.4,
    "acronym_penalty": 6.0,
    "contraction_penalty": 8.0,
    "multiword_penalty": 5.0,
    "duplicate_stem_penalty": 25.0,
}


def resolve_search_config(
    search_cfg: Mapping[str, Any] | None,
    *,
    preset_override: str | None = None,
) -> dict[str, Any]:
    """Merge effort preset defaults with explicit search config overrides."""
    cfg = dict(search_cfg or {})
    preset_name = preset_override or cfg.get("preset") or "rapid"
    if preset_name not in EFFORT_PRESETS:
        raise ValueError(f"Unknown effort preset {preset_name!r}; expected one of {sorted(EFFORT_PRESETS)}")

    merged = dict(EFFORT_PRESETS[preset_name])
    merged["preset"] = preset_name
    merged["base_seed"] = 42
    merged["auto_relax"] = False

    # Explicit config fields override preset defaults (unless preset_override is explicitly given
    # and the config didn't specify a value).
    for key in ("base_seed", "time_budget_sec", "max_attempts", "max_backtracks_per_seed", "multi_pv", "auto_relax"):
        if key in cfg and cfg[key] is not None:
            if preset_override is None or key not in EFFORT_PRESETS[preset_name]:
                merged[key] = cfg[key]
    return merged


def evaluate_grid(
    master_grid: Sequence[str],
    entries: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute multi-objective GridEval score and breakdown (§3.4)."""
    w = dict(DEFAULT_EVAL_WEIGHTS)
    if weights:
        w.update(weights)

    scores = [int(e["score"]) for e in entries]
    mean_score = sum(scores) / len(scores) if scores else 0.0
    min_score = min(scores) if scores else 0

    tag_counts: Counter[str] = Counter()
    stem_counts: Counter[str] = Counter()
    theme_hits = 0

    for e in entries:
        tags = set(e.get("tags") or ())
        for t in tags:
            tag_counts[t] += 1
        if "theme" in tags or int(e.get("theme_boost", 0)) > 0:
            theme_hits += 1
        stem = e.get("stem")
        if stem:
            stem_counts[str(stem).lower()] += 1

    duplicate_stems = sum(cnt - 1 for cnt in stem_counts.values() if cnt > 1)

    letters = {ch for row in master_grid for ch in row if "A" <= ch <= "Z"}
    letter_variety = (len(letters) / 26.0) * 100.0

    total = (
        w["mean_word_score"] * mean_score
        + w["min_word_score"] * min_score
        + w["theme_bonus_hit"] * theme_hits
        + w["letter_variety"] * letter_variety
        - w["acronym_penalty"] * tag_counts.get("acronym", 0)
        - w["contraction_penalty"] * tag_counts.get("contraction", 0)
        - w["multiword_penalty"] * tag_counts.get("multiword", 0)
        - w["duplicate_stem_penalty"] * duplicate_stems
    )

    return {
        "total": round(total, 4),
        "mean_word_score": round(mean_score, 4),
        "min_word_score": min_score,
        "theme_hits": theme_hits,
        "letter_variety": round(letter_variety, 4),
        "tag_counts": dict(sorted(tag_counts.items())),
        "duplicate_stems": duplicate_stems,
    }


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via <path>.tmp + os.replace() so output is never truncated."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, target)


def _apply_relaxation_level(
    config: Mapping[str, Any],
    level: int,
) -> tuple[dict[str, Any], list[str]]:
    """Return a deep-copied config with relaxation levels 1..`level` applied, plus human-readable log."""
    cfg = copy.deepcopy(dict(config))
    dict_cfg = cfg.setdefault("dictionary", {})
    theme_cfg = cfg.setdefault("theme", {})
    applied: list[str] = []

    if level >= 1:
        old_min = int(dict_cfg.get("min_word_score", 50))
        new_min = max(20, old_min - 10)
        if new_min != old_min:
            dict_cfg["min_word_score"] = new_min
            applied.append(f"Level 1: lowered min_word_score from {old_min} to {new_min}")
        else:
            applied.append("Level 1: min_word_score already at floor (20)")

    if level >= 2:
        allowed = list(dict_cfg.get("allowed_tags", ["word", "acronym", "theme"]))
        excluded = [t for t in dict_cfg.get("exclude_tags", ["contraction", "multiword"]) if t != "acronym"]
        if "acronym" not in allowed:
            allowed.append("acronym")
        dict_cfg["allowed_tags"] = allowed
        dict_cfg["exclude_tags"] = excluded
        applied.append("Level 2: allowed 'acronym' tag")

    if level >= 3:
        allowed = list(dict_cfg.get("allowed_tags", ["word", "acronym", "theme"]))
        excluded = [
            t
            for t in dict_cfg.get("exclude_tags", ["contraction", "multiword"])
            if t not in {"contraction", "multiword"}
        ]
        for tag in ("contraction", "multiword"):
            if tag not in allowed:
                allowed.append(tag)
        dict_cfg["allowed_tags"] = allowed
        dict_cfg["exclude_tags"] = excluded
        applied.append("Level 3: allowed 'contraction' and 'multiword' tags")

    if level >= 4:
        seeds = list(theme_cfg.get("seeds") or [])
        dropped = None
        for idx, s in enumerate(seeds):
            if s.get("required", True) is False:
                dropped = seeds.pop(idx)
                break
        if dropped is not None:
            theme_cfg["seeds"] = seeds
            applied.append(f"Level 4: dropped optional theme seed {dropped.get('entry')!r} at {dropped.get('slot_id')}")
        else:
            # Also lower min_word_score further to floor 20 if still above 20
            old_min = int(dict_cfg.get("min_word_score", 50))
            if old_min > 20:
                dict_cfg["min_word_score"] = 20
                applied.append(f"Level 4: lowered min_word_score from {old_min} to 20")
            else:
                applied.append("Level 4: no optional theme seeds to drop")

    return cfg, applied


def _run_single_level(
    config: Mapping[str, Any],
    *,
    search_cfg: Mapping[str, Any],
    replay_seed: int | None,
    relax_level: int,
    relaxations_applied: list[str],
    t_start: float,
    stop_flag: list[bool],
    log_stream: Any,
    base_dir: Path | None,
) -> dict[str, Any]:
    """Execute one relaxation level of the engine."""
    grid_cfg = dict(config.get("grid") or {})
    dict_cfg = dict(config.get("dictionary") or {})
    theme_cfg = dict(config.get("theme") or {})
    eval_weights = dict(config.get("eval_weights") or {})

    def _resolve_path(p: str | Path) -> Path:
        path = Path(p)
        if not path.is_absolute() and base_dir is not None:
            return base_dir / path
        return path

    raw_entries = dict_cfg.get("raw_entries")
    base_path = _resolve_path(dict_cfg["base_path"]) if "base_path" in dict_cfg and raw_entries is None else None
    word_index = load_dictionary(
        base_path=base_path,
        raw_entries=raw_entries,
        min_word_score=int(dict_cfg.get("min_word_score", 50)),
        allowed_tags=dict_cfg.get("allowed_tags", ("word", "acronym", "theme")),
        exclude_tags=dict_cfg.get("exclude_tags", ("contraction", "multiword")),
        theme_seeds=theme_cfg.get("seeds") or (),
        theme_bonus_words=theme_cfg.get("bonus_words") or (),
    )

    min_slot_length = int(grid_cfg.get("min_slot_length", 3))
    require_all_checked = bool(grid_cfg.get("require_all_checked", True))

    try:
        if "mask_rows" in grid_cfg:
            mask_rows = grid_cfg["mask_rows"]
        elif grid_cfg.get("mode") == "generate":
            mask_rows = generate_symmetric_mask(
                size=int(grid_cfg.get("size", 11)),
                target_white_pct=float(grid_cfg.get("target_white_pct", 0.78)),
                min_slot_length=min_slot_length,
                require_all_checked=require_all_checked,
                min_long_slots=int(grid_cfg.get("min_long_slots", 0)),
                long_slot_threshold=int(grid_cfg.get("long_slot_threshold", 8)),
                seed=int(search_cfg["base_seed"]),
            )
        else:
            mask_rows = load_mask_file(_resolve_path(grid_cfg["mask_path"]))

        parsed_grid = parse_and_validate_grid(
            mask_rows,
            min_slot_length=min_slot_length,
            require_all_checked=require_all_checked,
        )
        checked_grid = run_preflight(
            parsed_grid,
            word_index,
            theme_seeds=theme_cfg.get("seeds") or (),
        )
    except PreFlightError as exc:
        return {
            "status": "failed",
            "relax_level": relax_level,
            "relaxations_applied": list(relaxations_applied),
            "elapsed_sec": round(time.perf_counter() - t_start, 4),
            "attempts": 0,
            "solutions": [],
            "bottlenecks": [{"slot_id": b, "fail_count": 1} for b in exc.bottlenecks],
            "suggestions": exc.suggestions or [exc.message],
            "error": exc.to_dict(),
        }

    multi_pv = int(search_cfg["multi_pv"])
    max_backtracks = int(search_cfg["max_backtracks_per_seed"])

    if replay_seed is not None:
        seeds_to_try = [replay_seed]
        deadline: float | None = None
    else:
        base_seed = int(search_cfg["base_seed"])
        max_attempts = int(search_cfg["max_attempts"])
        seeds_to_try = [base_seed + i for i in range(max_attempts)]
        deadline = t_start + float(search_cfg["time_budget_sec"])

    seen_grids: set[tuple[str, ...]] = set()
    pool: list[dict[str, Any]] = []
    agg_bottlenecks: Counter[str] = Counter()
    attempts = 0
    best_total: float | None = None

    for seed in seeds_to_try:
        if stop_flag[0]:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            break

        attempts += 1
        res = solve_grid(
            checked_grid,
            word_index,
            seed=seed,
            max_backtracks=max_backtracks,
            deadline=deadline,
            stop_check=lambda: stop_flag[0],
        )

        if not res.solved or res.master_grid is None or res.entries is None:
            for b in res.bottlenecks:
                agg_bottlenecks[b["slot_id"]] += int(b["fail_count"])
            continue

        violations = validate_solution_invariants(
            res.master_grid,
            word_index,
            min_slot_length=min_slot_length,
            require_all_checked=require_all_checked,
            pinned_seeds=checked_grid.pinned_seeds,
            grid_spec=checked_grid,
            exclude_tags=dict_cfg.get("exclude_tags", ("contraction", "multiword")),
        )
        if violations:
            continue

        grid_key = tuple(res.master_grid)
        if grid_key in seen_grids:
            continue
        seen_grids.add(grid_key)

        ev = evaluate_grid(res.master_grid, res.entries, eval_weights)
        exported_entries = [
            {
                "slot_id": e["slot_id"],
                "direction": e["direction"],
                "row": e["row"],
                "col": e["col"],
                "length": e["length"],
                "entry": e["entry"],
                "display": e["display"],
                "score": e["score"],
                "tags": e["tags"],
            }
            for e in res.entries
        ]

        sol_record = {
            "seed": seed,
            "relax_level": relax_level,
            "master_grid": res.master_grid,
            "entries": exported_entries,
            "eval": ev,
            "stats": {
                "backtracks": res.backtracks,
                "nodes_visited": res.nodes_visited,
                "solve_ms": round(res.solve_ms, 3),
            },
        }
        pool.append(sol_record)
        pool.sort(key=lambda s: s["eval"]["total"], reverse=True)
        if len(pool) > multi_pv:
            pool = pool[:multi_pv]

        if best_total is None or ev["total"] > best_total:
            best_total = ev["total"]
            if log_stream is not None:
                print(
                    f"[level {relax_level} | attempt {attempts}] new best eval={best_total:.2f} "
                    f"(seed={seed}, mean={ev['mean_word_score']:.1f}, min={ev['min_word_score']}, "
                    f"theme={ev['theme_hits']}, dups={ev['duplicate_stems']})",
                    file=log_stream,
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t_start, 4)
    if pool:
        return {
            "status": "ok",
            "relax_level": relax_level,
            "relaxations_applied": list(relaxations_applied),
            "elapsed_sec": elapsed,
            "attempts": attempts,
            "solutions": pool,
            "bottlenecks": [],
            "suggestions": [],
        }

    top_b = [{"slot_id": sid, "fail_count": cnt} for sid, cnt in agg_bottlenecks.most_common(5)]
    return {
        "status": "failed",
        "relax_level": relax_level,
        "relaxations_applied": list(relaxations_applied),
        "elapsed_sec": elapsed,
        "attempts": attempts,
        "solutions": [],
        "bottlenecks": top_b,
        "suggestions": [
            "Increase effort preset (e.g. --preset classical) or enable auto_relax.",
            "Lower min_word_score or relax pinned theme seeds on bottleneck slots.",
        ],
    }


def run_engine(
    config: Mapping[str, Any],
    *,
    preset_override: str | None = None,
    replay_seed: int | None = None,
    relax_level: int = 0,
    out_path: str | Path | None = None,
    install_sigint: bool = False,
    log_stream: Any = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the anytime Multi-PV crossword engine (with optional auto-relaxation ladder)."""
    t_start = time.perf_counter()
    if log_stream is None:
        log_stream = sys.stderr

    search_cfg = resolve_search_config(config.get("search"), preset_override=preset_override)
    auto_relax = bool(search_cfg.get("auto_relax", False)) and replay_seed is None

    stop_flag = [False]
    prev_handler = None

    def _on_sigint(_signum: int, _frame: Any) -> None:
        stop_flag[0] = True

    if install_sigint:
        prev_handler = signal.signal(signal.SIGINT, _on_sigint)

    try:
        max_level = 4 if auto_relax else relax_level
        start_level = relax_level
        last_result: dict[str, Any] = {}

        for lvl in range(start_level, max_level + 1):
            if stop_flag[0]:
                break
            lvl_cfg, applied = _apply_relaxation_level(config, lvl)
            last_result = _run_single_level(
                lvl_cfg,
                search_cfg=search_cfg,
                replay_seed=replay_seed,
                relax_level=lvl,
                relaxations_applied=applied,
                t_start=t_start,
                stop_flag=stop_flag,
                log_stream=log_stream,
                base_dir=base_dir,
            )
            if last_result["status"] == "ok":
                break
    finally:
        if install_sigint and prev_handler is not None:
            signal.signal(signal.SIGINT, prev_handler)

    if out_path is not None:
        write_json_atomic(out_path, last_result)
    return last_result
