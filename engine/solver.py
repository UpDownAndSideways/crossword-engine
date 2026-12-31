"""Core CSP / WFC backtracking solver with MRV, fast LCV, and AC-3 propagation (Phase 3)."""

from __future__ import annotations

import math
import random
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from engine.dictionary import WordEntry, WordIndex
from engine.grid import GridSpec

_ORD_A = ord("A")


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Result of a single seeded CSP/WFC solve attempt."""

    solved: bool
    seed: int
    reason: str  # "solved", "backtrack_limit", "timeout", "exhausted", "interrupted"
    master_grid: list[str] | None = None
    entries: list[dict[str, Any]] | None = None
    backtracks: int = 0
    nodes_visited: int = 0
    solve_ms: float = 0.0
    bottlenecks: list[dict[str, Any]] = field(default_factory=list)


def _allowed_letter_mask(domain: int, pos_masks: tuple[int, ...]) -> int:
    """Return a 26-bit mask of letters A-Z present at this position in `domain`."""
    letters = 0
    for ch_idx in range(26):
        if domain & pos_masks[ch_idx]:
            letters |= 1 << ch_idx
    return letters


def _filter_domain_by_letters(
    domain: int,
    pos_masks: tuple[int, ...],
    allowed_letters_26: int,
) -> int:
    """Intersect `domain` with the union of bitmasks for `allowed_letters_26`."""
    union_mask = 0
    m = allowed_letters_26
    while m:
        lsb = m & -m
        ch_idx = lsb.bit_length() - 1
        union_mask |= pos_masks[ch_idx]
        m ^= lsb
    return domain & union_mask


def solve_grid(
    grid: GridSpec,
    word_index: WordIndex,
    *,
    seed: int = 42,
    max_backtracks: int = 10_000,
    deadline: float | None = None,
    lcv_weight: float = 3.0,
    jitter: float = 4.0,
    stop_check: Callable[[], bool] | None = None,
) -> SolveResult:
    """Run deterministic CSP/WFC backtracking with MRV, fast LCV, and full AC-3 propagation.

    Expects `grid` to have been validated by `run_preflight()` (populated `initial_domains`).
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Pre-build fast lookup structures
    slots_by_id = grid.slots_by_id
    crossings = grid.crossings
    pos_letter_mask = word_index.pos_letter_mask
    entries_by_length = word_index.entries_by_length

    slots_by_length: dict[int, list[str]] = {}
    for slot in grid.slots:
        slots_by_length.setdefault(slot.length, []).append(slot.slot_id)

    # Deterministic per-seed tie-breaker for slot selection
    slot_tie_order = {s.slot_id: rng.random() for s in grid.slots}

    # dom/wdeg conflict weights (preserved across rapid restarts!)
    slot_weight: dict[str, float] = {s.slot_id: 1.0 for s in grid.slots}
    fail_count: Counter[str] = Counter()

    total_slots = len(grid.slots)
    backtracks = 0
    nodes_visited = 0
    stop_reason = "exhausted"

    # Working state (reset on each geometric restart)
    domains: dict[str, int] = dict(grid.initial_domains)
    assigned: dict[str, int] = {}

    def _reset_state() -> None:
        domains.clear()
        domains.update(grid.initial_domains)
        assigned.clear()
        for sid, seed_word in grid.pinned_seeds.items():
            idx = word_index.get_index(seed_word)
            if idx is not None:
                assigned[sid] = idx

    _reset_state()

    def _undo(trail: list[tuple[str, int]]) -> None:
        for sid, old_dom in reversed(trail):
            domains[sid] = old_dom

    def _record_fail(sid: str) -> None:
        fail_count[sid] += 1
        slot_weight[sid] += 1.0

    def _propagate(start_sid: str, word_idx: int, trail: list[tuple[str, int]]) -> bool:
        """Assign word_idx to start_sid, prune duplicate word from same-length slots, and run AC-3."""
        slot_len = slots_by_id[start_sid].length
        old_dom = domains[start_sid]
        new_dom = 1 << word_idx
        if old_dom != new_dom:
            trail.append((start_sid, old_dom))
            domains[start_sid] = new_dom

        # 1. Eager duplicate-entry ban: clear word_idx bit from all other unfilled slots of same length
        clear_mask = ~new_dom
        queue: deque[str] = deque([start_sid])
        in_queue: set[str] = {start_sid}

        for other_sid in slots_by_length[slot_len]:
            if other_sid == start_sid or other_sid in assigned:
                continue
            odom = domains[other_sid]
            if odom & new_dom:
                ndom = odom & clear_mask
                if ndom == 0:
                    _record_fail(other_sid)
                    return False
                trail.append((other_sid, odom))
                domains[other_sid] = ndom
                if other_sid not in in_queue:
                    queue.append(other_sid)
                    in_queue.add(other_sid)

        # 2. Full AC-3 propagation across crossings
        while queue:
            sid = queue.popleft()
            in_queue.discard(sid)
            s_len = slots_by_id[sid].length
            dom = domains[sid]
            pm_a = pos_letter_mask[s_len]

            for cr in crossings[sid]:
                other_id = cr.other_slot_id
                other_len = slots_by_id[other_id].length
                other_dom = domains[other_id]

                allowed_26 = _allowed_letter_mask(dom, pm_a[cr.my_pos])
                if allowed_26 == 0:
                    _record_fail(sid)
                    return False

                new_other_dom = _filter_domain_by_letters(
                    other_dom,
                    pos_letter_mask[other_len][cr.other_pos],
                    allowed_26,
                )
                if new_other_dom == 0:
                    _record_fail(other_id)
                    return False

                if new_other_dom != other_dom:
                    trail.append((other_id, other_dom))
                    domains[other_id] = new_other_dom
                    if other_id not in in_queue:
                        queue.append(other_id)
                        in_queue.add(other_id)

        return True

    def _select_mrv_slot() -> str | None:
        """Pick unfilled slot minimizing dom/wdeg (domain_size / conflict_weight)."""
        best_sid: str | None = None
        best_key: tuple[float, int, float] | None = None

        for slot in grid.slots:
            sid = slot.slot_id
            if sid in assigned:
                continue
            dom_size = domains[sid].bit_count()
            if dom_size == 0:
                return sid  # immediate failure
            unfilled_cross = sum(1 for cr in crossings[sid] if cr.other_slot_id not in assigned)
            ratio = dom_size / slot_weight[sid]
            key = (ratio, -unfilled_cross, slot_tie_order[sid])
            if best_key is None or key < best_key:
                best_key = key
                best_sid = sid
        return best_sid

    def _order_candidates(sid: str) -> list[int]:
        """Fast Bottleneck LCV + word_score + theme_bonus + seeded jitter ordering."""
        dom = domains[sid]
        slot_len = slots_by_id[sid].length
        entries = entries_by_length[slot_len]

        # Precompute per-crossing letter log-counts: O(26 * unfilled_crossings)
        cross_log_tables: list[tuple[int, list[float]]] = []
        for cr in crossings[sid]:
            other_id = cr.other_slot_id
            if other_id in assigned:
                continue
            other_len = slots_by_id[other_id].length
            other_dom = domains[other_id]
            other_pm = pos_letter_mask[other_len][cr.other_pos]
            counts = [0.0] * 26
            for ch_idx in range(26):
                c = (other_dom & other_pm[ch_idx]).bit_count()
                if c > 0:
                    counts[ch_idx] = math.log(c + 1)
                else:
                    counts[ch_idx] = -1e9  # dead letter
            cross_log_tables.append((cr.my_pos, counts))

        scored: list[tuple[float, int]] = []
        max_eval = 128
        n_total = len(entries)
        dom_size = dom.bit_count()

        if dom_size <= max_eval:
            candidate_indices: list[int] = []
            m = dom
            while m:
                lsb = m & -m
                candidate_indices.append(lsb.bit_length() - 1)
                m ^= lsb
        else:
            offset = rng.randrange(n_total)
            candidate_indices = []
            hi = dom >> offset
            while hi and len(candidate_indices) < max_eval:
                lsb = hi & -hi
                candidate_indices.append(offset + lsb.bit_length() - 1)
                hi ^= lsb
            if len(candidate_indices) < max_eval:
                lo = dom & ((1 << offset) - 1)
                while lo and len(candidate_indices) < max_eval:
                    lsb = lo & -lo
                    candidate_indices.append(lsb.bit_length() - 1)
                    lo ^= lsb

        bottleneck_weight = 6.0
        for idx in candidate_indices:
            e: WordEntry = entries[idx]
            word = e.entry
            lcv = 0.0
            min_cross = 1e9
            dead = False
            for my_pos, table in cross_log_tables:
                val = table[ord(word[my_pos]) - _ORD_A]
                if val < -1e8:
                    dead = True
                    break
                lcv += val
                if val < min_cross:
                    min_cross = val
            if dead:
                continue
            bn_bonus = (bottleneck_weight * min_cross) if cross_log_tables else 0.0
            total_score = (
                e.score
                + e.theme_boost
                + lcv_weight * lcv
                + bn_bonus
                + (rng.uniform(0.0, jitter) if jitter > 0.0 else 0.0)
            )
            scored.append((total_score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    restart_limit = 0

    def _search() -> bool:
        nonlocal backtracks, nodes_visited, stop_reason

        if len(assigned) == total_slots:
            return True

        if stop_check is not None and stop_check():
            stop_reason = "interrupted"
            return False
        if deadline is not None and time.perf_counter() >= deadline:
            stop_reason = "timeout"
            return False

        sid = _select_mrv_slot()
        if sid is None:
            return True
        if domains[sid] == 0:
            _record_fail(sid)
            return False

        candidates = _order_candidates(sid)
        for word_idx in candidates:
            nodes_visited += 1
            trail: list[tuple[str, int]] = []
            assigned[sid] = word_idx

            if _propagate(sid, word_idx, trail):
                if _search():
                    return True

            del assigned[sid]
            _undo(trail)

            if stop_reason in {"timeout", "interrupted", "backtrack_limit", "restart"}:
                return False

            backtracks += 1
            if backtracks >= max_backtracks:
                stop_reason = "backtrack_limit"
                return False
            if backtracks >= restart_limit:
                stop_reason = "restart"
                return False

        return False

    # Geometric rapid restarts preserving dom/wdeg conflict weights
    solved = False
    restart_budget = 400
    while True:
        restart_limit = min(max_backtracks, backtracks + restart_budget)
        stop_reason = "exhausted"
        if _search():
            solved = True
            break
        if stop_reason != "restart":
            break
        _reset_state()
        restart_budget = int(restart_budget * 1.6)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if solved:
        master_grid, entries_out = _materialize_solution(grid, word_index, assigned)
        return SolveResult(
            solved=True,
            seed=seed,
            reason="solved",
            master_grid=master_grid,
            entries=entries_out,
            backtracks=backtracks,
            nodes_visited=nodes_visited,
            solve_ms=solve_ms,
            bottlenecks=[],
        )

    top_bottlenecks = [
        {"slot_id": sid, "fail_count": cnt}
        for sid, cnt in fail_count.most_common(5)
    ]
    return SolveResult(
        solved=False,
        seed=seed,
        reason=stop_reason,
        master_grid=None,
        entries=None,
        backtracks=backtracks,
        nodes_visited=nodes_visited,
        solve_ms=solve_ms,
        bottlenecks=top_bottlenecks,
    )


def _materialize_solution(
    grid: GridSpec,
    word_index: WordIndex,
    assigned: dict[str, int],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build `master_grid` strings and `entries` metadata list from solved slot assignments."""
    chars = [list(row) for row in grid.rows]
    entries_out: list[dict[str, Any]] = []

    for slot in grid.slots:
        word_idx = assigned[slot.slot_id]
        we: WordEntry = word_index.entries_by_length[slot.length][word_idx]
        for pos, (r, c) in enumerate(slot.cells):
            chars[r][c] = we.entry[pos]
        entries_out.append(
            {
                "slot_id": slot.slot_id,
                "direction": slot.direction,
                "row": slot.row,
                "col": slot.col,
                "length": slot.length,
                "entry": we.entry,
                "display": we.display,
                "score": we.score,
                "tags": sorted(we.tags),
                "stem": we.stem,
                "theme_boost": we.theme_boost,
            }
        )

    master_grid = ["".join(row) for row in chars]
    return master_grid, entries_out


def validate_solution_invariants(
    master_grid: Sequence[str],
    word_index: WordIndex,
    *,
    min_slot_length: int = 3,
    require_all_checked: bool = True,
    pinned_seeds: dict[str, str] | None = None,
    grid_spec: GridSpec | None = None,
    exclude_tags: Sequence[str] = (),
) -> list[str]:
    """Standalone post-solve invariant validator (§5). Returns a list of violation strings (empty = PASS)."""
    errors: list[str] = []
    if not master_grid:
        return ["master_grid is empty"]

    h = len(master_grid)
    w = len(master_grid[0])

    # 1. Grid shape & alphabet
    for r, row in enumerate(master_grid):
        if len(row) != w:
            errors.append(f"Row {r} length {len(row)} != {w}")
        for c, ch in enumerate(row):
            if ch != "#" and not ("A" <= ch <= "Z"):
                errors.append(f"Invalid char {ch!r} at ({r},{c})")
    if errors:
        return errors

    # 2. Connectivity of white cells
    whites = {(r, c) for r in range(h) for c in range(w) if master_grid[r][c] != "#"}
    if not whites:
        return ["No white cells in master_grid"]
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
    if visited != whites:
        errors.append(f"Grid is disconnected ({len(whites) - len(visited)} unreachable cells)")

    # 3. Extract all maximal horizontal & vertical runs directly from master_grid
    extracted_words: list[str] = []
    across_cells: set[tuple[int, int]] = set()
    down_cells: set[tuple[int, int]] = set()

    for r in range(h):
        c = 0
        while c < w:
            if master_grid[r][c] == "#":
                c += 1
                continue
            run_chars: list[str] = []
            run_coords: list[tuple[int, int]] = []
            while c < w and master_grid[r][c] != "#":
                run_chars.append(master_grid[r][c])
                run_coords.append((r, c))
                c += 1
            if len(run_chars) < min_slot_length:
                errors.append(f"Illegal Across stub {''.join(run_chars)!r} at row {r}")
            else:
                extracted_words.append("".join(run_chars))
                across_cells.update(run_coords)

    for c in range(w):
        r = 0
        while r < h:
            if master_grid[r][c] == "#":
                r += 1
                continue
            run_chars = []
            run_coords = []
            while r < h and master_grid[r][c] != "#":
                run_chars.append(master_grid[r][c])
                run_coords.append((r, c))
                r += 1
            if len(run_chars) < min_slot_length:
                errors.append(f"Illegal Down stub {''.join(run_chars)!r} at col {c}")
            else:
                extracted_words.append("".join(run_chars))
                down_cells.update(run_coords)

    if require_all_checked:
        unchecked = whites - (across_cells & down_cells)
        if unchecked:
            errors.append(f"Unchecked white cells: {sorted(unchecked)[:5]}")

    # 4. Across & Down dictionary validity + tag compliance
    exclude_set = frozenset(exclude_tags)
    for word in extracted_words:
        idx = word_index.get_index(word)
        if idx is None:
            errors.append(f"Word {word!r} not in allowed dictionary")
        elif exclude_set:
            we = word_index.entries_by_length[len(word)][idx]
            if we.tags & exclude_set:
                errors.append(f"Word {word!r} carries excluded tag(s): {sorted(we.tags & exclude_set)}")

    # 5. No duplicate entries
    if len(extracted_words) != len(set(extracted_words)):
        dups = [w for w, cnt in Counter(extracted_words).items() if cnt > 1]
        errors.append(f"Duplicate entries in grid: {dups}")

    # 6. Theme honesty (pinned seeds appear verbatim at target coordinates)
    if pinned_seeds and grid_spec is not None:
        for sid, expected_word in pinned_seeds.items():
            slot = grid_spec.slots_by_id[sid]
            actual = "".join(master_grid[r][c] for r, c in slot.cells)
            if actual != expected_word:
                errors.append(f"Pinned seed {sid}: expected {expected_word!r}, got {actual!r}")

    return errors
