"""Grid mask parser, slot extractor, validator, and pre-flight checks (Phase 2)."""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from engine.dictionary import WordIndex, normalize_entry

_ORD_A = ord("A")
_VALID_CHARS = frozenset("#.ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class PreFlightError(ValueError):
    """Structured error raised when a grid or seed configuration fails pre-flight checks."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        bottlenecks: Sequence[str] = (),
        suggestions: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.bottlenecks = list(bottlenecks)
        self.suggestions = list(suggestions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "bottlenecks": self.bottlenecks,
            "suggestions": self.suggestions,
        }


@dataclass(frozen=True, slots=True)
class Slot:
    """A single Across or Down word slot in a crossword grid."""

    slot_id: str
    number: int
    direction: str  # "A" or "D"
    row: int
    col: int
    length: int
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Crossing:
    """Intersection between two slots."""

    my_pos: int
    other_slot_id: str
    other_pos: int


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Validated crossword grid structure, crossings, pinned seeds, and initial AC-3 domains."""

    rows: tuple[str, ...]
    height: int
    width: int
    min_slot_length: int
    require_all_checked: bool
    slots: tuple[Slot, ...]
    slots_by_id: dict[str, Slot]
    crossings: dict[str, tuple[Crossing, ...]]
    pinned_seeds: dict[str, str] = field(default_factory=dict)
    initial_domains: dict[str, int] = field(default_factory=dict)
    preflight_ms: float = 0.0


def parse_mask_text(raw_text: str) -> tuple[str, ...]:
    """Parse raw mask text into normalized uppercase rows, stripping blank lines and whitespace."""
    rows = [line.strip().upper() for line in raw_text.splitlines() if line.strip()]
    if not rows:
        raise PreFlightError(
            "EMPTY_MASK",
            "Mask is empty.",
            suggestions=["Provide a non-empty grid mask using '#' and '.'."],
        )
    width = len(rows[0])
    for r_idx, row in enumerate(rows):
        if len(row) != width:
            raise PreFlightError(
                "NON_RECTANGULAR",
                f"Row {r_idx} has length {len(row)}, expected {width}.",
                suggestions=["Ensure every row in the mask has identical length."],
            )
        for c_idx, ch in enumerate(row):
            if ch not in _VALID_CHARS:
                raise PreFlightError(
                    "INVALID_CHAR",
                    f"Invalid character {ch!r} at ({r_idx}, {c_idx}).",
                    suggestions=["Use only '#', '.', or pre-filled A-Z letters."],
                )
    return tuple(rows)


def load_mask_file(path: str | Path) -> tuple[str, ...]:
    """Load and parse a .txt mask file."""
    return parse_mask_text(Path(path).read_text(encoding="utf-8"))


def _check_connectivity(rows: tuple[str, ...]) -> None:
    h, w = len(rows), len(rows[0])
    whites = {(r, c) for r in range(h) for c in range(w) if rows[r][c] != "#"}
    if not whites:
        raise PreFlightError(
            "NO_WHITE_CELLS",
            "Grid contains no white squares.",
            suggestions=["Add white squares ('.') to the mask."],
        )
    start = next(iter(whites))
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt in whites and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    if visited != whites:
        disconnected = len(whites) - len(visited)
        raise PreFlightError(
            "DISCONNECTED_GRID",
            f"Grid white squares are not connected ({disconnected} unreachable cells).",
            suggestions=["Remove '#' blocks that split the grid into isolated regions."],
        )


def parse_and_validate_grid(
    rows: Sequence[str],
    *,
    min_slot_length: int = 3,
    require_all_checked: bool = True,
) -> GridSpec:
    """Validate grid integrity (shape, connectivity, stubs, checking) and extract numbered slots + crossings."""
    norm_rows = parse_mask_text("\n".join(rows))
    _check_connectivity(norm_rows)

    h, w = len(norm_rows), len(norm_rows[0])

    # Extract maximal horizontal and vertical runs to detect illegal stubs and build slots
    across_runs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    across_cells: set[tuple[int, int]] = set()
    for r in range(h):
        c = 0
        while c < w:
            if norm_rows[r][c] == "#":
                c += 1
                continue
            start_c = c
            run: list[tuple[int, int]] = []
            while c < w and norm_rows[r][c] != "#":
                run.append((r, c))
                c += 1
            if len(run) == 1:
                if require_all_checked or min_slot_length > 1:
                    raise PreFlightError(
                        "ILLEGAL_STUB",
                        f"Across run of length 1 at ({r}, {start_c}) is shorter than min_slot_length={min_slot_length}.",
                        bottlenecks=[f"({r},{start_c})"],
                        suggestions=["Adjust '#' placement to eliminate 1- and 2-letter stubs."],
                    )
            elif len(run) < min_slot_length:
                raise PreFlightError(
                    "ILLEGAL_STUB",
                    f"Across stub of length {len(run)} at ({r}, {start_c}) is shorter than min_slot_length={min_slot_length}.",
                    bottlenecks=[f"({r},{start_c})"],
                    suggestions=["Adjust '#' placement or lower min_slot_length."],
                )
            if len(run) >= min_slot_length:
                across_runs[(r, start_c)] = run
                across_cells.update(run)

    down_runs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    down_cells: set[tuple[int, int]] = set()
    for c in range(w):
        r = 0
        while r < h:
            if norm_rows[r][c] == "#":
                r += 1
                continue
            start_r = r
            run = []
            while r < h and norm_rows[r][c] != "#":
                run.append((r, c))
                r += 1
            if len(run) == 1:
                if require_all_checked or min_slot_length > 1:
                    raise PreFlightError(
                        "ILLEGAL_STUB",
                        f"Down run of length 1 at ({start_r}, {c}) is shorter than min_slot_length={min_slot_length}.",
                        bottlenecks=[f"({start_r},{c})"],
                        suggestions=["Adjust '#' placement to eliminate 1- and 2-letter stubs."],
                    )
            elif len(run) < min_slot_length:
                raise PreFlightError(
                    "ILLEGAL_STUB",
                    f"Down stub of length {len(run)} at ({start_r}, {c}) is shorter than min_slot_length={min_slot_length}.",
                    bottlenecks=[f"({start_r},{c})"],
                    suggestions=["Adjust '#' placement or lower min_slot_length."],
                )
            if len(run) >= min_slot_length:
                down_runs[(start_r, c)] = run
                down_cells.update(run)

    if require_all_checked:
        whites = {(r, c) for r in range(h) for c in range(w) if norm_rows[r][c] != "#"}
        unchecked = whites - (across_cells & down_cells)
        if unchecked:
            sample = sorted(unchecked)[:5]
            raise PreFlightError(
                "UNCHECKED_CELLS",
                f"Grid has {len(unchecked)} unchecked white cell(s): {sample}.",
                bottlenecks=[f"({r},{c})" for r, c in sample],
                suggestions=["Ensure every white cell belongs to both an Across and a Down slot."],
            )

    # Standard crossword numbering: top-to-bottom, left-to-right
    slots: list[Slot] = []
    clue_num = 1
    for r in range(h):
        for c in range(w):
            starts_a = (r, c) in across_runs
            starts_d = (r, c) in down_runs
            if not (starts_a or starts_d):
                continue
            if starts_a:
                run = across_runs[(r, c)]
                slots.append(
                    Slot(
                        slot_id=f"{clue_num}A",
                        number=clue_num,
                        direction="A",
                        row=r,
                        col=c,
                        length=len(run),
                        cells=tuple(run),
                    )
                )
            if starts_d:
                run = down_runs[(r, c)]
                slots.append(
                    Slot(
                        slot_id=f"{clue_num}D",
                        number=clue_num,
                        direction="D",
                        row=r,
                        col=c,
                        length=len(run),
                        cells=tuple(run),
                    )
                )
            clue_num += 1

    slots_by_id = {s.slot_id: s for s in slots}

    # Build crossing map
    cell_membership: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for slot in slots:
        for pos, cell in enumerate(slot.cells):
            cell_membership.setdefault(cell, []).append((slot.slot_id, pos))

    crossings_mut: dict[str, list[Crossing]] = {s.slot_id: [] for s in slots}
    for members in cell_membership.values():
        if len(members) == 2:
            (sid1, p1), (sid2, p2) = members
            crossings_mut[sid1].append(Crossing(my_pos=p1, other_slot_id=sid2, other_pos=p2))
            crossings_mut[sid2].append(Crossing(my_pos=p2, other_slot_id=sid1, other_pos=p1))

    crossings = {sid: tuple(clist) for sid, clist in crossings_mut.items()}

    return GridSpec(
        rows=norm_rows,
        height=h,
        width=w,
        min_slot_length=min_slot_length,
        require_all_checked=require_all_checked,
        slots=tuple(slots),
        slots_by_id=slots_by_id,
        crossings=crossings,
    )


def _allowed_letter_mask(
    domain: int,
    pos_masks: tuple[int, ...],
) -> int:
    """Return a 26-bit mask of letters A-Z that appear at this position in `domain`."""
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
    """Keep only words in `domain` whose letter at this position is in `allowed_letters_26`."""
    union_mask = 0
    m = allowed_letters_26
    while m:
        lsb = m & -m
        ch_idx = lsb.bit_length() - 1
        union_mask |= pos_masks[ch_idx]
        m ^= lsb
    return domain & union_mask


def run_preflight(
    grid: GridSpec,
    word_index: WordIndex,
    *,
    theme_seeds: Sequence[Mapping[str, Any]] = (),
) -> GridSpec:
    """Run < 1 ms pre-flight feasibility checks: length coverage, seed conflicts, and initial AC-3."""
    t0 = time.perf_counter()

    # 1. Length coverage check
    length_counts = Counter(s.length for s in grid.slots)
    for length, needed in sorted(length_counts.items()):
        available = word_index.count(length)
        if available < needed:
            affected = [s.slot_id for s in grid.slots if s.length == length]
            raise PreFlightError(
                "INSUFFICIENT_LENGTH_COVERAGE",
                f"Grid requires {needed} slot(s) of length {length}, but filtered dictionary has only {available}.",
                bottlenecks=affected[:5],
                suggestions=[
                    f"Lower min_word_score or expand allowed_tags to increase length-{length} vocabulary.",
                    f"Add '#' blocks to break length-{length} slots.",
                ],
            )

    # 2. Seed conflict check & cell-level letter consistency
    pinned_seeds: dict[str, str] = {}
    used_seed_entries: dict[str, str] = {}
    fixed_cells: dict[tuple[int, int], str] = {}

    # Record any pre-filled A-Z letters from the mask
    for r, row in enumerate(grid.rows):
        for c, ch in enumerate(row):
            if "A" <= ch <= "Z":
                fixed_cells[(r, c)] = ch

    for seed in theme_seeds:
        slot_id = str(seed.get("slot_id", "")).upper()
        entry = normalize_entry(str(seed.get("entry", "")))
        if slot_id not in grid.slots_by_id:
            raise PreFlightError(
                "INVALID_SEED_SLOT",
                f"Seed slot_id {slot_id!r} does not exist in grid.",
                bottlenecks=[slot_id],
                suggestions=["Check numbered slot IDs in the parsed grid."],
            )
        slot = grid.slots_by_id[slot_id]
        if len(entry) != slot.length:
            raise PreFlightError(
                "SEED_LENGTH_MISMATCH",
                f"Seed {entry!r} (len {len(entry)}) does not fit slot {slot_id} (len {slot.length}).",
                bottlenecks=[slot_id],
                suggestions=[f"Choose a length-{slot.length} entry for {slot_id}."],
            )
        if slot_id in pinned_seeds:
            raise PreFlightError(
                "DUPLICATE_SEED_SLOT",
                f"Multiple seeds assigned to slot {slot_id}.",
                bottlenecks=[slot_id],
            )
        if entry in used_seed_entries:
            raise PreFlightError(
                "DUPLICATE_SEED_ENTRY",
                f"Seed entry {entry!r} is pinned to both {used_seed_entries[entry]} and {slot_id}.",
                bottlenecks=[used_seed_entries[entry], slot_id],
            )
        if not word_index.contains(entry):
            raise PreFlightError(
                "SEED_NOT_IN_DICTIONARY",
                f"Seed {entry!r} for slot {slot_id} is not present in the filtered WordIndex (possibly excluded by tags).",
                bottlenecks=[slot_id],
                suggestions=["Ensure theme_seeds are passed to load_dictionary() and not blocked by exclude_tags."],
            )
        # Check cell-level intersections against pre-filled letters & other seeds
        for pos, cell in enumerate(slot.cells):
            ch = entry[pos]
            prev = fixed_cells.get(cell)
            if prev is not None and prev != ch:
                raise PreFlightError(
                    "SEED_CROSSING_CONFLICT",
                    f"Seed {entry!r} at {slot_id} puts {ch!r} at {cell}, conflicting with {prev!r}.",
                    bottlenecks=[slot_id],
                    suggestions=["Resolve the conflicting crossing letter between pinned seeds."],
                )
            fixed_cells[cell] = ch

        pinned_seeds[slot_id] = entry
        used_seed_entries[entry] = slot_id

    # 3. Build initial domains (applying pre-filled letters, pinned seeds, and duplicate-seed exclusion)
    domains: dict[str, int] = {}
    pinned_bits_by_length: dict[int, int] = {}
    for slot_id, entry in pinned_seeds.items():
        idx = word_index.get_index(entry)
        assert idx is not None
        pinned_bits_by_length[len(entry)] = pinned_bits_by_length.get(len(entry), 0) | (1 << idx)

    for slot in grid.slots:
        if slot.slot_id in pinned_seeds:
            idx = word_index.get_index(pinned_seeds[slot.slot_id])
            assert idx is not None
            domains[slot.slot_id] = 1 << idx
            continue

        dom = word_index.all_mask[slot.length]
        # Exclude any word already pinned to another slot of the same length
        pinned_same_len = pinned_bits_by_length.get(slot.length, 0)
        if pinned_same_len:
            dom &= ~pinned_same_len

        pos_masks = word_index.pos_letter_mask[slot.length]
        for pos, cell in enumerate(slot.cells):
            ch = fixed_cells.get(cell)
            if ch is not None:
                dom &= pos_masks[pos][ord(ch) - _ORD_A]
                if not dom:
                    raise PreFlightError(
                        "PREFLIGHT_EMPTY_DOMAIN",
                        f"Slot {slot.slot_id} has zero candidates after applying fixed letters/seeds.",
                        bottlenecks=[slot.slot_id],
                        suggestions=["Relax pinned seeds or expand the dictionary."],
                    )
        domains[slot.slot_id] = dom

    # 4. Initial AC-3 propagation pass
    queue: deque[str] = deque(s.slot_id for s in grid.slots)
    in_queue: set[str] = set(queue)

    while queue:
        sid = queue.popleft()
        in_queue.discard(sid)
        slot = grid.slots_by_id[sid]
        dom = domains[sid]
        pos_masks_a = word_index.pos_letter_mask[slot.length]

        for cr in grid.crossings[sid]:
            other_id = cr.other_slot_id
            other_slot = grid.slots_by_id[other_id]
            other_dom = domains[other_id]

            allowed_26 = _allowed_letter_mask(dom, pos_masks_a[cr.my_pos])
            if allowed_26 == 0:
                raise PreFlightError(
                    "PREFLIGHT_AC3_WIPEOUT",
                    f"Initial AC-3 emptied domain for slot {sid} at crossing with {other_id}.",
                    bottlenecks=[sid, other_id],
                    suggestions=["Relax pinned seeds, lower min_word_score, or adjust mask."],
                )

            new_other_dom = _filter_domain_by_letters(
                other_dom,
                word_index.pos_letter_mask[other_slot.length][cr.other_pos],
                allowed_26,
            )
            if new_other_dom == 0:
                raise PreFlightError(
                    "PREFLIGHT_AC3_WIPEOUT",
                    f"Initial AC-3 emptied domain for slot {other_id} (crossing {sid}).",
                    bottlenecks=[other_id, sid],
                    suggestions=["Relax pinned seeds, lower min_word_score, or adjust mask."],
                )
            if new_other_dom != other_dom:
                domains[other_id] = new_other_dom
                if other_id not in in_queue:
                    queue.append(other_id)
                    in_queue.add(other_id)

    preflight_ms = (time.perf_counter() - t0) * 1000.0
    return GridSpec(
        rows=grid.rows,
        height=grid.height,
        width=grid.width,
        min_slot_length=grid.min_slot_length,
        require_all_checked=grid.require_all_checked,
        slots=grid.slots,
        slots_by_id=grid.slots_by_id,
        crossings=grid.crossings,
        pinned_seeds=pinned_seeds,
        initial_domains=domains,
        preflight_ms=preflight_ms,
    )


def generate_symmetric_mask(
    size: int = 11,
    *,
    target_white_pct: float = 0.78,
    min_slot_length: int = 3,
    require_all_checked: bool = True,
    min_long_slots: int = 0,
    long_slot_threshold: int = 8,
    seed: int = 42,
    max_restarts: int = 50,
) -> tuple[str, ...]:
    """Generate a valid 180-degree rotationally symmetric crossword mask.

    Guarantees rectangular shape, 180-degree symmetry, single connected white component,
    zero stubs shorter than `min_slot_length`, and (when `require_all_checked=True`)
    no unchecked white cells.
    """
    import random

    if size < min_slot_length:
        raise ValueError(f"size={size} must be >= min_slot_length={min_slot_length}")

    rng = random.Random(seed)
    total_cells = size * size
    target_blacks = max(0, int(round(total_cells * (1.0 - target_white_pct))))

    # Candidate pairs in the upper-left half (including center if odd)
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    seen_cells: set[tuple[int, int]] = set()
    for r in range(size):
        for c in range(size):
            if (r, c) in seen_cells:
                continue
            sym = (size - 1 - r, size - 1 - c)
            seen_cells.add((r, c))
            seen_cells.add(sym)
            pairs.append(((r, c), sym))

    def _is_valid(board: list[list[str]]) -> GridSpec | None:
        rows = ["".join(r) for r in board]
        try:
            return parse_and_validate_grid(
                rows,
                min_slot_length=min_slot_length,
                require_all_checked=require_all_checked,
            )
        except PreFlightError:
            return None

    for _ in range(max_restarts):
        board = [["."] * size for _ in range(size)]
        blacks = 0
        shuffled = list(pairs)
        rng.shuffle(shuffled)

        for (r1, c1), (r2, c2) in shuffled:
            if blacks >= target_blacks:
                break
            delta = 1 if (r1, c1) == (r2, c2) else 2
            if blacks + delta > target_blacks + 1:
                continue

            board[r1][c1] = "#"
            board[r2][c2] = "#"
            spec = _is_valid(board)
            if spec is not None:
                if min_long_slots > 0:
                    long_cnt = sum(1 for s in spec.slots if s.length >= long_slot_threshold)
                    if long_cnt < min_long_slots:
                        board[r1][c1] = "."
                        board[r2][c2] = "."
                        continue
                blacks += delta
            else:
                board[r1][c1] = "."
                board[r2][c2] = "."

        spec = _is_valid(board)
        if spec is not None:
            if min_long_slots == 0 or sum(1 for s in spec.slots if s.length >= long_slot_threshold) >= min_long_slots:
                return spec.rows

    # Fallback: all-open grid (always valid when size >= min_slot_length)
    return tuple("." * size for _ in range(size))

