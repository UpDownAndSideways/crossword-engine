"""Dictionary loader, tag/score filtering, theme merger, and bitset WordIndex (Phase 1)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

VALID_TAGS = frozenset({"word", "acronym", "contraction", "multiword", "abbr", "proper", "theme"})
_NON_ALPHA_RE = re.compile(r"[^A-Za-z]+")
_ORD_A = ord("A")


def normalize_entry(raw: str) -> str:
    """Normalize a raw word/phrase to uppercase A-Z (stripping spaces, hyphens, apostrophes, etc.)."""
    return _NON_ALPHA_RE.sub("", raw).upper()


@dataclass(frozen=True, slots=True)
class WordEntry:
    """Immutable normalized dictionary entry."""

    entry: str
    display: str
    score: int
    tags: frozenset[str]
    stem: str
    theme_boost: int = 0

    @property
    def is_theme(self) -> bool:
        return "theme" in self.tags or self.theme_boost > 0


class WordIndex:
    """Immutable length-grouped bitset index over filtered WordEntry objects.

    For each word length L:
      - entries_by_length[L]: tuple of WordEntry indexed 0..N-1
      - entry_to_idx[L]: dict mapping entry string -> int bit index
      - all_mask[L]: int bitmask with bits 0..N-1 set
      - pos_letter_mask[L][pos][char_idx]: int bitmask of entries having chr(65 + char_idx) at pos
    """

    __slots__ = (
        "entries_by_length",
        "entry_to_idx",
        "all_mask",
        "pos_letter_mask",
        "build_ms",
        "total_entries",
    )

    def __init__(
        self,
        entries_by_length: dict[int, tuple[WordEntry, ...]],
        entry_to_idx: dict[int, dict[str, int]],
        all_mask: dict[int, int],
        pos_letter_mask: dict[int, tuple[tuple[int, ...], ...]],
        build_ms: float,
    ) -> None:
        self.entries_by_length = entries_by_length
        self.entry_to_idx = entry_to_idx
        self.all_mask = all_mask
        self.pos_letter_mask = pos_letter_mask
        self.build_ms = build_ms
        self.total_entries = sum(len(v) for v in entries_by_length.values())

    @classmethod
    def from_entries(cls, entries: Iterable[WordEntry]) -> WordIndex:
        """Build bitset indices from an iterable of WordEntry objects."""
        t0 = time.perf_counter()

        grouped: dict[int, list[WordEntry]] = {}
        for item in entries:
            grouped.setdefault(len(item.entry), []).append(item)

        entries_by_length: dict[int, tuple[WordEntry, ...]] = {}
        entry_to_idx: dict[int, dict[str, int]] = {}
        all_mask: dict[int, int] = {}
        pos_letter_mask: dict[int, tuple[tuple[int, ...], ...]] = {}

        for length, group in grouped.items():
            # Deterministic ordering: highest score first, then alphabetical
            group.sort(key=lambda e: (-e.score, e.entry))
            tup = tuple(group)
            n = len(tup)
            entries_by_length[length] = tup
            entry_to_idx[length] = {e.entry: i for i, e in enumerate(tup)}
            all_mask[length] = (1 << n) - 1

            # Build pos_letter_mask[pos][0..25] using bit-shifts
            tables = [[0] * 26 for _ in range(length)]
            bit = 1
            for e in tup:
                word = e.entry
                for pos in range(length):
                    tables[pos][ord(word[pos]) - _ORD_A] |= bit
                bit <<= 1
            pos_letter_mask[length] = tuple(tuple(row) for row in tables)

        build_ms = (time.perf_counter() - t0) * 1000.0
        return cls(
            entries_by_length=entries_by_length,
            entry_to_idx=entry_to_idx,
            all_mask=all_mask,
            pos_letter_mask=pos_letter_mask,
            build_ms=build_ms,
        )

    def count(self, length: int) -> int:
        """Return number of indexed entries of the given length."""
        return len(self.entries_by_length.get(length, ()))

    def get_index(self, entry: str) -> int | None:
        """Return bit index of an exact normalized entry, or None if absent."""
        norm = normalize_entry(entry)
        return self.entry_to_idx.get(len(norm), {}).get(norm)

    def contains(self, entry: str) -> bool:
        return self.get_index(entry) is not None

    def match_pattern_mask(self, pattern: str) -> int:
        """Return bitmask of all entries matching pattern (e.g. '_A__E' or '.A..E')."""
        length = len(pattern)
        mask = self.all_mask.get(length, 0)
        if not mask:
            return 0
        pos_masks = self.pos_letter_mask[length]
        for pos, ch in enumerate(pattern):
            if ch != "_" and ch != ".":
                code = ord(ch.upper()) - _ORD_A
                if not (0 <= code < 26):
                    return 0
                mask &= pos_masks[pos][code]
                if not mask:
                    return 0
        return mask

    def match_pattern(self, pattern: str) -> list[WordEntry]:
        """Return all WordEntry objects matching pattern via bitset intersection."""
        length = len(pattern)
        mask = self.match_pattern_mask(pattern)
        if not mask:
            return []
        return self.decode_mask(length, mask)

    def decode_mask(self, length: int, mask: int) -> list[WordEntry]:
        """Convert a bitmask for a given length into its list of WordEntry objects."""
        entries = self.entries_by_length.get(length)
        if not entries or not mask:
            return []
        result: list[WordEntry] = []
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            result.append(entries[idx])
            m ^= lsb
        return result


def load_dictionary(
    base_path: str | Path | None = None,
    *,
    raw_entries: Sequence[Mapping[str, Any]] | None = None,
    min_word_score: int = 50,
    allowed_tags: Iterable[str] = ("word", "acronym", "theme"),
    exclude_tags: Iterable[str] = ("contraction", "multiword"),
    theme_seeds: Sequence[Mapping[str, Any]] = (),
    theme_bonus_words: Sequence[Mapping[str, Any]] = (),
) -> WordIndex:
    """Load, merge theme layers, filter by score/tags, and build an immutable WordIndex.

    Never mutates the base dictionary file on disk.
    """
    if raw_entries is None:
        if base_path is None:
            raise ValueError("Either base_path or raw_entries must be provided")
        data = json.loads(Path(base_path).read_text(encoding="utf-8"))
    else:
        data = raw_entries

    allowed_set = frozenset(allowed_tags)
    exclude_set = frozenset(exclude_tags)

    # 1. Load base entries into a mutable working map (entry -> dict)
    merged: dict[str, dict[str, Any]] = {}
    for item in data:
        norm = normalize_entry(str(item.get("entry", "")))
        if not norm:
            continue
        score = int(item.get("score", 50))
        tags = set(item.get("tags") or ("word",))
        display = str(item.get("display") or norm)
        stem = str(item.get("stem") or norm.lower())
        existing = merged.get(norm)
        if existing is None or score > existing["score"]:
            merged[norm] = {
                "entry": norm,
                "display": display,
                "score": score,
                "tags": tags,
                "stem": stem,
                "theme_boost": 0,
            }

    # 2. Merge theme bonus words (non-mutating overlay)
    for bonus in theme_bonus_words:
        norm = normalize_entry(str(bonus.get("entry", "")))
        if not norm:
            continue
        boost = int(bonus.get("score_boost", 0))
        extra_tags = set(bonus.get("tags") or ("theme",))
        extra_tags.add("theme")
        display = str(bonus.get("display") or norm)
        stem = str(bonus.get("stem") or norm.lower())
        if norm in merged:
            rec = merged[norm]
            rec["score"] = rec["score"] + boost
            rec["theme_boost"] = rec["theme_boost"] + boost
            rec["tags"].update(extra_tags)
            if bonus.get("display"):
                rec["display"] = display
        else:
            merged[norm] = {
                "entry": norm,
                "display": display,
                "score": min_word_score + boost,
                "tags": extra_tags,
                "stem": stem,
                "theme_boost": boost,
            }

    # 3. Merge theme seeds (inject if missing, tag as "theme")
    for seed in theme_seeds:
        norm = normalize_entry(str(seed.get("entry", "")))
        if not norm:
            continue
        display = str(seed.get("display") or norm)
        stem = str(seed.get("stem") or norm.lower())
        if norm in merged:
            rec = merged[norm]
            rec["tags"].add("theme")
            if seed.get("display"):
                rec["display"] = display
        else:
            merged[norm] = {
                "entry": norm,
                "display": display,
                "score": max(75, min_word_score),
                "tags": {"theme"},
                "stem": stem,
                "theme_boost": 0,
            }

    # 4. Filter by min_word_score, allowed_tags, and exclude_tags (exclude_tags takes precedence)
    filtered: list[WordEntry] = []
    for rec in merged.values():
        if rec["score"] < min_word_score:
            continue
        tags_frozen = frozenset(rec["tags"])
        if tags_frozen & exclude_set:
            continue
        if allowed_set and not (tags_frozen & allowed_set):
            continue
        filtered.append(
            WordEntry(
                entry=rec["entry"],
                display=rec["display"],
                score=rec["score"],
                tags=tags_frozen,
                stem=rec["stem"],
                theme_boost=rec["theme_boost"],
            )
        )

    return WordIndex.from_entries(filtered)
