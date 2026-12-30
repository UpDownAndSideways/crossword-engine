"""Phase 1 verification tests: dictionary loader, tag/score filtering, theme merger, and bitset WordIndex."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from engine.dictionary import WordEntry, WordIndex, load_dictionary, normalize_entry

ROOT = Path(__file__).resolve().parent.parent
MINI_DICT_PATH = ROOT / "tests" / "fixtures" / "mini_dict.json"


def test_normalize_entry() -> None:
    assert normalize_entry("Isn't") == "ISNT"
    assert normalize_entry("go-time!") == "GOTIME"
    assert normalize_entry("  Star  Wars ") == "STARWARS"
    assert normalize_entry("123---") == ""


def test_exclude_tags_precedence_removes_all_contractions() -> None:
    idx = load_dictionary(
        MINI_DICT_PATH,
        min_word_score=0,
        allowed_tags=("word", "acronym", "contraction", "multiword", "abbr", "proper", "theme"),
        exclude_tags=("contraction",),
    )
    all_entries = [e for group in idx.entries_by_length.values() for e in group]
    assert len(all_entries) > 0
    # Zero contractions remain, even entries tagged both ["contraction", "word"] like CANT
    assert all("contraction" not in e.tags for e in all_entries)
    assert not idx.contains("CANT")
    assert not idx.contains("ISNT")


def test_min_word_score_filter() -> None:
    idx = load_dictionary(
        MINI_DICT_PATH,
        min_word_score=80,
        allowed_tags=("word", "acronym", "theme"),
        exclude_tags=("contraction", "multiword"),
    )
    all_entries = [e for group in idx.entries_by_length.values() for e in group]
    assert len(all_entries) > 0
    assert all(e.score >= 80 for e in all_entries)


def test_bitset_pattern_lookup_matches_bruteforce_on_100_random_patterns() -> None:
    idx = load_dictionary(
        MINI_DICT_PATH,
        min_word_score=0,
        allowed_tags=("word", "acronym", "contraction", "multiword", "abbr", "proper", "theme"),
        exclude_tags=(),
    )
    rng = random.Random(2026)

    # First check explicit _A__E pattern
    explicit_bitset = {e.entry for e in idx.match_pattern("_A__E")}
    explicit_brute = {
        e.entry
        for e in idx.entries_by_length[5]
        if e.entry[1] == "A" and e.entry[4] == "E"
    }
    assert explicit_bitset == explicit_brute

    # 100 random patterns derived from real words + random wildcards
    lengths = sorted(idx.entries_by_length.keys())
    for _ in range(100):
        length = rng.choice(lengths)
        sample_word = rng.choice(idx.entries_by_length[length]).entry
        num_fixed = rng.randint(0, min(3, length))
        fixed_positions = set(rng.sample(range(length), num_fixed))
        pattern = "".join(
            sample_word[i] if i in fixed_positions else "_"
            for i in range(length)
        )

        bitset_matches = {e.entry for e in idx.match_pattern(pattern)}
        brute_matches = {
            e.entry
            for e in idx.entries_by_length[length]
            if all(pattern[i] == "_" or e.entry[i] == pattern[i] for i in range(length))
        }
        assert bitset_matches == brute_matches, f"Mismatch for pattern {pattern}"


def test_theme_bonus_and_seed_merging_without_mutating_base_file() -> None:
    before_hash = hashlib.sha256(MINI_DICT_PATH.read_bytes()).hexdigest()

    base_idx = load_dictionary(
        MINI_DICT_PATH,
        min_word_score=50,
        allowed_tags=("word", "acronym", "theme"),
        exclude_tags=("contraction", "multiword"),
    )
    base_comet = base_idx.entries_by_length[5][base_idx.get_index("COMET")]

    themed_idx = load_dictionary(
        MINI_DICT_PATH,
        min_word_score=50,
        allowed_tags=("word", "acronym", "theme"),
        exclude_tags=("contraction", "multiword"),
        theme_seeds=[
            {"slot_id": "1A", "entry": "STARFORGE", "display": "STAR FORGE", "required": True}
        ],
        theme_bonus_words=[
            {"entry": "COMET", "display": "COMET", "score_boost": 30, "tags": ["theme"]},
            {"entry": "HYPERNOVA", "display": "HYPERNOVA", "score_boost": 40, "tags": ["theme"]},
        ],
    )

    after_hash = hashlib.sha256(MINI_DICT_PATH.read_bytes()).hexdigest()
    assert before_hash == after_hash, "Base dictionary file was mutated!"

    # Existing word COMET receives exact +30 score boost and "theme" tag
    comet_i = themed_idx.get_index("COMET")
    assert comet_i is not None
    themed_comet = themed_idx.entries_by_length[5][comet_i]
    assert themed_comet.score == base_comet.score + 30
    assert themed_comet.theme_boost == 30
    assert "theme" in themed_comet.tags

    # New bonus word HYPERNOVA is injected with min_word_score + score_boost
    hyper_i = themed_idx.get_index("HYPERNOVA")
    assert hyper_i is not None
    hyper = themed_idx.entries_by_length[9][hyper_i]
    assert hyper.score == 50 + 40
    assert "theme" in hyper.tags

    # New seed STARFORGE (absent from base dict) is injected with "theme" tag
    seed_i = themed_idx.get_index("STARFORGE")
    assert seed_i is not None
    seed_entry = themed_idx.entries_by_length[9][seed_i]
    assert seed_entry.display == "STAR FORGE"
    assert "theme" in seed_entry.tags


def test_50k_wordlist_index_build_under_500ms() -> None:
    rng = random.Random(7)
    alphabet = "ETAOINSHRDLCUMWFGYPBVKJXQZ"
    entries = [
        WordEntry(
            entry="".join(rng.choices(alphabet, k=rng.randint(3, 12))),
            display="",
            score=rng.randint(50, 100),
            tags=frozenset({"word"}),
            stem="",
        )
        for _ in range(50_000)
    ]
    # Deduplicate by entry string
    dedup = list({e.entry: e for e in entries}.values())
    idx = WordIndex.from_entries(dedup)
    print(f"50k WordIndex build_ms={idx.build_ms:.1f}ms (unique={idx.total_entries})")
    assert idx.total_entries >= 45_000
    assert idx.build_ms < 500.0, f"Index build too slow: {idx.build_ms:.1f}ms"
