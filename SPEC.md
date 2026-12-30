# Crossword Engine Specification & Phased Implementation Plan

**Purpose:** Engineering blueprint for an AI coding agent to build, test, and verify a thorough, deterministic crossword generator modeled after a chess engine (anytime search, selectable effort budgets, multi-objective `GridEval`, and Multi-PV top-K output), wrapped by a thin agent skill for theme curation and clue writing.

---

## 1. Architecture Overview

Separate **exact constraint solving** from **creative curation**:

| Layer | Responsibility | Output |
| --- | --- | --- |
| **Dictionary & Indexer (`dictionary.py`)** | Load, normalize, filter by tags/score, merge layered theme seeds & bonus words, and build bitset indices (`length → position → letter`). | In-memory immutable `WordIndex` |
| **Grid & Pre-Flight (`grid.py`)** | Parse or generate symmetric `#`/`.` masks, extract Across/Down slots, validate connectivity, checking, and slot lengths, pin theme seeds, and run fast infeasibility checks. | Validated `GridSpec` or structured error |
| **CSP / WFC Solver (`solver.py`)** | MRV slot selection, full AC-3 constraint propagation (including length-level duplicate-entry exclusion), fast LCV + seeded candidate ordering, backtrack/timeout caps, and bottleneck diagnostics. | Complete filled grid or `FailureReport` |
| **Evaluator & Runner (`engine.py`)** | Anytime multi-seed loop with chess-style effort presets (`bullet`, `rapid`, `classical`, `deep`), `GridEval` scoring, Multi-PV top-K pool, live progress logging, graceful `SIGINT` atomic save-best-so-far, deterministic single-seed replay, and optional auto-relaxation ladder. | Ranked `EngineResult` JSON (`top_k` puzzles) |
| **Agent Skill (`SKILL.md`)** | Translate natural-language user requests into config JSON + theme seeds/bonus list, invoke CLI, write clues strictly for verified entries, and export `MASTER_GRID` + `CLASSIC_CLUES`. | Finished playable puzzle (HTML/MD/JSON) |

---

## 2. Data Contracts (JSON Schemas)

### 2.1 Tagged Dictionary Entry (`dictionary.json`)

Every entry is normalized to uppercase `A-Z` with spaces, hyphens, and apostrophes stripped. Original formatting stays in `display`.

```json
[
  { "entry": "STAR",   "display": "STAR",    "score": 85, "tags": ["word"], "stem": "star" },
  { "entry": "NASA",   "display": "NASA",    "score": 80, "tags": ["acronym"], "stem": "nasa" },
  { "entry": "ISNT",   "display": "ISN'T",   "score": 65, "tags": ["contraction"], "stem": "isnt" },
  { "entry": "GOTIME", "display": "GO TIME", "score": 70, "tags": ["multiword"], "stem": "go time" }
]
```

- `score`: integer `0–100` (higher = cleaner, more common, better clueability).
- `tags`: non-empty subset of `word`, `acronym`, `contraction`, `multiword`, `abbr`, `proper`, `theme`.
- `stem`: optional root key used for soft duplicate-stem penalties (e.g., `STAR` + `STARS` or `RUN` + `RERUN`). Exact `stem` equality is used in v1; morphological/component-word overlap (e.g., `GO TIME` vs `TIME`) is out of scope for v1.

**Tag Filtering Semantics:**
An entry is included iff:
1. `entry.score >= min_word_score` (after applying any `theme.bonus_words` `score_boost`, capped at `100` or kept as boosted for ranking),
2. `bool(set(entry.tags) & set(allowed_tags))` (at least one allowed tag), and
3. `not (set(entry.tags) & set(exclude_tags))` (`exclude_tags` always takes precedence).

**Theme Merging:**
`theme.seeds` and `theme.bonus_words` are merged into the active in-memory `WordIndex` before pre-flight checks (without mutating the base dictionary file). If a seed or bonus word is absent from the base dictionary, it is injected with tag `"theme"` (and a default base score of `75` for seeds, or `min_word_score + score_boost` for bonus words).

### 2.2 Mask File Format (`.txt`)

- Plain UTF-8 text, one row per line.
- Blank lines and leading/trailing whitespace are stripped before parsing.
- Valid characters: `#` (black square), `.` (empty white square), `A-Z` (pre-filled white square, case-insensitive on input and normalized to uppercase).
- All non-empty rows must have identical length.

### 2.3 Run Configuration (`config.json`)

```json
{
  "grid": {
    "mode": "mask",
    "mask_path": "masks/11x11_dense_a.txt",
    "size": 11,
    "symmetry": "rotational_180",
    "target_white_pct": 0.76,
    "min_slot_length": 3,
    "require_all_checked": true,
    "min_long_slots": 4,
    "long_slot_threshold": 8
  },
  "dictionary": {
    "base_path": "data/english_core.json",
    "min_word_score": 50,
    "allowed_tags": ["word", "acronym", "theme"],
    "exclude_tags": ["contraction", "multiword"]
  },
  "theme": {
    "seeds": [
      { "slot_id": "1A", "entry": "ASTEROID", "display": "ASTEROID", "required": true }
    ],
    "bonus_words": [
      { "entry": "QUASAR", "display": "QUASAR", "score_boost": 40, "tags": ["theme"] },
      { "entry": "COMET",  "display": "COMET",  "score_boost": 30, "tags": ["theme"] }
    ]
  },
  "eval_weights": {
    "mean_word_score": 1.0,
    "min_word_score": 1.5,
    "theme_bonus_hit": 2.0,
    "letter_variety": 0.4,
    "acronym_penalty": 6.0,
    "contraction_penalty": 8.0,
    "multiword_penalty": 5.0,
    "duplicate_stem_penalty": 25.0
  },
  "search": {
    "preset": "rapid",
    "base_seed": 42,
    "time_budget_sec": 15.0,
    "max_attempts": 50,
    "max_backtracks_per_seed": 10000,
    "multi_pv": 5,
    "auto_relax": false
  }
}
```

- `theme.seeds[].required`: optional boolean (default `true`). Only seeds with `"required": false` may be dropped during Auto-Relax Level 4.
- `grid.require_all_checked`: optional boolean (default `true`). When `true`, every white cell must belong to both an Across slot and a Down slot (standard American crossword rule; no unchecked squares).

### 2.4 Effort Presets

| Preset | `time_budget_sec` | `max_attempts` | `max_backtracks_per_seed` | `multi_pv` | Use Case |
| --- | --- | --- | --- | --- | --- |
| `bullet` | 2.0 | 10 | 3,000 | 3 | Quick smoke test of mask or theme seeds |
| `rapid` | 15.0 | 50 | 10,000 | 5 | Everyday high-quality puzzle |
| `classical` | 60.0 | 250 | 25,000 | 5 | Dense grid, strict tags, strong theme |
| `deep` | 300.0 | 1,000 | 50,000 | 10 | Flagship puzzle; always keeps `best_so_far` |

Explicit config fields override preset defaults.

### 2.5 Engine Output (`result.json`)

Top-level schema:

```json
{
  "status": "ok",
  "relax_level": 0,
  "relaxations_applied": [],
  "elapsed_sec": 4.12,
  "attempts": 18,
  "solutions": [
    {
      "seed": 42,
      "relax_level": 0,
      "master_grid": ["..."],
      "entries": [
        { "slot_id": "1A", "direction": "A", "row": 0, "col": 0, "length": 8, "entry": "ASTEROID", "display": "ASTEROID", "score": 85, "tags": ["theme"] }
      ],
      "eval": {
        "total": 142.5,
        "mean_word_score": 76.2,
        "min_word_score": 55,
        "theme_hits": 4,
        "letter_variety": 69.2,
        "tag_counts": { "word": 30, "theme": 4, "acronym": 1 },
        "duplicate_stems": 0
      },
      "stats": { "backtracks": 112, "nodes_visited": 184, "solve_ms": 38.4 }
    }
  ],
  "bottlenecks": [],
  "suggestions": []
}
```

- `solutions` is sorted descending by `eval.total`.
- If zero valid grids are found before budget expiry (or pre-flight fails), `status` is `"failed"`, `solutions` is `[]`, `bottlenecks` contains the top 5 slots ranked by how often AC-3 emptied their domain (or pre-flight failure slots), and `suggestions` contains actionable human-readable hints.

---

## 3. Core Algorithm Specification

### 3.1 Bitset Indexing

For each word length `L`, store candidates as a compact array of entries indexed `0..N-1` plus a 2D bitset table `pos_letter_mask[pos][char_code]` (Python arbitrary-precision `int` bitmask or JS `Uint32Array`).

- Pattern matching for `_ A _ _ E` is bitwise AND across filled positions only: `mask = all_bits & pos_letter_mask[1]['A'] & pos_letter_mask[4]['E']`.
- Never scan the full wordlist with regexes inside the recursive search loop.

### 3.2 Pre-Flight Feasibility Checks (Target: `< 1 ms`)

Run before attempt 1; abort immediately on failure with a structured error:

1. **Grid integrity:** Rectangular dimensions, valid alphabet (`#`, `.`, or pre-filled `A-Z`), all white squares form a single connected component (BFS/DFS), zero runs shorter than `min_slot_length`, and (when `require_all_checked: true`) every white cell belongs to both an Across and a Down slot.
2. **Length coverage:** For every slot length `L` occurring `k` times in the grid, filtered dictionary count for length `L` must be `>= k`.
3. **Seed conflict check:** Pinned seeds fit their target slots, match at intersections, contain no duplicates, and don't violate `exclude_tags`.
4. **Initial AC-3 pass:** Compute allowed letter sets per cell (`Across ∩ Down`). If any slot or cell has zero remaining candidates, report it as mathematically impossible before backtracking starts.

### 3.3 Solver Loop (WFC / CSP Backtracking)

1. **Slot selection (MRV):** Pick the unfilled slot with the smallest domain size `> 0` (break ties by most unfilled crossing slots, then deterministic seeded shuffle).
2. **Candidate ordering (Fast LCV + seed):** To avoid `O(|candidates| × |crossings|)` bitset popcounts at every node, precompute per-cell letter frequencies (`26` counts per crossing cell from the crossing slot's current domain) or cap exact LCV evaluation to the top `M` candidates (e.g., `M = 64`) by `word_score + theme_bonus`. Score candidates by `word_score + theme_bonus + lcv_weight * sum(log(cross_letter_count))`, with seeded jitter among top ties so different seeds explore genuinely different grids.
3. **AC-3 propagation + duplicate-entry exclusion:**
   - When assigning word `w` (index `idx`, length `L`) to slot `S`, immediately clear bit `idx` from the domain of every other unfilled slot of length `L` (recording changes on the undo trail) so duplicate entries are pruned eagerly during search.
   - Maintain a queue of affected crossing slots. Intersect every crossing slot's domain with the required letter mask. Repeat until the queue is empty or any domain hits `0`.
4. **Conflict tracking:** Increment `fail_count[slot_id]` whenever AC-3 empties that slot's domain (used for failure diagnostics).
5. **Backtrack & caps:** Undo domain snapshots cleanly using a trail/undo stack. Stop the current seed if `backtracks > max_backtracks_per_seed` or global wall-clock budget is reached.

### 3.4 GridEval Formula

```text
total =
    w_mean * mean_word_score
  + w_min  * min_word_score
  + w_thm  * theme_bonus_hits
  + w_var  * letter_variety_score
  - w_acr  * acronym_count
  - w_con  * contraction_count
  - w_mul  * multiword_count
  - w_dup  * duplicate_stem_count
```

- `letter_variety_score`: percentage of unique letters in the grid scaled `0–100` (or Shannon entropy bonus), preventing repetitive `E/A/I/R/S/T`-only glue.
- `duplicate_stem_count`: soft evaluation penalty based on exact `stem` equality across placed entries.
- Deduplicate grids inside the Multi-PV pool by exact `master_grid` hash so the top-K list stays genuinely diverse.

### 3.5 Auto-Relaxation Ladder (When `auto_relax: true`)

If all attempts at the current level fail (with zero valid grids found), advance one step and reset the attempt counter:

1. Level 0: Exact user config.
2. Level 1: Lower `min_word_score` by 10 (floor `20`).
3. Level 2: Add `"acronym"` to `allowed_tags` (and remove from `exclude_tags` if present).
4. Level 3: Add `"contraction"` and `"multiword"` to `allowed_tags` (and remove from `exclude_tags` if present).
5. Level 4: Drop 1 optional theme seed (`required: false`) if any exist, or add 2 symmetric `#` blocks to break the top bottleneck slot.

Always record `relax_level` and human-readable `relaxations_applied` on the output.

### 3.6 Signal Handling & Deterministic Replay

- **Atomic `SIGINT` save:** The `SIGINT` handler only sets a `stop_requested = True` flag. The main loop checks the flag between attempts/backtracks, serializes `best_so_far` to `<out>.tmp`, and atomically swaps it into `<out>` via `os.replace()`.
- **Deterministic replay:** Support `--seed <N> --relax-level <R>` (disabling wall-clock timeout, relying solely on `max_backtracks_per_seed`) so any winning puzzle can be reproduced byte-for-byte regardless of CPU load.

---

## 4. Phased Implementation Plan & Verification Gates

Do **not** advance to Phase N+1 until all Phase N tests and sanity checks pass.

### Phase 0: Project Scaffold & Test Fixtures

**Build:**
- Directory layout: `engine/` (`__init__.py`, `dictionary.py`, `grid.py`, `solver.py`, `engine.py`, `cli.py`), `data/`, `masks/`, `scripts/`, `tests/`.
- Small curated fixture dictionary (`tests/fixtures/mini_dict.json`, ~300–500 entries covering lengths 3–11, all tag types, plus intentional duplicate stems).
- Proven test masks: `masks/5x5_open.txt`, `masks/7x7_sym.txt`, `masks/11x11_dense_a.txt` (~76–78% white, rotational 180° symmetry, all-checked, no 2-letter stubs).
- Optional wordlist converter stub (`scripts/build_dict.py`) to convert plain/scored wordlists into the `dictionary.json` schema for Phase 4+.

**Tests & Sanity Checks:**
- Fixture JSON validates against schema (zero empty entries, all normalized `A-Z`, scores in `0–100`, non-empty valid tags).
- Every test mask is rectangular, connected, all-checked, symmetric, and has zero stubs `< 3`.

### Phase 1: Dictionary Loader & Bitset Index

**Build (`engine/dictionary.py`):**
- Normalization helper, tag include/exclude filter (with `exclude_tags` precedence), `min_word_score` filter.
- Layered theme seed & bonus word merger (injects missing entries with `"theme"` tag and applies `score_boost` without mutating base dictionary file).
- `WordIndex` with length-grouped candidate arrays and `pos_letter_mask` bitsets.

**Tests & Sanity Checks:**
- `exclude_tags: ["contraction"]` removes 100% of contraction entries, even if also tagged `"word"`.
- Pattern lookup `_ A _ _ E` via bitset matches brute-force string scan on 100 random patterns (exact set equality).
- Theme bonus word with `"theme"` tag receives exact boosted score; base file remains unchanged.
- Index build time logged; `< 500 ms` on a 50k wordlist.

### Phase 2: Grid Parser, Validator & Pre-Flight Checks

**Build (`engine/grid.py`):**
- Parse `#`/`.`/`A-Z` mask into `Slot` objects with deterministic crossword numbering (`1A`, `1D`, etc.) matching standard top-to-bottom, left-to-right rules.
- Crossing map (`slot_id → list of (my_pos, other_slot_id, other_pos)`).
- Connectivity check, all-checked check, stub-length check, seed pinning, and initial AC-3 pre-flight check.

**Tests & Sanity Checks:**
- Known `5x5` mask yields exact expected cell numbers and slot counts.
- Disconnected mask (`#` wall splitting grid in two) is rejected with clear error.
- Mask containing a 2-letter stub with `min_slot_length: 3` or an unchecked cell (when `require_all_checked: true`) is rejected.
- Contradictory pinned seeds (mismatched crossing letter) fail pre-flight in `< 1 ms`.
- Empty length coverage (mask needs length-11 word, filtered dict has zero) fails pre-flight in `< 1 ms`.

### Phase 3: Core CSP / WFC Solver

**Build (`engine/solver.py`):**
- MRV slot selector, fast LCV + seeded candidate ordering, full AC-3 propagation with undo stack.
- Eager duplicate-entry ban within the same grid (clear placed word's bit from all other unfilled slots of the same length).
- `max_backtracks_per_seed` and `deadline` checks, plus `fail_count[slot_id]` bottleneck tracker.

**Tests & Sanity Checks:**
- Solves `5x5_open.txt` and `7x7_sym.txt` cleanly in `< 200 ms` with fixture dict.
- **Zero-gibberish invariant:** Independent verifier extracts *every* horizontal and vertical run of length `>= min_slot_length` directly from `master_grid` and confirms 100% exist in the filtered dictionary.
- **Determinism check:** Running the same `seed` twice produces byte-for-byte identical `master_grid`.
- **Termination check:** Deliberately impossible grid with tight cap exits cleanly within budget and returns populated `bottlenecks`.

### Phase 4: Anytime Multi-PV Engine, Eval & CLI

**Build (`engine/engine.py`, `engine/cli.py`):**
- Effort presets (`bullet`, `rapid`, `classical`, `deep`) and CLI flags (`--config`, `--preset`, `--out`, `--seed`, `--relax-level`).
- `GridEval` scorer with full breakdown (`mean`, `min`, `theme_hits`, `letter_variety`, `tag_counts`, `duplicate_stems`).
- Deduplicated Multi-PV top-K pool, live progress logging on stderr/stdout whenever a new best is found, and flag-based `SIGINT` handler with atomic `<out>.tmp` → `<out>` write.

**Tests & Sanity Checks:**
- Running `rapid` produces strictly `>=` best `eval.total` compared to a single seed in `bullet` (on a real 40k+ dictionary).
- `multi_pv: 5` returns at most 5 *distinct* grids sorted descending by `eval.total`.
- Sending `SIGINT` mid-run exits cleanly with valid JSON containing `best_so_far` (never a corrupt/truncated file).
- Duplicate-stem check correctly penalizes a grid containing both `STAR` and `STARS`.

### Phase 5: Mask Generator, Auto-Relax & Agent Skill

**Build:**
- Optional symmetric mask generator in `engine/grid.py` (`rotational_180`, target white %, `min_slot_length`, `min_long_slots` quota).
- Auto-relaxation ladder in `engine/engine.py` with `relax_level` tracking.
- Agent skill (`SKILL.md`) specifying:
  1. Parse user request (grid size, density, theme, tag tolerances, effort preset).
  2. Curate 2–4 theme seeds + 30–100 boosted bonus words into a temp config JSON.
  3. Run `python3 -m engine.cli --config <tmp> --out result.json`.
  4. Inspect top-K candidates; report `relax_level` and `eval` honestly (never claim strict pass if relaxed).
  5. Generate clues *only* for the exact verified `entries` list and export `MASTER_GRID` + `CLASSIC_CLUES`.

**Tests & Sanity Checks:**
- Mask generator produces 100 consecutive valid masks meeting symmetry, connectivity, all-checked, and minimum length rules.
- Auto-relax test: Impossible strict config (`min_word_score: 99`, `no acronyms`) cleanly advances relaxation levels and logs every relaxation applied.
- End-to-end smoke test: `config.json` → `solver` → `result.json` → independent full-grid verifier passes 100%.

---

## 5. Mandatory Post-Solve Sanity Invariants

Every exported puzzle must pass this standalone validator before any clues are written:

| Invariant | Verification Rule |
| --- | --- |
| **Grid shape** | All rows identical length; only `A-Z` and `#` characters. |
| **Across & Down validity** | Every maximal horizontal and vertical run of length `>= min_slot_length` exists in the allowed dictionary (including merged theme seeds/bonus words). |
| **No duplicate entries** | All placed words are unique (`len(entries) == len(set(entries))`). |
| **Connectivity** | All white cells reachable via orthogonal moves from the first white cell. |
| **No illegal stubs / unchecked cells** | Zero runs shorter than `min_slot_length`, and (when `require_all_checked: true`) every white cell is part of both an Across and a Down run. |
| **Theme honesty** | All pinned seeds appear verbatim at their target coordinates; `theme_hits` matches actual grid contents. |
| **Tag compliance** | Zero entries carry any tag in `exclude_tags` (unless explicitly relaxed and logged). |
| **Reproducibility** | Re-running with `--seed <seed> --relax-level <relax_level>` regenerates the exact same `master_grid`. |

---

## 6. Execution Guardrails for the Building Agent

- **Phase-gated commits:** Complete code + automated tests for one phase and run `pytest` before starting the next.
- **No regex inside search:** Keep bitset intersection pure inside `solver.py`; benchmark step rate after Phase 3.
- **Real verification over self-report:** Always run the standalone invariant validator on generated grids—never trust the solver's internal state blindly.
- **Fail loudly with diagnostics:** When a config is impossible, return the bottleneck report and suggestions; never silently loosen constraints when `auto_relax` is `false`.
- **Keep external assets swappable:** Core engine code must work with both the small fixture dictionary (for CI/unit tests) and a 40k–60k+ production wordlist without code changes.
