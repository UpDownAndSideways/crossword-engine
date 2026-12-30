---
name: crossword-engine
description: Generate verified, deterministic crossword puzzles with custom themes using the local CSP/WFC Crossword Engine CLI, then write clues strictly for verified entries.
---

# Crossword Engine Skill

Use this skill whenever the user asks to create a crossword puzzle (mini, themed, daily, or custom size/density). Never hand-fill a crossword grid in prose—always delegate exact constraint solving to `engine.cli`.

## Workflow

1. **Parse the User Request**
   - Extract grid size/mask (`5x5`, `7x7`, `11x11`, or `mode: "generate"`), theme, tag tolerances (`allowed_tags` / `exclude_tags`), effort preset (`bullet`, `rapid`, `classical`, `deep`), and whether `auto_relax` is allowed.

2. **Curate Theme Seeds & Bonus Words**
   - Choose 2–4 strong theme seeds (`theme.seeds`) matching exact slot lengths in the target mask (mark optional seeds `"required": false` if `auto_relax` is enabled).
   - Curate 30–100 thematic bonus words (`theme.bonus_words`) with `score_boost` (`20–40`) and `tags: ["theme"]`.
   - Write a temporary `config.json` referencing the dictionary (`data/english_core.json` or fixture) and mask.

3. **Run the Engine CLI**
   ```bash
   python3 -m engine.cli --config /tmp/crossword_config.json --out /tmp/crossword_result.json --preset rapid
   ```
   - For deterministic reproduction of a winning puzzle:
     ```bash
     python3 -m engine.cli --config /tmp/crossword_config.json --out /tmp/replay.json --seed <SEED> --relax-level <LEVEL>
     ```

4. **Inspect Output Honestly**
   - Check `status`: if `"failed"`, report `bottlenecks` and `suggestions` directly—never fabricate a grid.
   - If `"ok"`, inspect the Multi-PV `solutions` list (ranked descending by `eval.total`).
   - Report `relax_level`, `relaxations_applied`, `seed`, and `eval` breakdown honestly. Never claim a strict pass if `relax_level > 0`.

5. **Write Clues Strictly for Verified Entries**
   - Write clues **only** for the exact `entries` array in the winning solution.
   - Match `slot_id`, `direction`, `display`, and `length` verbatim.
   - Export `MASTER_GRID` (`master_grid`) + `CLASSIC_CLUES` (Across and Down) in the user's requested format (HTML, Markdown, or JSON).
