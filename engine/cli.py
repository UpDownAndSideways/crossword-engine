"""Command-line interface for running the crossword engine (Phase 4).

Usage:
  python3 -m engine.cli --config config.json --out result.json [--preset rapid] [--seed 42] [--relax-level 0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from engine.engine import EFFORT_PRESETS, run_engine


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Crossword Engine.")
    parser.add_argument("--config", required=True, type=Path, help="Path to config.json")
    parser.add_argument("--out", required=True, type=Path, help="Path to output result.json")
    parser.add_argument(
        "--preset",
        choices=sorted(EFFORT_PRESETS.keys()),
        default=None,
        help="Override effort preset (bullet, rapid, classical, deep)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic single-seed replay (disables wall-clock timeout)",
    )
    parser.add_argument(
        "--relax-level",
        type=int,
        default=0,
        help="Relaxation level for deterministic replay",
    )
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = run_engine(
        config,
        preset_override=args.preset,
        replay_seed=args.seed,
        relax_level=args.relax_level,
        out_path=args.out,
        install_sigint=True,
        log_stream=sys.stderr,
        base_dir=args.config.resolve().parent,
    )
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
