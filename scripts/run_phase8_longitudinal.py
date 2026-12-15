"""Run Phase 8A: Non-circular Price-vs-Rent Macro Cycle & Staggered GPE/Metro DiD."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lvt_idf.analysis.phase8_longitudinal_gpe_rents import run_phase8_longitudinal
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8A Longitudinal Separation study.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(Path(args.config).resolve())
    run_phase8_longitudinal(cfg, force_download=args.force_download)


if __name__ == "__main__":
    main()
