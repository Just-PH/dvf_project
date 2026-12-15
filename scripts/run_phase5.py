"""Run Phase 5: Pure physical open-data enrichment (GTFS, Sit@del, Noise) & Land-Rent Decomposition."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lvt_idf.analysis.phase5_experiments import run_phase5
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 LVT-IDF experiments.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    parser.add_argument("--force-download", action="store_true", help="Re-download Phase 5 open-data sources.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(Path(args.config).resolve())
    run_phase5(cfg, force_download=args.force_download)


if __name__ == "__main__":
    main()
