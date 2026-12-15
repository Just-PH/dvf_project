"""Run Phase 7: Full Core Metropolis (75, 92, 93, 94) Ambient Noise, Open Space & Parcel-Graph CAMA."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lvt_idf.analysis.phase7_metropole_cama import run_phase7_metropole
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 Core Metropolis LVT-IDF pipeline.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(Path(args.config).resolve())
    run_phase7_metropole(cfg, force_download=args.force_download)


if __name__ == "__main__":
    main()
