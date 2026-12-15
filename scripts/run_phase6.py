"""Run Phase 6: High-Precision Local CAMA (Anisotropic Parcel-Graph, Noise, Open-Space & Paris 5e Lab)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lvt_idf.analysis.phase6_paris5_and_cama import run_phase6
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 LVT-IDF experiments.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    parser.add_argument("--force-download", action="store_true", help="Re-download Paris noise & parks data.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(Path(args.config).resolve())
    run_phase6(cfg, force_download=args.force_download)


if __name__ == "__main__":
    main()
