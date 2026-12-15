"""Run Phase 8C: cross-sectional land-leverage test on observed repeat sales."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lvt_idf.analysis.phase8c_land_leverage import run_phase8c_land_leverage
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8C land-leverage test.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    run_phase8c_land_leverage(load_config(Path(args.config).resolve()))


if __name__ == "__main__":
    main()
