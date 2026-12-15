#!/usr/bin/env python3
"""End-to-end CLI for Phase 3: Buildability Proxies, CAMA CV, Apartments/Paris, Continuity & LVT Simulation."""

from __future__ import annotations

import argparse
import logging

from lvt_idf.analysis.phase3_experiments import run_phase3_experiments
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 LVT Île-de-France pipeline.")
    parser.add_argument("--config", default="configs/idf.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    report_path = run_phase3_experiments(cfg)
    print(f"\nPhase 3 complete. Report: {report_path}")


if __name__ == "__main__":
    main()
