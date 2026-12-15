#!/usr/bin/env python3
"""End-to-end CLI for Phase 4: Land Share Maps (PNG + Interactive HTML) & Referee Robustness Checks."""

from __future__ import annotations

import argparse
import logging

from lvt_idf.analysis.phase4_experiments import run_phase4
from lvt_idf.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 maps and referee robustness checks.")
    parser.add_argument("--config", default="configs/idf.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    report_path = run_phase4(cfg)
    print(f"\nPhase 4 complete. Report: {report_path}")


if __name__ == "__main__":
    main()
