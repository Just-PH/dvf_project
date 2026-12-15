#!/usr/bin/env python3
"""End-to-end CLI for Phase 2: ECB rates, Joint Model M3, GBDT M4, Conformal UQ, and PLU RDD."""

from __future__ import annotations

import argparse
import logging

from lvt_idf.analysis.phase2_experiments import run_phase2_experiments
from lvt_idf.config import load_config
from lvt_idf.data.enrich_ecb import ingest_ecb_rates


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 LVT Île-de-France pipeline.")
    parser.add_argument("--config", default="configs/idf.yaml", help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Re-download ECB rates.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    ingest_ecb_rates(cfg, force=args.force)
    report_path = run_phase2_experiments(cfg)
    print(f"\nPhase 2 complete. Joint report: {report_path}")


if __name__ == "__main__":
    main()
