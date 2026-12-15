#!/usr/bin/env python3
"""End-to-end CLI for Phase 1: BDNB + GPU PLU + IDFM + Filosofi + BT01 enrichment & M1/M2 experiments."""

from __future__ import annotations

import argparse
import logging

from lvt_idf.analysis.phase1_experiments import run_phase1_experiments
from lvt_idf.config import load_config
from lvt_idf.data.build_analytical_panel import build_enriched_panel
from lvt_idf.data.clean_dvf import run_clean_dvf_idf
from lvt_idf.data.enrich_bdnb import ingest_bdnb_idf
from lvt_idf.data.enrich_context import (
    ingest_filosofi_idf,
    ingest_gpu_plu_idf,
    ingest_idfm_gares,
    ingest_insee_construction_costs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 enrichment and M1/M2 identification experiments.")
    parser.add_argument("--config", default="configs/idf.yaml", help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-process cached files.")
    parser.add_argument("--skip-enrichment", action="store_true", help="Skip data enrichment (run models only).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)

    if not args.skip_enrichment:
        # Refresh clean DVF mutations (now also including 'Vente terrain à bâtir')
        run_clean_dvf_idf(cfg)
        ingest_insee_construction_costs(cfg, force=args.force)
        ingest_idfm_gares(cfg, force=args.force)
        ingest_filosofi_idf(cfg, force=args.force)
        ingest_bdnb_idf(cfg, force=args.force, keep_raw_files=False)
        ingest_gpu_plu_idf(cfg, force=args.force)
        build_enriched_panel(cfg)

    report_path = run_phase1_experiments(cfg)
    print(f"\nPhase 1 complete. Identification report: {report_path}")


if __name__ == "__main__":
    main()
