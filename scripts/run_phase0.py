#!/usr/bin/env python3
"""End-to-end CLI for Phase 0: DVF IDF (2014-2026 S1) + Etalab Cadastre + Quantitative Audit."""

from __future__ import annotations

import argparse
import logging

from lvt_idf.analysis.phase0_audit import run_phase0_audit
from lvt_idf.config import load_config
from lvt_idf.data.clean_dvf import run_clean_dvf_idf
from lvt_idf.data.download_cadastre import ingest_cadastre_idf
from lvt_idf.data.download_dvf import ingest_dvf_idf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 LVT Île-de-France pipeline.")
    parser.add_argument("--config", default="configs/idf.yaml", help="Path to YAML config.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-process cached files.")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw France DVF and Cadastre archives on disk.")
    parser.add_argument("--skip-download", action="store_true", help="Skip download steps (use existing interim parquet).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)

    if not args.skip_download:
        ingest_dvf_idf(cfg, force=args.force, keep_raw_files=args.keep_raw)
        ingest_cadastre_idf(cfg, force=args.force, keep_raw_files=args.keep_raw)

    run_clean_dvf_idf(cfg)
    report_path = run_phase0_audit(cfg)
    print(f"\nPhase 0 complete. Audit report: {report_path}")


if __name__ == "__main__":
    main()
