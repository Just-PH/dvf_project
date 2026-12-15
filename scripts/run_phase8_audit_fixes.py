"""Run Phase 8B: Airtight Referee Audit Fixes (M3 convergence, exact-lot sigma_tx, leak-free CAMA, blind teardowns)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from lvt_idf.config import load_config
from lvt_idf.models.phase8_clean_cama import (
    render_phase8_audit_report,
    run_phase8_audit_fixes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8B Leak-Free Audit Fixes.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Re-render the report and figure from the saved summary JSON (no re-estimation).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(Path(args.config).resolve())
    if args.render_only:
        out_dir = cfg.path("reports_phase8_audit")
        summary = json.loads((out_dir / "phase8_audit_summary.json").read_text(encoding="utf-8"))
        render_phase8_audit_report(summary, out_dir)
        return
    run_phase8_audit_fixes(cfg)


if __name__ == "__main__":
    main()
