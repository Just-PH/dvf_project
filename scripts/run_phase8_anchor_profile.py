"""Profile the collective construction-cost anchor (referee M7) and save it next to the Phase 8B audit."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import polars as pl

from lvt_idf.config import load_config
from lvt_idf.models.phase8_clean_cama import run_collective_anchor_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile the collective cost anchor c_coll_2020.")
    parser.add_argument("--config", type=str, default="configs/idf.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(Path(args.config).resolve())
    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    out = run_collective_anchor_profile(panel)
    out_p = cfg.path("reports_phase8_audit") / "collective_anchor_profile.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.getLogger(__name__).info("Anchor profile written to %s", out_p)


if __name__ == "__main__":
    main()
