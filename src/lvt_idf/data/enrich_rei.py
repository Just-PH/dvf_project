"""Ingest DGFiP REI 2025 municipal Taxe Foncière sur les Propriétés Bâties (TFPB) data for IDF."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import polars as pl

from lvt_idf.config import ProjectConfig
from lvt_idf.data.download_dvf import download_file

logger = logging.getLogger(__name__)

REI_2025_URL = (
    "https://data.economie.gouv.fr/api/v2/catalog/datasets/"
    "impots-locaux-fichier-de-recensement-des-elements-dimposition-a-la-fiscalite-dir/"
    "attachments/rei_2025_fichier_notice_tracezip"
)


def ingest_rei_2025_idf(cfg: ProjectConfig, force: bool = False) -> Path:
    """Extract 2025 TFPB base, rates, and real revenue per municipality in Île-de-France."""
    out_path = cfg.path("interim") / "rei_2025_idf_tfpb.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping REI 2025 ingestion (already exists: %s)", out_path)
        return out_path

    zip_path = cfg.path("raw_context") / "rei_2025.zip"
    download_file(REI_2025_URL, zip_path)

    cols_needed = [
        "DEP",
        "COM",
        "LIBCOM",
        "E11",  # FB Commune base nette
        "E12",  # FB Commune taux net (%)
        "E13",  # FB Commune montant réel (€)
        "E22",  # FB Syndicats taux net (%)
        "E23",  # FB Syndicats montant réel (€)
        "E32",  # FB EPCI taux net (%)
        "E33",  # FB EPCI montant réel (€)
        "E53",  # FB TSE montant réel (€)
        "E53TASA",  # FB TASARIF montant réel (€)
    ]

    with zipfile.ZipFile(zip_path, "r") as zf, zf.open("REI_2025.csv") as f:
        raw_bytes = f.read()

    # Decode latin-1 -> utf-8 for Polars CSV reader
    df = pl.read_csv(
        io.BytesIO(raw_bytes.decode("latin-1").encode("utf-8")),
        separator=";",
        columns=cols_needed,
        schema_overrides={
            "DEP": pl.Utf8,
            "COM": pl.Utf8,
            "LIBCOM": pl.Utf8,
            "E11": pl.Float64,
            "E12": pl.Float64,
            "E13": pl.Float64,
            "E22": pl.Float64,
            "E23": pl.Float64,
            "E32": pl.Float64,
            "E33": pl.Float64,
            "E53": pl.Float64,
            "E53TASA": pl.Float64,
        },
        ignore_errors=True,
    )

    idf_deps = set(cfg.departments)
    df_idf = (
        df.with_columns(
            pl.col("DEP").str.strip_chars().str.zfill(2).alias("code_departement"),
            pl.col("COM").str.strip_chars().str.zfill(3).alias("com_3"),
        )
        .filter(pl.col("code_departement").is_in(list(idf_deps)))
        .with_columns(
            (pl.col("code_departement") + pl.col("com_3")).alias("code_commune_rei"),
            (
                pl.col("E12").fill_null(0.0)
                + pl.col("E22").fill_null(0.0)
                + pl.col("E32").fill_null(0.0)
            ).alias("tfpb_taux_cumule_pct"),
            (
                pl.col("E13").fill_null(0.0)
                + pl.col("E23").fill_null(0.0)
                + pl.col("E33").fill_null(0.0)
            ).alias("tfpb_produit_reel_eur"),
            (
                pl.col("E13").fill_null(0.0)
                + pl.col("E23").fill_null(0.0)
                + pl.col("E33").fill_null(0.0)
                + pl.col("E53").fill_null(0.0)
                + pl.col("E53TASA").fill_null(0.0)
            ).alias("tfpb_produit_total_toutes_taxes_eur"),
        )
        .select(
            "code_departement",
            "code_commune_rei",
            pl.col("LIBCOM").alias("commune_rei"),
            pl.col("E11").alias("tfpb_base_nette_eur"),
            pl.col("E12").alias("tfpb_taux_commune_pct"),
            pl.col("E32").alias("tfpb_taux_epci_pct"),
            "tfpb_taux_cumule_pct",
            "tfpb_produit_reel_eur",
            "tfpb_produit_total_toutes_taxes_eur",
        )
    )

    df_idf.write_parquet(out_path, compression="zstd")
    logger.info(
        "Saved REI 2025 IDF TFPB: %d municipalities | Total real TFPB = %.2f Md€",
        df_idf.height,
        float(df_idf["tfpb_produit_reel_eur"].sum()) / 1e9,
    )
    return out_path
