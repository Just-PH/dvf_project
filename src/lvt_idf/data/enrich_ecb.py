"""Ingest ECB policy rates (DFR, MRO), French 10Y OAT, and French new housing loan rates (MIR).

Outputs `data/interim/ecb_rates_monthly.parquet` covering 2013-01 through 2026-12 with
3-month and 4-month lags to account for the French compromis -> acte notarié DVF recording delay.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import polars as pl
import requests

from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)


def _fetch_ecb_csv(url: str) -> pl.DataFrame:
    resp = requests.get(url, timeout=30, headers={"User-Agent": "lvt-idf/0.1"})
    resp.raise_for_status()
    return pl.read_csv(io.BytesIO(resp.content), ignore_errors=True)


def _expand_policy_rate_to_monthly(df_raw: pl.DataFrame, col_name: str) -> pl.DataFrame:
    """Expand ECB policy-change dates (YYYY-MM-DD) onto a complete monthly grid via forward-fill."""
    df = (
        df_raw.select(
            pl.col("TIME_PERIOD").cast(pl.Utf8).str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("dt"),
            pl.col("OBS_VALUE").cast(pl.Float64, strict=False).alias(col_name),
        )
        .drop_nulls()
        .sort("dt")
    )
    # Build daily date range from 2013-01-01 to 2026-12-31, forward-fill policy rate, average by month
    daily = pl.DataFrame(
        {"dt": pl.date_range(pl.date(2013, 1, 1), pl.date(2026, 12, 31), interval="1d", eager=True)}
    )
    merged = (
        daily.join(df, on="dt", how="left")
        .sort("dt")
        .with_columns(pl.col(col_name).forward_fill().backward_fill())
        .with_columns(
            pl.col("dt").dt.year().alias("annee"),
            pl.col("dt").dt.month().alias("mois"),
        )
        .group_by(["annee", "mois"])
        .agg(pl.col(col_name).mean().alias(col_name))
        .sort(["annee", "mois"])
    )
    return merged


def _parse_monthly_ecb(df_raw: pl.DataFrame, col_name: str) -> pl.DataFrame:
    """Parse YYYY-MM ECB monthly series (MIR mortgage rate, IRS 10Y OAT)."""
    return (
        df_raw.select(
            pl.col("TIME_PERIOD").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int32).alias("annee"),
            pl.col("TIME_PERIOD").cast(pl.Utf8).str.slice(5, 2).cast(pl.Int32).alias("mois"),
            pl.col("OBS_VALUE").cast(pl.Float64, strict=False).alias(col_name),
        )
        .drop_nulls()
        .unique(subset=["annee", "mois"], keep="last")
        .sort(["annee", "mois"])
    )


def ingest_ecb_rates(cfg: ProjectConfig, force: bool = False) -> Path:
    """Download and align ECB policy rates, OAT 10Y, and French mortgage rates (2013-2026)."""
    out_path = cfg.path("interim") / "ecb_rates_monthly.parquet"
    if out_path.exists() and not force:
        logger.info("Skipping ECB rates ingestion (already exists: %s)", out_path)
        return out_path

    enr = cfg.raw["enrichment"]
    dfr = _expand_policy_rate_to_monthly(_fetch_ecb_csv(enr["ecb_dfr_url"]), "ecb_dfr")
    mro = _expand_policy_rate_to_monthly(_fetch_ecb_csv(enr["ecb_mro_url"]), "ecb_mro")
    mir = _parse_monthly_ecb(_fetch_ecb_csv(enr["ecb_fr_mortgage_url"]), "fr_mortgage_rate")
    oat = _parse_monthly_ecb(_fetch_ecb_csv(enr["ecb_fr_oat10y_url"]), "fr_oat_10y")

    grid = pl.DataFrame(
        [
            {"annee": y, "mois": m, "trimestre": (m - 1) // 3 + 1}
            for y in range(2013, 2027)
            for m in range(1, 13)
        ]
    )

    df = (
        grid.join(dfr, on=["annee", "mois"], how="left")
        .join(mro, on=["annee", "mois"], how="left")
        .join(mir, on=["annee", "mois"], how="left")
        .join(oat, on=["annee", "mois"], how="left")
        .sort(["annee", "mois"])
        .with_columns(
            pl.col("ecb_dfr").forward_fill().backward_fill(),
            pl.col("ecb_mro").forward_fill().backward_fill(),
            pl.col("fr_mortgage_rate").forward_fill().backward_fill(),
            pl.col("fr_oat_10y").forward_fill().backward_fill(),
        )
        .with_columns(
            # 3-month and 4-month lags (compromis de vente -> acte notarié DVF recording delay)
            pl.col("ecb_dfr").shift(3).alias("ecb_dfr_lag3m"),
            pl.col("ecb_dfr").shift(4).alias("ecb_dfr_lag4m"),
            pl.col("ecb_mro").shift(4).alias("ecb_mro_lag4m"),
            pl.col("fr_mortgage_rate").shift(3).alias("fr_mortgage_lag3m"),
            pl.col("fr_mortgage_rate").shift(4).alias("fr_mortgage_lag4m"),
            pl.col("fr_oat_10y").shift(4).alias("fr_oat10y_lag4m"),
        )
        .filter(pl.col("annee") >= 2014)
    )

    # Center lagged mortgage rate around 2020 annual mean for clean econometric interpretation
    mir_2020 = float(df.filter(pl.col("annee") == 2020)["fr_mortgage_lag4m"].mean())
    dfr_2020 = float(df.filter(pl.col("annee") == 2020)["ecb_dfr_lag4m"].mean())
    df = df.with_columns(
        (pl.col("fr_mortgage_lag4m") - mir_2020).alias("fr_mortgage_lag4m_c2020"),
        (pl.col("ecb_dfr_lag4m") - dfr_2020).alias("ecb_dfr_lag4m_c2020"),
    )

    df.write_parquet(out_path, compression="zstd")
    logger.info(
        "Saved ECB & French rates (%d months): DFR=[%.2f%%, %.2f%%] | Mortgage=[%.2f%%, %.2f%%]",
        df.height,
        float(df["ecb_dfr"].min()),
        float(df["ecb_dfr"].max()),
        float(df["fr_mortgage_rate"].min()),
        float(df["fr_mortgage_rate"].max()),
    )
    return out_path
