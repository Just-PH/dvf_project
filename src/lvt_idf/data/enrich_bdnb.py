"""Download and aggregate BDNB Open Data (CSTB, 2026-02-b) to parcel level for Île-de-France.

Extracts key building, energy (DPE), urbanism (ABF/heritage), natural hazard, and
condominium (RNC) attributes without loading massive polygon WKT strings into memory.
Each departmental archive is cleaned up after writing compact Parquet output.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import polars as pl

from lvt_idf.config import ProjectConfig
from lvt_idf.data.download_dvf import download_file

logger = logging.getLogger(__name__)


def _read_csv_from_zip(
    zf: zipfile.ZipFile,
    member: str,
    columns: list[str],
    schema_overrides: dict[str, pl.DataType] | None = None,
) -> pl.DataFrame:
    """Read selected semicolon-delimited columns from a CSV inside a BDNB zip archive."""
    names = set(zf.namelist())
    if member not in names:
        logger.warning("Member %s missing from BDNB archive", member)
        return pl.DataFrame()
    with zf.open(member) as f:
        data = f.read()
    if not data.strip():
        return pl.DataFrame()
    # Read header first to only select columns actually present in this vintage/dep
    first_nl = data.find(b"\n")
    header_cols = [
        c.strip().strip('"')
        for c in data[:first_nl].decode("utf-8", errors="replace").split(";")
    ]
    present_cols = [c for c in columns if c in header_cols]
    if not present_cols:
        return pl.DataFrame()
    return pl.read_csv(
        io.BytesIO(data),
        separator=";",
        columns=present_cols,
        schema_overrides=schema_overrides or {},
        ignore_errors=True,
        null_values=["", "NA", "null", "NULL", "None"],
        truncate_ragged_lines=True,
    )


def _extract_bdnb_dep(dep: str, zip_path: Path) -> pl.DataFrame:
    """Extract and aggregate BDNB tables to unique `id_parcelle` level for one department."""
    logger.info("Extracting BDNB tables for dep %s from %s...", dep, zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        rel = _read_csv_from_zip(
            zf,
            "csv/rel_batiment_groupe_parcelle.csv",
            ["batiment_groupe_id", "parcelle_id", "parcelle_principale"],
            schema_overrides={"batiment_groupe_id": pl.Utf8, "parcelle_id": pl.Utf8},
        )
        if rel.is_empty():
            return pl.DataFrame()

        bg = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe.csv",
            ["batiment_groupe_id", "s_geom_groupe", "code_iris", "code_epci_insee"],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "s_geom_groupe": pl.Float64,
                "code_iris": pl.Utf8,
                "code_epci_insee": pl.Utf8,
            },
        )

        ffo = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_ffo_bat.csv",
            [
                "batiment_groupe_id",
                "nb_niveau",
                "annee_construction",
                "usage_niveau_1_txt",
                "mat_mur_txt",
                "mat_toit_txt",
                "nb_log",
            ],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "nb_niveau": pl.Float64,
                "annee_construction": pl.Float64,
                "usage_niveau_1_txt": pl.Utf8,
                "mat_mur_txt": pl.Utf8,
                "mat_toit_txt": pl.Utf8,
                "nb_log": pl.Float64,
            },
        )

        bdtopo = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_bdtopo_bat.csv",
            ["batiment_groupe_id", "hauteur_mean", "max_hauteur", "altitude_sol_mean"],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "hauteur_mean": pl.Float64,
                "max_hauteur": pl.Float64,
                "altitude_sol_mean": pl.Float64,
            },
        )

        dpe = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_dpe_representatif_logement.csv",
            [
                "batiment_groupe_id",
                "arrete_2021",
                "date_etablissement_dpe",
                "periode_construction_dpe",
                "annee_construction_dpe",
                "classe_bilan_dpe",
                "classe_emission_ges",
                "conso_5_usages_ep_m2",
                "type_energie_chauffage",
                "type_isolation_mur_exterieur",
                "surface_habitable_immeuble",
            ],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "arrete_2021": pl.Int32,
                "date_etablissement_dpe": pl.Utf8,
                "periode_construction_dpe": pl.Utf8,
                "annee_construction_dpe": pl.Float64,
                "classe_bilan_dpe": pl.Utf8,
                "classe_emission_ges": pl.Utf8,
                "conso_5_usages_ep_m2": pl.Float64,
                "type_energie_chauffage": pl.Utf8,
                "type_isolation_mur_exterieur": pl.Utf8,
                "surface_habitable_immeuble": pl.Float64,
            },
        )

        urb = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_urbanisme.csv",
            [
                "batiment_groupe_id",
                "contrainte_urbanisme_ac1",
                "zone_plu_bati_patrimonial",
                "monument_historique",
                "distance_monument_historique",
            ],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "contrainte_urbanisme_ac1": pl.Int32,
                "zone_plu_bati_patrimonial": pl.Int32,
                "monument_historique": pl.Int32,
                "distance_monument_historique": pl.Float64,
            },
        )

        risq = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_risques.csv",
            ["batiment_groupe_id", "alea_argile", "alea_debordement", "alea_ruissellement"],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "alea_argile": pl.Utf8,
                "alea_debordement": pl.Utf8,
                "alea_ruissellement": pl.Utf8,
            },
        )

        rnc = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_rnc.csv",
            ["batiment_groupe_id", "nb_lot_tot", "nb_log", "nb_lot_garpark"],
            schema_overrides={
                "batiment_groupe_id": pl.Utf8,
                "nb_lot_tot": pl.Float64,
                "nb_log": pl.Float64,
                "nb_lot_garpark": pl.Float64,
            },
        )
        if not rnc.is_empty():
            rnc = rnc.rename({"nb_log": "rnc_nb_log"}).unique(subset=["batiment_groupe_id"], keep="first")

        qpv = _read_csv_from_zip(
            zf,
            "csv/batiment_groupe_qpv.csv",
            ["batiment_groupe_id", "qpv_code_qp"],
            schema_overrides={"batiment_groupe_id": pl.Utf8, "qpv_code_qp": pl.Utf8},
        )
        if not qpv.is_empty():
            qpv = qpv.unique(subset=["batiment_groupe_id"], keep="first").with_columns(
                pl.lit(True).alias("is_qpv")
            )

    # Assemble building-group master table
    master = bg.unique(subset=["batiment_groupe_id"], keep="first")
    for tbl in (ffo, bdtopo, dpe, urb, risq, rnc, qpv):
        if not tbl.is_empty():
            master = master.join(
                tbl.unique(subset=["batiment_groupe_id"], keep="first"),
                on="batiment_groupe_id",
                how="left",
            )

    # Ensure optional columns exist even if a table was empty in some dep
    for col, dtype in [
        ("is_qpv", pl.Boolean),
        ("rnc_nb_log", pl.Float64),
        ("nb_lot_tot", pl.Float64),
        ("nb_lot_garpark", pl.Float64),
        ("contrainte_urbanisme_ac1", pl.Int32),
        ("zone_plu_bati_patrimonial", pl.Int32),
        ("monument_historique", pl.Int32),
        ("distance_monument_historique", pl.Float64),
        ("alea_argile", pl.Utf8),
        ("alea_debordement", pl.Utf8),
        ("alea_ruissellement", pl.Utf8),
    ]:
        if col not in master.columns:
            master = master.with_columns(pl.lit(None).cast(dtype).alias(col))

    # Join to parcels and select the primary/largest residential building group per parcel,
    # while also keeping total building footprint and total building count on the parcel.
    joined = rel.join(master, on="batiment_groupe_id", how="inner").with_columns(
        pl.col("nb_log").fill_null(0.0).gt(0).cast(pl.Int8).alias("_has_log"),
        pl.col("parcelle_principale").cast(pl.Int8, strict=False).fill_null(0).alias("_is_princ"),
        pl.col("s_geom_groupe").fill_null(0.0).alias("_area_sort"),
    )

    # Parcel-level aggregate (sum of building footprints and count of building groups)
    parcel_totals = joined.group_by("parcelle_id").agg(
        pl.len().alias("bdnb_n_batiments"),
        pl.col("s_geom_groupe").fill_null(0.0).sum().alias("bdnb_emprise_totale_m2"),
        pl.col("nb_log").fill_null(0.0).sum().alias("bdnb_nb_log_parcelle"),
        pl.col("is_qpv").fill_null(False).any().alias("bdnb_is_qpv"),
        (pl.col("contrainte_urbanisme_ac1").fill_null(0) > 0).any().alias("bdnb_contrainte_abf"),
        (pl.col("zone_plu_bati_patrimonial").fill_null(0) > 0).any().alias("bdnb_bati_patrimonial"),
    )

    # Select best representative building group per parcel: residential > principal > largest footprint
    primary_bg = (
        joined.sort(["_has_log", "_is_princ", "_area_sort"], descending=True)
        .unique(subset=["parcelle_id"], keep="first")
        .drop(["_has_log", "_is_princ", "_area_sort", "parcelle_principale", "is_qpv"])
    )

    parcel_df = (
        primary_bg.join(parcel_totals, on="parcelle_id", how="left")
        .rename(
            {
                "parcelle_id": "id_parcelle",
                "annee_construction": "bdnb_annee_construction",
                "nb_niveau": "bdnb_nb_niveau",
                "nb_log": "bdnb_nb_log_bg",
                "usage_niveau_1_txt": "bdnb_usage",
                "mat_mur_txt": "bdnb_mat_mur",
                "mat_toit_txt": "bdnb_mat_toit",
                "s_geom_groupe": "bdnb_emprise_bg_m2",
                "hauteur_mean": "bdnb_hauteur_mean",
                "max_hauteur": "bdnb_hauteur_max",
                "altitude_sol_mean": "bdnb_altitude_m",
                "classe_bilan_dpe": "dpe_classe_energie",
                "classe_emission_ges": "dpe_classe_ges",
                "conso_5_usages_ep_m2": "dpe_conso_ep_m2",
                "arrete_2021": "dpe_arrete_2021",
                "date_etablissement_dpe": "dpe_date",
                "periode_construction_dpe": "dpe_periode_construction",
                "annee_construction_dpe": "dpe_annee_construction",
                "type_energie_chauffage": "dpe_energie_chauffage",
                "type_isolation_mur_exterieur": "dpe_isolation_mur",
                "surface_habitable_immeuble": "dpe_surface_hab_immeuble",
                "nb_lot_tot": "rnc_nb_lot_tot",
                "nb_lot_garpark": "rnc_nb_lot_garpark",
                "alea_argile": "risque_argile",
                "alea_debordement": "risque_inondation_debord",
                "alea_ruissellement": "risque_ruissellement",
            }
        )
        .with_columns(
            pl.lit(dep).alias("bdnb_dep"),
            pl.coalesce(["bdnb_annee_construction", "dpe_annee_construction"]).alias("annee_construction_best"),
        )
    )
    logger.info("Dep %s BDNB aggregated: %s parcels", dep, f"{parcel_df.height:,}")
    return parcel_df


def ingest_bdnb_idf(
    cfg: ProjectConfig,
    force: bool = False,
    keep_raw_files: bool = False,
) -> Path:
    """Download and consolidate BDNB Open Data for all 8 IDF departments to parcel-level Parquet."""
    interim_dir = cfg.path("interim")
    out_all = interim_dir / "bdnb_idf_parcelles.parquet"
    if out_all.exists() and not force:
        logger.info("Skipping BDNB ingestion (already exists: %s)", out_all)
        return out_all

    raw_dir = cfg.path("raw_bdnb")
    url_tpl = cfg.raw["enrichment"]["bdnb_dep_csv_url"]
    dfs: list[pl.DataFrame] = []

    for dep in cfg.departments:
        dep_pq = interim_dir / f"bdnb_dep_{dep}.parquet"
        if dep_pq.exists() and not force:
            dfs.append(pl.read_parquet(dep_pq))
            continue

        zip_path = raw_dir / f"dep{dep}.zip"
        download_file(url_tpl.format(dep=dep), zip_path)
        df_dep = _extract_bdnb_dep(dep, zip_path)
        df_dep.write_parquet(dep_pq, compression="zstd")
        dfs.append(df_dep)
        if not keep_raw_files and zip_path.exists():
            zip_path.unlink()

    df_all = pl.concat(dfs, how="diagonal_relaxed").unique(subset=["id_parcelle"], keep="first")
    df_all.write_parquet(out_all, compression="zstd")
    logger.info(
        "Consolidated IDF BDNB saved: %s parcels -> %s (%.1f MB)",
        f"{df_all.height:,}",
        out_all,
        out_all.stat().st_size / 1e6,
    )
    return out_all
