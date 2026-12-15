"""Rigorous econometric cleaning, deduplication, and taxonomy of DGFiP DVF mutations.

Key methodological safeguards (vs naive DVF pipelines):
1. Strict filtering to `nature_mutation == 'Vente'` (excludes VEFA, adjudications, exchanges,
   expropriations — while recording exact counts in the accounting waterfall).
2. Two-level deduplication inside each `id_mutation`:
   - Land subdivisions deduplicated by `(id_mutation, id_parcelle, nature_culture,
     nature_culture_speciale, surface_terrain)` to avoid double-counting parcels repeated across
     main dwelling + dépendance rows.
   - Built units deduplicated by `(id_mutation, id_parcelle, code_type_local,
     surface_reelle_bati, nombre_pieces_principales, lot1..5)` to avoid double-counting a house
     sitting on multiple land subdivisions (e.g., S + J on the same parcel).
3. Strict economic segmentation (`maison_simple`, `appartement_simple`, `tab_explicite`,
   `terrain_nu_urbain`, `terrain_agricole_naturel`, `vente_complexe_ou_bloc`, `dependance_seule`)
   so incompatible asset classes are NEVER pooled under a single hybrid `prix_m2`.
4. NO target-based truncation (no IsolationForest on price, no arbitrary 3k-18k €/m² cutoff).
   Only transparent basic integrity filters (`valeur_fonciere >= 5000`, `surface >= 9 m²` for
   housing, `>= 50 m²` for bare land).
5. Exact join to Etalab Cadastre in Lambert-93 (EPSG:2154) with section-centroid fallback
   explicitly flagged (`geo_match_level`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl

from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)

# Agricultural / forest / natural nature_culture codes in DGFiP nomenclature
AGRI_NATURAL_CODES = frozenset(
    {
        "T",   # Terres
        "TP",  # Terres plantées
        "P",   # Prés
        "PA",  # Pâtures
        "PC",  # Pacages
        "PE",  # Prés d'embouche
        "PH",  # Herbages
        "PP",  # Prés plantés
        "VI",  # Vignes
        "VE",  # Vergers
        "B",   # Bois
        "BF",  # Futaies feuillues
        "BM",  # Futaies mixtes
        "BO",  # Oseraies
        "BP",  # Peupleraies
        "BR",  # Futaies résineuses
        "BS",  # Taillis sous futaie
        "BT",  # Taillis simples
        "L",   # Landes
        "LB",  # Landes boisées
        "E",   # Eaux
        "CA",  # Carrières
        "CH",  # Chemins de fer / canaux
    }
)

URBAN_BARE_LAND_CODES = frozenset({"AB", "S", "J", "AG"})


def aggregate_and_classify_mutations(
    df_raw: pl.DataFrame,
    allowed_natures: list[str] | None = None,
    min_valeur_fonciere: float = 5000.0,
    max_valeur_fonciere: float = 50_000_000.0,
    min_surface_bati: float = 9.0,
    min_surface_terrain_tab: float = 50.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Deduplicate raw DVF rows to mutation level and assign strict economic segments."""
    allowed = allowed_natures or ["Vente"]
    waterfall: dict[str, Any] = {}

    waterfall["raw_rows"] = int(df_raw.height)
    waterfall["raw_mutations"] = int(df_raw.select(pl.col("id_mutation").n_unique()).item())

    # Counts by nature_mutation (at mutation level)
    nat_counts = (
        df_raw.group_by("id_mutation")
        .agg(pl.col("nature_mutation").first())
        .group_by("nature_mutation")
        .len()
        .sort("len", descending=True)
    )
    waterfall["mutations_by_nature"] = {
        str(row["nature_mutation"]): int(row["len"]) for row in nat_counts.iter_rows(named=True)
    }

    # Filter to allowed natures (default: pure 'Vente') and valid price
    df = df_raw.filter(
        pl.col("nature_mutation").is_in(allowed)
        & pl.col("valeur_fonciere").is_not_null()
        & (pl.col("valeur_fonciere") >= min_valeur_fonciere)
        & (pl.col("valeur_fonciere") <= max_valeur_fonciere)
        & pl.col("date_mutation").is_not_null()
    )
    waterfall["vente_valid_price_rows"] = int(df.height)
    waterfall["vente_valid_price_mutations"] = int(df.select(pl.col("id_mutation").n_unique()).item())

    # 1. Mutation-level header metadata
    mut_meta = df.group_by("id_mutation").agg(
        pl.col("vintage").first(),
        pl.col("date_mutation").first(),
        pl.col("nature_mutation").first(),
        pl.col("valeur_fonciere").first(),
        pl.col("code_departement").first(),
        pl.col("code_commune").first(),
        pl.col("commune").drop_nulls().first().alias("commune"),
        pl.col("code_postal").drop_nulls().first().alias("code_postal"),
        pl.col("id_parcelle").drop_nulls().first().alias("id_parcelle_principale"),
        pl.col("id_section").drop_nulls().first().alias("id_section_principale"),
        pl.col("id_parcelle").drop_nulls().n_unique().alias("n_parcelles"),
        pl.col("code_commune").drop_nulls().n_unique().alias("n_communes"),
        pl.col("nombre_lots").max().fill_null(0).alias("nombre_lots_max"),
        pl.col("no_volume").drop_nulls().len().gt(0).alias("has_volume"),
        pl.len().alias("n_lignes_dvf"),
    )

    # 2. Deduplicated LAND aggregation per mutation
    land_unique = (
        df.filter(pl.col("surface_terrain").is_not_null() & (pl.col("surface_terrain") > 0))
        .select(
            "id_mutation",
            "id_parcelle",
            "nature_culture",
            "nature_culture_speciale",
            "surface_terrain",
        )
        .unique()
    )

    land_agg = land_unique.group_by("id_mutation").agg(
        pl.col("surface_terrain").sum().alias("surface_terrain_dvf"),
        pl.len().alias("n_subdivisions_terrain"),
        pl.col("nature_culture").drop_nulls().unique().sort().alias("natures_culture_list"),
        (pl.col("nature_culture") == "AB").any().alias("has_tab_code"),
        (pl.col("nature_culture") == "S").any().alias("has_sol_code"),
        pl.col("nature_culture").is_in(list(AGRI_NATURAL_CODES)).any().alias("has_agri_or_natural"),
        pl.col("nature_culture")
        .drop_nulls()
        .is_in(list(URBAN_BARE_LAND_CODES))
        .all()
        .alias("all_urban_culture"),
        # Primary land parcel = parcel contributing the largest land area in the mutation
        pl.col("id_parcelle")
        .sort_by("surface_terrain", descending=True)
        .first()
        .alias("id_parcelle_terrain_max"),
    ).with_columns(
        pl.col("natures_culture_list").list.join(",").alias("natures_culture")
    ).drop("natures_culture_list")

    # 3. Deduplicated BUILDING/LOCAL aggregation per mutation
    # A single house sitting on 2 land subdivisions (e.g., S + J) appears twice with identical
    # building attributes; deduplicating on building identity keys eliminates this duplication.
    bati_unique = (
        df.filter(pl.col("code_type_local").is_not_null())
        .select(
            "id_mutation",
            "id_parcelle",
            "code_type_local",
            "surface_reelle_bati",
            "nombre_pieces_principales",
            "lot1_numero",
            "lot1_surface_carrez",
            "lot2_numero",
            "lot2_surface_carrez",
            "lot3_numero",
            "lot3_surface_carrez",
            "lot4_numero",
            "lot4_surface_carrez",
            "lot5_numero",
            "lot5_surface_carrez",
        )
        .unique()
    )

    bati_unique = bati_unique.with_columns(
        (
            pl.col("lot1_surface_carrez").fill_null(0.0)
            + pl.col("lot2_surface_carrez").fill_null(0.0)
            + pl.col("lot3_surface_carrez").fill_null(0.0)
            + pl.col("lot4_surface_carrez").fill_null(0.0)
            + pl.col("lot5_surface_carrez").fill_null(0.0)
        ).alias("row_surface_carrez")
    )

    bati_agg = bati_unique.group_by("id_mutation").agg(
        (pl.col("code_type_local") == "1").sum().alias("n_maisons"),
        (pl.col("code_type_local") == "2").sum().alias("n_appartements"),
        (pl.col("code_type_local") == "3").sum().alias("n_dependances"),
        (pl.col("code_type_local") == "4").sum().alias("n_locaux_commerciaux"),
        pl.when(pl.col("code_type_local") == "1")
        .then(pl.col("surface_reelle_bati").fill_null(0.0))
        .otherwise(0.0)
        .sum()
        .alias("surface_bati_maison"),
        pl.when(pl.col("code_type_local") == "2")
        .then(pl.col("surface_reelle_bati").fill_null(0.0))
        .otherwise(0.0)
        .sum()
        .alias("surface_bati_appartement"),
        pl.when(pl.col("code_type_local").is_in(["1", "2"]))
        .then(pl.col("surface_reelle_bati").fill_null(0.0))
        .otherwise(0.0)
        .sum()
        .alias("surface_bati_residentiel"),
        pl.when(pl.col("code_type_local").is_in(["1", "2"]))
        .then(pl.col("nombre_pieces_principales").fill_null(0))
        .otherwise(0)
        .sum()
        .alias("nb_pieces"),
        # For Carrez, take max across rows of the same mutation for single-lot flats, or sum across distinct lots
        pl.col("row_surface_carrez").max().alias("surface_carrez_max"),
        # Primary built parcel = parcel holding the main dwelling (Maison/Appartement)
        pl.col("id_parcelle")
        .filter(pl.col("code_type_local").is_in(["1", "2"]))
        .drop_nulls()
        .first()
        .alias("id_parcelle_bati"),
    )

    # 4. Join mutation metadata + land + building
    mut = (
        mut_meta.join(land_agg, on="id_mutation", how="left")
        .join(bati_agg, on="id_mutation", how="left")
        .with_columns(
            pl.col("surface_terrain_dvf").fill_null(0.0),
            pl.col("n_subdivisions_terrain").fill_null(0),
            pl.col("has_tab_code").fill_null(False),
            pl.col("has_sol_code").fill_null(False),
            pl.col("has_agri_or_natural").fill_null(False),
            pl.col("all_urban_culture").fill_null(False),
            (pl.col("nature_mutation") == "Vente terrain à bâtir").alias("is_nature_tab"),
            pl.col("n_maisons").fill_null(0),
            pl.col("n_appartements").fill_null(0),
            pl.col("n_dependances").fill_null(0),
            pl.col("n_locaux_commerciaux").fill_null(0),
            pl.col("surface_bati_maison").fill_null(0.0),
            pl.col("surface_bati_appartement").fill_null(0.0),
            pl.col("surface_bati_residentiel").fill_null(0.0),
            pl.col("nb_pieces").fill_null(0),
            pl.col("surface_carrez_max").fill_null(0.0),
        )
        .with_columns(
            # Best primary parcel: built parcel > largest land parcel > first parcel
            pl.coalesce(
                ["id_parcelle_bati", "id_parcelle_terrain_max", "id_parcelle_principale"]
            ).alias("id_parcelle"),
            pl.col("date_mutation").dt.year().alias("annee"),
            pl.col("date_mutation").dt.quarter().alias("trimestre"),
            (pl.col("n_parcelles") == 1).alias("is_mono_parcelle"),
            (pl.col("n_dependances") > 0).alias("has_dependance"),
        )
        .drop(["id_parcelle_bati", "id_parcelle_terrain_max", "id_parcelle_principale"])
    )

    # 5. Strict economic segmentation
    no_bati = (
        (pl.col("n_maisons") == 0)
        & (pl.col("n_appartements") == 0)
        & (pl.col("n_locaux_commerciaux") == 0)
        & (pl.col("n_dependances") == 0)
    )

    mut = mut.with_columns(
        pl.when(
            (pl.col("n_maisons") == 1)
            & (pl.col("n_appartements") == 0)
            & (pl.col("n_locaux_commerciaux") == 0)
            & (pl.col("surface_bati_maison") >= min_surface_bati)
            & (pl.col("surface_terrain_dvf") > 0)
            & (~pl.col("has_agri_or_natural"))
        )
        .then(pl.lit("maison_simple"))
        .when(
            (pl.col("n_appartements") == 1)
            & (pl.col("n_maisons") == 0)
            & (pl.col("n_locaux_commerciaux") == 0)
            & (pl.col("surface_bati_appartement") >= min_surface_bati)
        )
        .then(pl.lit("appartement_simple"))
        .when(
            no_bati
            & (pl.col("surface_terrain_dvf") >= min_surface_terrain_tab)
            & (pl.col("has_tab_code") | pl.col("is_nature_tab"))
            & (~pl.col("has_agri_or_natural"))
        )
        .then(pl.lit("tab_explicite"))
        .when(
            no_bati
            & (pl.col("surface_terrain_dvf") >= min_surface_terrain_tab)
            & (~pl.col("has_tab_code"))
            & (~pl.col("is_nature_tab"))
            & pl.col("all_urban_culture")
            & (~pl.col("has_agri_or_natural"))
        )
        .then(pl.lit("terrain_nu_urbain"))
        .when(
            no_bati
            & (pl.col("surface_terrain_dvf") > 0)
            & pl.col("has_agri_or_natural")
        )
        .then(pl.lit("terrain_agricole_naturel"))
        .when(
            (pl.col("n_maisons") == 0)
            & (pl.col("n_appartements") == 0)
            & (pl.col("n_locaux_commerciaux") == 0)
            & (pl.col("n_dependances") > 0)
        )
        .then(pl.lit("dependance_seule"))
        .otherwise(pl.lit("vente_complexe_ou_bloc"))
        .alias("segment")
    )

    # 6. Derived economic ratios (strictly typed by segment — NEVER mixed!)
    mut = mut.with_columns(
        pl.when(pl.col("segment").is_in(["maison_simple", "appartement_simple"]))
        .then(pl.col("valeur_fonciere") / pl.col("surface_bati_residentiel"))
        .otherwise(None)
        .alias("prix_m2_bati"),
        pl.when(
            pl.col("segment").is_in(
                ["maison_simple", "tab_explicite", "terrain_nu_urbain", "terrain_agricole_naturel"]
            )
            & (pl.col("surface_terrain_dvf") > 0)
        )
        .then(pl.col("valeur_fonciere") / pl.col("surface_terrain_dvf"))
        .otherwise(None)
        .alias("prix_m2_terrain"),
        pl.when((pl.col("segment") == "maison_simple") & (pl.col("surface_terrain_dvf") > 0))
        .then(pl.col("surface_bati_maison") / pl.col("surface_terrain_dvf"))
        .otherwise(None)
        .alias("cos_effectif"),
    )

    seg_counts = mut.group_by("segment").len().sort("len", descending=True)
    waterfall["mutations_by_segment"] = {
        str(row["segment"]): int(row["len"]) for row in seg_counts.iter_rows(named=True)
    }

    return mut, waterfall


def attach_cadastre_and_rings(
    mut: pl.DataFrame,
    df_raw: pl.DataFrame,
    cadastre_parcelles: pl.DataFrame,
    cadastre_sections: pl.DataFrame,
    cfg: ProjectConfig,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Join Lambert-93 parcel geometry, multi-parcel total cadastral area, rings, and repeat-sales counts."""
    # Compute total cadastral area across ALL unique parcels in each mutation
    mut_parcels = (
        df_raw.select("id_mutation", "id_parcelle")
        .drop_nulls()
        .unique()
        .join(
            cadastre_parcelles.select("id_parcelle", "surface_cadastrale", "area_geom_m2"),
            on="id_parcelle",
            how="inner",
        )
        .group_by("id_mutation")
        .agg(
            pl.col("surface_cadastrale").sum().alias("surface_cadastrale_totale"),
            pl.col("area_geom_m2").sum().alias("area_geom_totale_m2"),
            pl.len().alias("n_parcelles_cadastre_match"),
        )
    )

    # Join primary parcel geometry + section fallback
    enriched = (
        mut.join(
            cadastre_parcelles.select(
                "id_parcelle",
                "surface_cadastrale",
                "area_geom_m2",
                "perimetre_m",
                "compacite",
                "x_l93",
                "y_l93",
                "lon",
                "lat",
                "dist_cbd_km",
            ),
            on="id_parcelle",
            how="left",
        )
        .join(
            cadastre_sections.select(
                pl.col("id_section").alias("id_section_principale"),
                "sec_x_l93",
                "sec_y_l93",
                "sec_lon",
                "sec_lat",
                "sec_dist_cbd_km",
            ),
            on="id_section_principale",
            how="left",
        )
        .join(mut_parcels, on="id_mutation", how="left")
        .with_columns(
            pl.when(pl.col("x_l93").is_not_null())
            .then(pl.lit("parcelle_exacte"))
            .when(pl.col("sec_x_l93").is_not_null())
            .then(pl.lit("section_fallback"))
            .otherwise(pl.lit("non_geolocalise"))
            .alias("geo_match_level"),
            pl.coalesce(["x_l93", "sec_x_l93"]).alias("x_l93"),
            pl.coalesce(["y_l93", "sec_y_l93"]).alias("y_l93"),
            pl.coalesce(["lon", "sec_lon"]).alias("lon"),
            pl.coalesce(["lat", "sec_lat"]).alias("lat"),
            pl.coalesce(["dist_cbd_km", "sec_dist_cbd_km"]).alias("dist_cbd_km"),
        )
        .drop(["sec_x_l93", "sec_y_l93", "sec_lon", "sec_lat", "sec_dist_cbd_km"])
    )

    # Ring assignment (Paris / Petite Couronne / Grande Couronne)
    ring_map = {}
    for ring_name, deps in cfg.rings.items():
        for d in deps:
            ring_map[d] = ring_name

    enriched = enriched.with_columns(
        pl.col("code_departement").replace(ring_map).alias("couronne")
    )

    # Repeat-sales counter on exact parcel (especially clean for mono-parcelle maisons)
    parcel_sales_maison = (
        enriched.filter((pl.col("segment") == "maison_simple") & pl.col("is_mono_parcelle") & pl.col("id_parcelle").is_not_null())
        .group_by("id_parcelle")
        .agg(pl.len().alias("n_ventes_maison_parcelle"))
    )
    enriched = enriched.join(parcel_sales_maison, on="id_parcelle", how="left").with_columns(
        pl.col("n_ventes_maison_parcelle").fill_null(0)
    )

    # 1 km and 2 km Lambert-93 grid cell identifiers (for spatial block CV and coexistence diagnostics)
    enriched = enriched.with_columns(
        (pl.col("x_l93") // 1000).cast(pl.Int64).alias("grid_1km_x"),
        (pl.col("y_l93") // 1000).cast(pl.Int64).alias("grid_1km_y"),
        (pl.col("x_l93") // 500).cast(pl.Int64).alias("grid_500m_x"),
        (pl.col("y_l93") // 500).cast(pl.Int64).alias("grid_500m_y"),
    )

    geo_counts = enriched.group_by("geo_match_level").len()
    geo_summary = {
        str(row["geo_match_level"]): int(row["len"]) for row in geo_counts.iter_rows(named=True)
    }
    return enriched, geo_summary


def run_clean_dvf_idf(cfg: ProjectConfig) -> tuple[Path, Path]:
    """Load all interim IDF DVF parquet files, deduplicate, attach Cadastre, and save processed output."""
    interim_dir = cfg.path("interim")
    processed_dir = cfg.path("processed")

    dvf_files = sorted(interim_dir.glob("dvf_idf_raw_*.parquet"))
    if not dvf_files:
        raise FileNotFoundError(f"No dvf_idf_raw_*.parquet files found in {interim_dir}")

    logger.info("Loading %d annual IDF DVF parquet files...", len(dvf_files))
    df_raw = pl.concat([pl.read_parquet(p) for p in dvf_files], how="vertical")

    cl = cfg.cleaning
    mut, waterfall = aggregate_and_classify_mutations(
        df_raw,
        allowed_natures=cl["allowed_natures"],
        min_valeur_fonciere=float(cl["min_valeur_fonciere"]),
        max_valeur_fonciere=float(cl["max_valeur_fonciere"]),
        min_surface_bati=float(cl["min_surface_bati"]),
        min_surface_terrain_tab=float(cl["min_surface_terrain_tab"]),
    )

    cad_parcelles = pl.read_parquet(interim_dir / "cadastre_idf_parcelles.parquet")
    cad_sections = pl.read_parquet(interim_dir / "cadastre_idf_sections.parquet")

    mut_enriched, geo_summary = attach_cadastre_and_rings(
        mut, df_raw, cad_parcelles, cad_sections, cfg
    )
    waterfall["geo_match_summary"] = geo_summary

    out_parquet = processed_dir / "dvf_idf_mutations.parquet"
    out_waterfall = processed_dir / "dvf_idf_waterfall.json"
    mut_enriched.write_parquet(out_parquet, compression="zstd")
    with out_waterfall.open("w", encoding="utf-8") as f:
        json.dump(waterfall, f, indent=2, ensure_ascii=False)

    logger.info(
        "Saved clean IDF mutations: %s rows -> %s (%.1f MB)",
        f"{mut_enriched.height:,}",
        out_parquet,
        out_parquet.stat().st_size / 1e6,
    )
    return out_parquet, out_waterfall
