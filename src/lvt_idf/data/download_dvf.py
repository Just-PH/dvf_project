"""Download and stream-filter DGFiP raw DVF files (2014-2026 S1) for Île-de-France.

Why raw DGFiP files instead of Geo-DVF alone?
- Geo-DVF (`files.data.gouv.fr/geo-dvf/latest/`) only retains a 5-year rolling window.
- Raw DGFiP archives (data.cquest.org historical + data.gouv.fr latest) provide a
  uniform schema across 12.5 years (2014 -> 2026 S1), covering a full real-estate cycle
  (2015-2021 boom, post-COVID peak, 2022-2024 rate shock, 2025-2026 stabilization).
- Exact 14-char `id_parcelle` keys allow direct joining with Etalab Cadastre (Lambert-93
  geometries), BDNB (building attributes), and GPU (PLU zoning).
"""

from __future__ import annotations

import gzip
import io
import logging
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl
import requests

from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)

# Mapping from official DGFiP French headers to clean snake_case column names
DGFIP_COLUMN_MAP: dict[str, str] = {
    "No disposition": "no_disposition",
    "Date mutation": "date_mutation",
    "Nature mutation": "nature_mutation",
    "Valeur fonciere": "valeur_fonciere",
    "No voie": "no_voie",
    "B/T/Q": "btq",
    "Type de voie": "type_voie",
    "Code voie": "code_voie",
    "Voie": "voie",
    "Code postal": "code_postal",
    "Commune": "commune",
    "Code departement": "code_departement",
    "Code commune": "code_commune_court",
    "Prefixe de section": "prefixe_section",
    "Section": "section",
    "No plan": "no_plan",
    "No Volume": "no_volume",
    "1er lot": "lot1_numero",
    "Surface Carrez du 1er lot": "lot1_surface_carrez",
    "2eme lot": "lot2_numero",
    "Surface Carrez du 2eme lot": "lot2_surface_carrez",
    "3eme lot": "lot3_numero",
    "Surface Carrez du 3eme lot": "lot3_surface_carrez",
    "4eme lot": "lot4_numero",
    "Surface Carrez du 4eme lot": "lot4_surface_carrez",
    "5eme lot": "lot5_numero",
    "Surface Carrez du 5eme lot": "lot5_surface_carrez",
    "Nombre de lots": "nombre_lots",
    "Code type local": "code_type_local",
    "Type local": "type_local",
    "Surface reelle bati": "surface_reelle_bati",
    "Nombre pieces principales": "nombre_pieces_principales",
    "Nature culture": "nature_culture",
    "Nature culture speciale": "nature_culture_speciale",
    "Surface terrain": "surface_terrain",
}


def build_id_parcelle(
    dep: str,
    com: str,
    prefixe: str,
    section: str,
    no_plan: str,
) -> tuple[str | None, str | None, str | None]:
    """Construct official 14-char `id_parcelle`, 10-char `id_section`, and 5-char `code_commune`.

    Example (Paris 2e, section AB, plan 80):
      dep="75", com="102", prefixe="", section="AB", no_plan="80"
      -> id_parcelle="75102000AB0080", id_section="75102000AB", code_commune="75102"
    """
    dep_s = dep.strip().zfill(2) if dep.strip() else ""
    com_s = com.strip().zfill(3) if com.strip() else ""
    if not dep_s or not com_s:
        return None, None, None

    code_commune = f"{dep_s}{com_s}"
    sec_raw = section.strip().upper()
    plan_raw = no_plan.strip()
    if not sec_raw or not plan_raw:
        return None, None, code_commune

    pref_s = (prefixe.strip() or "000").zfill(3)
    sec_s = sec_raw.zfill(2)
    plan_s = plan_raw.zfill(4)
    id_section = f"{code_commune}{pref_s}{sec_s}"
    id_parcelle = f"{id_section}{plan_s}"
    return id_parcelle, id_section, code_commune


def _parse_float(val: str) -> float | None:
    s = val.strip()
    if not s:
        return None
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def _parse_int(val: str) -> int | None:
    s = val.strip()
    if not s:
        return None
    try:
        return int(float(s.replace(",", ".")))
    except ValueError:
        return None


def _iter_text_lines_from_file(path: Path) -> Iterator[str]:
    """Yield decoded text lines from .txt, .txt.gz, or .txt.zip."""
    name = path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield from f
    elif name.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not txt_names:
                raise ValueError(f"No .txt file inside zip archive {path}")
            with (
                zf.open(txt_names[0], "r") as member,
                io.TextIOWrapper(member, encoding="utf-8", errors="replace") as f,
            ):
                yield from f
    else:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            yield from f


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
    """Download a file atomically via a .part temporary file."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "lvt-idf/0.1"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def parse_dgfip_lines_to_idf_df(
    lines: Iterable[str],
    vintage: str,
    target_departments: set[str],
) -> tuple[pl.DataFrame, int]:
    """Parse raw DGFiP pipe-delimited lines, assign contiguous `id_mutation`, and filter to IDF.

    Contiguous mutation assignment follows the official Etalab geo-dvf convention:
    in DGFiP files, rows belonging to the same disposition/mutation appear consecutively
    and share `(date_mutation, nature_mutation, no_disposition, valeur_fonciere)`.
    Tracking changes over the *full* stream before filtering guarantees no accidental
    merging of distinct mutations.
    """
    it = iter(lines)
    header_line = next(it).rstrip("\r\n")
    headers = header_line.split("|")
    idx = {h: i for i, h in enumerate(headers)}

    required = [
        "Date mutation",
        "Nature mutation",
        "No disposition",
        "Valeur fonciere",
        "Code departement",
        "Code commune",
        "Prefixe de section",
        "Section",
        "No plan",
    ]
    missing = [c for c in required if c not in idx]
    if missing:
        raise ValueError(f"Missing expected DGFiP columns in {vintage}: {missing}")

    i_date = idx["Date mutation"]
    i_nat = idx["Nature mutation"]
    i_disp = idx["No disposition"]
    i_val = idx["Valeur fonciere"]
    i_dep = idx["Code departement"]
    i_com = idx["Code commune"]
    i_pref = idx["Prefixe de section"]
    i_sec = idx["Section"]
    i_plan = idx["No plan"]

    # Optional columns mapped cleanly
    def g(parts: list[str], col: str) -> str:
        pos = idx.get(col)
        if pos is None or pos >= len(parts):
            return ""
        return parts[pos]

    records: dict[str, list] = {
        "vintage": [],
        "id_mutation": [],
        "no_disposition": [],
        "date_mutation": [],
        "nature_mutation": [],
        "valeur_fonciere": [],
        "code_departement": [],
        "code_commune": [],
        "commune": [],
        "code_postal": [],
        "no_voie": [],
        "btq": [],
        "type_voie": [],
        "code_voie": [],
        "voie": [],
        "id_parcelle": [],
        "id_section": [],
        "no_volume": [],
        "lot1_numero": [],
        "lot1_surface_carrez": [],
        "lot2_numero": [],
        "lot2_surface_carrez": [],
        "lot3_numero": [],
        "lot3_surface_carrez": [],
        "lot4_numero": [],
        "lot4_surface_carrez": [],
        "lot5_numero": [],
        "lot5_surface_carrez": [],
        "nombre_lots": [],
        "code_type_local": [],
        "type_local": [],
        "surface_reelle_bati": [],
        "nombre_pieces_principales": [],
        "nature_culture": [],
        "nature_culture_speciale": [],
        "surface_terrain": [],
    }

    prev_mut_key: tuple[str, str, str, str, str] | None = None
    mut_seq = 0
    total_france_rows = 0

    for raw_line in it:
        total_france_rows += 1
        parts = raw_line.rstrip("\r\n").split("|")
        if len(parts) <= i_plan:
            continue

        dep_raw = parts[i_dep].strip()
        dep_norm = dep_raw.zfill(2) if dep_raw.isdigit() else dep_raw

        mut_key = (
            dep_norm,
            parts[i_date],
            parts[i_nat],
            parts[i_disp],
            parts[i_val],
        )
        if mut_key != prev_mut_key:
            mut_seq += 1
            prev_mut_key = mut_key

        if dep_norm not in target_departments:
            continue

        id_parcelle, id_section, code_commune = build_id_parcelle(
            dep_norm,
            parts[i_com],
            parts[i_pref],
            parts[i_sec],
            parts[i_plan],
        )

        records["vintage"].append(vintage)
        records["id_mutation"].append(f"{vintage}-{mut_seq:07d}")
        records["no_disposition"].append(parts[i_disp].strip())
        records["date_mutation"].append(parts[i_date].strip())
        records["nature_mutation"].append(parts[i_nat].strip())
        records["valeur_fonciere"].append(_parse_float(parts[i_val]))
        records["code_departement"].append(dep_norm)
        records["code_commune"].append(code_commune)
        records["commune"].append(g(parts, "Commune").strip() or None)
        records["code_postal"].append(g(parts, "Code postal").strip().zfill(5) if g(parts, "Code postal").strip() else None)
        records["no_voie"].append(g(parts, "No voie").strip() or None)
        records["btq"].append(g(parts, "B/T/Q").strip() or None)
        records["type_voie"].append(g(parts, "Type de voie").strip() or None)
        records["code_voie"].append(g(parts, "Code voie").strip() or None)
        records["voie"].append(g(parts, "Voie").strip() or None)
        records["id_parcelle"].append(id_parcelle)
        records["id_section"].append(id_section)
        records["no_volume"].append(g(parts, "No Volume").strip() or None)
        records["lot1_numero"].append(g(parts, "1er lot").strip() or None)
        records["lot1_surface_carrez"].append(_parse_float(g(parts, "Surface Carrez du 1er lot")))
        records["lot2_numero"].append(g(parts, "2eme lot").strip() or None)
        records["lot2_surface_carrez"].append(_parse_float(g(parts, "Surface Carrez du 2eme lot")))
        records["lot3_numero"].append(g(parts, "3eme lot").strip() or None)
        records["lot3_surface_carrez"].append(_parse_float(g(parts, "Surface Carrez du 3eme lot")))
        records["lot4_numero"].append(g(parts, "4eme lot").strip() or None)
        records["lot4_surface_carrez"].append(_parse_float(g(parts, "Surface Carrez du 4eme lot")))
        records["lot5_numero"].append(g(parts, "5eme lot").strip() or None)
        records["lot5_surface_carrez"].append(_parse_float(g(parts, "Surface Carrez du 5eme lot")))
        records["nombre_lots"].append(_parse_int(g(parts, "Nombre de lots")))
        records["code_type_local"].append(g(parts, "Code type local").strip() or None)
        records["type_local"].append(g(parts, "Type local").strip() or None)
        records["surface_reelle_bati"].append(_parse_float(g(parts, "Surface reelle bati")))
        records["nombre_pieces_principales"].append(_parse_int(g(parts, "Nombre pieces principales")))
        records["nature_culture"].append(g(parts, "Nature culture").strip() or None)
        records["nature_culture_speciale"].append(g(parts, "Nature culture speciale").strip() or None)
        records["surface_terrain"].append(_parse_float(g(parts, "Surface terrain")))

    schema = {
        "vintage": pl.Utf8,
        "id_mutation": pl.Utf8,
        "no_disposition": pl.Utf8,
        "date_mutation": pl.Utf8,
        "nature_mutation": pl.Utf8,
        "valeur_fonciere": pl.Float64,
        "code_departement": pl.Utf8,
        "code_commune": pl.Utf8,
        "commune": pl.Utf8,
        "code_postal": pl.Utf8,
        "no_voie": pl.Utf8,
        "btq": pl.Utf8,
        "type_voie": pl.Utf8,
        "code_voie": pl.Utf8,
        "voie": pl.Utf8,
        "id_parcelle": pl.Utf8,
        "id_section": pl.Utf8,
        "no_volume": pl.Utf8,
        "lot1_numero": pl.Utf8,
        "lot1_surface_carrez": pl.Float64,
        "lot2_numero": pl.Utf8,
        "lot2_surface_carrez": pl.Float64,
        "lot3_numero": pl.Utf8,
        "lot3_surface_carrez": pl.Float64,
        "lot4_numero": pl.Utf8,
        "lot4_surface_carrez": pl.Float64,
        "lot5_numero": pl.Utf8,
        "lot5_surface_carrez": pl.Float64,
        "nombre_lots": pl.Int32,
        "code_type_local": pl.Utf8,
        "type_local": pl.Utf8,
        "surface_reelle_bati": pl.Float64,
        "nombre_pieces_principales": pl.Int32,
        "nature_culture": pl.Utf8,
        "nature_culture_speciale": pl.Utf8,
        "surface_terrain": pl.Float64,
    }
    df = pl.DataFrame(records, schema=schema)
    df = df.with_columns(
        pl.col("date_mutation").str.strptime(pl.Date, format="%d/%m/%Y", strict=False)
    )
    return df, total_france_rows


def ingest_dvf_idf(
    cfg: ProjectConfig,
    vintages: list[str] | None = None,
    force: bool = False,
    keep_raw_files: bool = False,
) -> list[Path]:
    """Download each DGFiP vintage, extract IDF rows to Parquet, and optionally drop huge raw txt files."""
    raw_dir = cfg.path("raw_dvf")
    interim_dir = cfg.path("interim")
    target_deps = set(cfg.departments)
    sources = cfg.dvf_sources
    selected = vintages if vintages is not None else list(sources.keys())

    out_paths: list[Path] = []
    for vintage in selected:
        url = sources[vintage]
        out_parquet = interim_dir / f"dvf_idf_raw_{vintage}.parquet"
        if out_parquet.exists() and not force:
            logger.info("Skipping %s (already exists: %s)", vintage, out_parquet)
            out_paths.append(out_parquet)
            continue

        filename = Path(url).name
        raw_path = raw_dir / f"{vintage}_{filename}"
        download_file(url, raw_path)

        logger.info("Parsing %s (%s) for IDF departments %s...", vintage, raw_path.name, sorted(target_deps))
        df_idf, total_fr = parse_dgfip_lines_to_idf_df(
            _iter_text_lines_from_file(raw_path),
            vintage=vintage,
            target_departments=target_deps,
        )
        df_idf.write_parquet(out_parquet, compression="zstd")
        logger.info(
            "Saved %s: %s IDF rows (from %s France rows, %.1f MB parquet)",
            vintage,
            f"{df_idf.height:,}",
            f"{total_fr:,}",
            out_parquet.stat().st_size / 1e6,
        )
        if not keep_raw_files and raw_path.exists():
            raw_path.unlink()
        out_paths.append(out_parquet)

    return out_paths
