"""Phase 8A — Longitudinal Separation: Macro-Financial Cycle (Prices vs Rents & Borrowing Capacity)
vs Real Neighborhood Quality Appreciation (Grand Paris Express / Metro 4, 11, 14 Staggered DiD).

Zero circularity: ALL price and rent series are directly observed (NO M3 model output, NO 1/0.48 identity!):
1. Non-Circular Macro Cycle Decomposition (2014Q1–2026Q2):
   - Pure observed bare-land TAB hedonic quarterly index (commune FE + lot surface + PLU controls),
   - Observed repeat-sales houses index (same parcel, ±5% surface, excluding Sit@del permits between sales),
   - Observed repeat-sales apartments index (exact DVF id_parcelle + lot1_numero + surface ±3%),
   - Official INSEE IRL quarterly rent index (001515333) + Official ANIL/DHUP Carte des Loyers IDF
     communal market rents (2018, 2022, 2023, 2024),
   - 20-year mortgage borrowing-capacity annuity index from French MIR mortgage rates,
   - Implied Price-to-Rent capitalization multiple M_t = P_t / R_t.
2. Staggered Event-Study & DiD on Newly Opened Suburban Metro / Grand Paris Express Stations (2020–2024):
   - Cohort 1 (2020Q4, M14 North): Saint-Ouen, Mairie de Saint-Ouen
   - Cohort 2 (2022Q1, M4 South): Barbara, Bagneux - Lucie Aubrac
   - Cohort 3 (2024Q2, M11 East & M14 South/North GPE): Serge Gainsbourg, Romainville - Carnot,
     Montreuil - Hôpital, La Dhuys, Coteaux Beauclair, Rosny-Bois-Perrier, Hôpital Bicêtre,
     L'Haÿ-les-Roses, Chevilly-Larue, Thiais - Orly, Saint-Denis Pleyel, Villejuif - Gustave Roussy
   - Treated ring (0–600 m) vs Matched same-corridor control ring (900–2,000 m),
   - 250 m spatial fixed effects + Cohort × Quarter fixed effects (completely purging macro ECB rate shock!),
   - Sun-Abraham cohort-weighted event study + cohort-by-cohort estimates + raw vs macro-purged contrast!
3. Fiscal LVT Cyclical Stability Design:
   - Compares 2014–2026 revenue volatility of a fixed-rate Market-Price LVT vs a Rate-Neutralized /
     Rental-Value LVT (and shows how the relative-share base captures real GPE appreciation even in a rate crash).
"""

from __future__ import annotations

import csv
import io
import json
import logging
import ssl
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy.spatial import cKDTree

from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)

# Official open-data ANIL / DHUP "Carte des Loyers" URLs (app & mai, 2018, 2022, 2023, 2024)
ANIL_RENT_URLS = {
    2018: {
        "app": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2018/20201203-114600/indicateurs-loyers-appartements.csv",
        "mai": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2018/20201203-114457/indicateurs-loyers-maisons.csv",
    },
    2022: {
        "app": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2022/20221216-153948/pred-app-mef-dhup.csv",
        "mai": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2022/20221216-154025/pred-mai-mef-dhup.csv",
    },
    2023: {
        "app": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2023/20240115-134743/pred-app-mef-dhup.csv",
        "mai": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2023/20240115-134640/pred-mai-mef-dhup.csv",
    },
    2024: {
        "app": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2024/20241205-153050/pred-app-mef-dhup.csv",
        "mai": "https://static.data.gouv.fr/resources/carte-des-loyers-indicateurs-de-loyers-dannonce-par-commune-en-2024/20241205-145700/pred-mai-mef-dhup.csv",
    },
}

# Newly opened outer-Paris / Petite Couronne Metro & Grand Paris Express stations (2020–2025)
# Format: (station_substr, res_com, cohort_label, open_year_float, open_quarter_idx)
# Note: open_year_float uses exact opening month (e.g. Dec 2020 = 2020.95, Jan 2022 = 2022.04, June 2024 = 2024.48)
GPE_NEW_STATIONS = [
    # Cohort 1: Metro 14 North (Dec 14, 2020) — Saint-Ouen (newly connected to M14)
    ("Saint-Ouen", "METRO 14", "M14_Nord_2020", 2020.95),
    ("Mairie de Saint-Ouen", "METRO 14", "M14_Nord_2020", 2020.95),
    # Porte de Clichy (Paris 17e) opened the same day and lies < 650 m from Clichy (92) sales:
    # omitting it would put treated Clichy sales in the control ring (audit fix, Phase 8 rev.).
    ("Porte de Clichy", "METRO 14", "M14_Nord_2020", 2020.95),
    # Cohort 2: Metro 4 South (Jan 13, 2022 — right before ECB rate hike!)
    ("Barbara", "METRO 4", "M4_Sud_2022", 2022.04),
    ("Bagneux - Lucie Aubrac", "METRO 4", "M4_Sud_2022", 2022.04),
    # Cohort 3A: Metro 11 East (June 13, 2024 — right inside 2022–2025 rate crash!)
    ("Serge Gainsbourg", "METRO 11", "M11_Est_2024", 2024.45),
    ("Romainville - Carnot", "METRO 11", "M11_Est_2024", 2024.45),
    ("Montreuil - Hôpital", "METRO 11", "M11_Est_2024", 2024.45),
    ("La Dhuys", "METRO 11", "M11_Est_2024", 2024.45),
    ("Coteaux Beauclair", "METRO 11", "M11_Est_2024", 2024.45),
    ("Rosny-Bois-Perrier", "METRO 11", "M11_Est_2024", 2024.45),
    # Cohort 3B: Metro 14 South / Saint-Denis Pleyel GPE (June 24, 2024)
    ("Hôpital Bicêtre", "METRO 14", "M14_GPE_2024", 2024.48),
    ("L’Haÿ-les-Roses", "METRO 14", "M14_GPE_2024", 2024.48),
    ("Chevilly-Larue", "METRO 14", "M14_GPE_2024", 2024.48),
    ("Thiais - Orly", "METRO 14", "M14_GPE_2024", 2024.48),
    ("Saint-Denis Pleyel", "METRO 14", "M14_GPE_2024", 2024.48),
    # Villejuif–Gustave Roussy (M14) opened with the southern extension on 24 June 2024
    # (the 2025.05 date used in the first Phase 8A run was wrong).
    ("Villejuif - Gustave Roussy", "METRO 14", "M14_GPE_2024", 2024.48),
    # Maison Blanche (Paris 13e) opened 24 June 2024, < 650 m from Le Kremlin-Bicêtre / Gentilly sales.
    ("Maison Blanche", "METRO 14", "M14_GPE_2024", 2024.48),
]


def _ssl_ctx() -> ssl.SSLContext:
    return ssl.create_default_context()


def compute_borrowing_capacity_index(
    annual_rate_pct: np.ndarray,
    term_years: int = 20,
    base_idx: int = 0,
) -> np.ndarray:
    """20-year constant-payment mortgage borrowing capacity index (normalized to base_idx = 100).

    For a fixed monthly payment M, max loan = M * (1 - (1 + r_m)^(-N)) / r_m.
    Purely financial purchasing-power multiplier driven by mortgage interest rates!
    """
    r_m = np.maximum(annual_rate_pct, 0.05) / 100.0 / 12.0
    n_m = term_years * 12
    annuity = (1.0 - (1.0 + r_m) ** (-n_m)) / r_m
    return 100.0 * annuity / annuity[base_idx]


# ---------------------------------------------------------------------------
# 1. Official Open-Data Rents (INSEE IRL + ANIL Carte des Loyers IDF)
# ---------------------------------------------------------------------------


def fetch_insee_irl_quarterly(interim_dir: Path, force: bool = False) -> pl.DataFrame:
    """Download INSEE BDM official quarterly IRL (001515333, 2014Q1–2026Q2)."""
    out_p = interim_dir / "insee_irl_quarterly.parquet"
    if out_p.exists() and not force:
        return pl.read_parquet(out_p)

    url = "https://bdm.insee.fr/series/sdmx/data/SERIES_BDM/001515333?startPeriod=2014"
    req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
    with urllib.request.urlopen(req, timeout=20, context=_ssl_ctx()) as r:
        root = ET.fromstring(r.read())

    rows = []
    for el in root.iter():
        if el.tag.endswith("Obs"):
            tp = el.attrib.get("TIME_PERIOD", "")
            val = el.attrib.get("OBS_VALUE", "")
            if tp and val:
                q_str = tp.replace("-", "")  # 2020-Q1 -> 2020Q1
                rows.append({"quarter": q_str, "irl": float(val)})
    df = pl.DataFrame(rows).sort("quarter")
    df.write_parquet(out_p, compression="zstd")
    logger.info("Saved INSEE IRL quarterly (%d obs) -> %s", df.height, out_p)
    return df


def fetch_insee_cpi_quarterly(interim_dir: Path, force: bool = False) -> pl.DataFrame:
    """Download INSEE monthly CPI (IPC ensemble des ménages, France, idbank 001759970) -> quarterly mean.

    Used to deflate the IRL and ANIL rents: the IRL is the *legal rent-revision index* (built on
    CPI excluding tobacco and rents, capped at 3.5 % between 2022Q3 and 2024Q1), not a market rent.
    """
    out_p = interim_dir / "insee_cpi_quarterly.parquet"
    if out_p.exists() and not force:
        return pl.read_parquet(out_p)
    url = "https://bdm.insee.fr/series/sdmx/data/SERIES_BDM/001759970?startPeriod=2014-01"
    req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
    with urllib.request.urlopen(req, timeout=20, context=_ssl_ctx()) as r:
        root = ET.fromstring(r.read())
    rows = []
    for el in root.iter():
        if el.tag.endswith("Obs"):
            tp = el.attrib.get("TIME_PERIOD", "")
            val = el.attrib.get("OBS_VALUE", "")
            if tp and val:
                y, mth = int(tp[:4]), int(tp[5:7])
                rows.append({"quarter": f"{y}Q{(mth - 1) // 3 + 1}", "cpi": float(val)})
    df = pl.DataFrame(rows).group_by("quarter").agg(pl.col("cpi").mean()).sort("quarter")
    df.write_parquet(out_p)
    return df


def run_gpe_inference_robustness(df: pl.DataFrame, n_boot: int = 4999) -> dict[str, Any]:
    """Few-cluster inference & pre-trend robustness for the stacked GPE event study (audit revision).

    - Station-clustered CR1 SEs and restricted wild cluster bootstrap (Webb weights) — the 250 m cell
      clustering of the first run ignores within-corridor spatial correlation (t roughly halves).
    - Linear extrapolation of pre-period event-study coefficients (Rambachan–Roth M = 0 case),
      fitted on k in [-6, -4] (anticipation-robust) and on k in [-6, -1].
    - Pooled DiD with cohort-specific treated linear trends over the full window (conservative:
      absorbs part of any dynamic effect).
    - Leave-out Saint-Denis Pleyel (Olympic Village / JOP 2024 investments) and apartments-only.
    """
    from lvt_idf.analysis.did_inference import (
        cluster_ols,
        pretrend_extrapolation,
        wild_cluster_bootstrap,
    )

    def _design(d: pl.DataFrame, extra_trend: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        d = d.with_columns((pl.col("cohort") + "_" + pl.col("quarter")).alias("_cq"))
        tr = d["treated"].to_numpy().astype(np.float64)
        ry = np.clip(d["rel_year"].to_numpy(), -6, 3)
        cols = [tr * ((ry >= -3) & (ry <= -1)), tr * (ry >= 0)]
        names = ["anticipation_m3_m1", "post_opening"]
        if extra_trend:
            coh = d["cohort"].to_numpy()
            for c in np.unique(coh):
                cols.append(tr * (coh == c) * d["rel_year"].to_numpy())
                names.append(f"trend_{c}")
        ctrl = [
            np.log(np.maximum(d["surface_bati_residentiel"].fill_null(50.0).to_numpy(), 9.0)),
            (d["segment"] == "maison_simple").cast(pl.Float64).to_numpy(),
            d["nb_pieces"].fill_null(3.0).to_numpy(),
            (d["annee_construction_best"].fill_null(1975.0).to_numpy() - 1975.0) / 50.0,
        ]
        X = np.column_stack(cols + ctrl)
        _, ci, cn = np.unique(d["cell_250m"].to_numpy(), return_inverse=True, return_counts=True)
        _, qi, qn = np.unique(d["_cq"].to_numpy(), return_inverse=True, return_counts=True)

        def dm(v: np.ndarray) -> np.ndarray:
            z = v.astype(np.float64).copy()
            for _ in range(40):
                z -= (np.bincount(ci, weights=z) / cn)[ci]
                z -= (np.bincount(qi, weights=z) / qn)[qi]
            return z

        Xd = np.column_stack([dm(X[:, j]) for j in range(X.shape[1])])
        return Xd, dm(d["log_pm2"].to_numpy()), d["nearest_station"].to_numpy(), names

    def _pct(b: float) -> float:
        return round(100.0 * (np.exp(b) - 1.0), 2)

    def _pooled(d: pl.DataFrame, label: str, extra_trend: bool = False) -> dict[str, Any]:
        Xd, yd, st, _names = _design(d, extra_trend)
        cell = cluster_ols(Xd, yd, d["cell_250m"].to_numpy())
        stc = cluster_ols(Xd, yd, st)
        wb_post = wild_cluster_bootstrap(Xd, yd, st, j=1, n_boot=n_boot)
        wb_ant = wild_cluster_bootstrap(Xd, yd, st, j=0, n_boot=n_boot)
        return {
            "label": label,
            "n_sales": len(yd),
            "n_stations": int(stc.n_clusters),
            "anticipation_pct": _pct(float(stc.beta[0])),
            "anticipation_t_station": round(float(stc.t[0]), 2),
            "anticipation_p_wild_station": wb_ant["p_wild"],
            "post_pct": _pct(float(stc.beta[1])),
            "post_t_cell250": round(float(cell.t[1]), 2),
            "post_t_station": round(float(stc.t[1]), 2),
            "post_p_wild_station": wb_post["p_wild"],
        }

    out: dict[str, Any] = {"pooled": []}
    no_pleyel = df.filter(pl.col("nearest_station") != "Saint-Denis Pleyel")
    out["pooled"].append(_pooled(df, "Toutes stations (liste corrigée)"))
    out["pooled"].append(_pooled(df, "+ tendance linéaire traités × cohorte (fenêtre entière)", extra_trend=True))
    out["pooled"].append(_pooled(no_pleyel, "Sans Saint-Denis Pleyel (village olympique)"))
    out["pooled"].append(_pooled(no_pleyel, "Sans Pleyel + tendance linéaire", extra_trend=True))
    out["pooled"].append(_pooled(df.filter(pl.col("segment") == "appartement_simple"), "Appartements seuls"))
    out["by_cohort"] = []
    for coh in ["M14_Nord_2020", "M4_Sud_2022", "M11_Est_2024", "M14_GPE_2024"]:
        sub = df.filter(pl.col("cohort") == coh)
        if sub.height >= 500 and sub["nearest_station"].n_unique() >= 2:
            out["by_cohort"].append(_pooled(sub, coh))

    # Event study with station-clustered covariance + pre-trend extrapolation
    d = df.with_columns((pl.col("cohort") + "_" + pl.col("quarter")).alias("_cq"))
    tr = d["treated"].to_numpy().astype(np.float64)
    ry = np.clip(d["rel_year"].to_numpy(), -6, 3)
    ref_k = -4
    ks = [k for k in range(-6, 4) if k != ref_k]
    Xd_ctrl, yd, st, _ = _design(df, False)
    _, ci, cn = np.unique(d["cell_250m"].to_numpy(), return_inverse=True, return_counts=True)
    _, qi, qn = np.unique(d["_cq"].to_numpy(), return_inverse=True, return_counts=True)

    def dm(v: np.ndarray) -> np.ndarray:
        z = v.astype(np.float64).copy()
        for _ in range(40):
            z -= (np.bincount(ci, weights=z) / cn)[ci]
            z -= (np.bincount(qi, weights=z) / qn)[qi]
        return z

    es_cols = np.column_stack([dm(tr * (ry == k)) for k in ks])
    X_es = np.column_stack([es_cols, Xd_ctrl[:, 2:]])
    es = cluster_ols(X_es, yd, st)
    coefs = es.beta[: len(ks)]
    vc = es.vcov[: len(ks), : len(ks)]
    out["event_study_station_clustered"] = [
        {"rel_year": k, "coef": round(float(coefs[i]), 4), "se_station": round(float(np.sqrt(vc[i, i])), 4)} for i, k in enumerate(ks)
    ]
    post = [0, 1, 2, 3]
    ext = {}
    for lbl, pre in [("pre_k_-6_to_-4", [-6, -5]), ("pre_k_-6_to_-1", [-6, -5, -3, -2, -1])]:
        r = pretrend_extrapolation(ks, coefs, vc, pre_ks=pre, post_ks=post, ref_k=ref_k)
        ext[lbl] = {
            "post_avg_minus_trend_pct": _pct(r["estimate"]),
            "se_log": round(r["se"], 4),
            "t_station": round(r["t"], 2),
            "pre_slope_pct_per_year": round(100.0 * r["pre_slope_per_year"], 2),
        }
    raw_post = float(np.mean([coefs[ks.index(k)] for k in post]))
    out["pretrend_extrapolation"] = {"post_avg_raw_pct": _pct(raw_post), **ext}
    return out


def fetch_anil_carte_loyers_idf(interim_dir: Path, force: bool = False) -> pl.DataFrame:
    """Download ANIL/DHUP official communal market rents for IDF (2018, 2022, 2023, 2024)."""
    out_p = interim_dir / "anil_carte_loyers_idf.parquet"
    if out_p.exists() and not force:
        return pl.read_parquet(out_p)

    idf_deps = {"75", "77", "78", "91", "92", "93", "94", "95"}
    all_rows: list[dict[str, Any]] = []

    for yr, urls in ANIL_RENT_URLS.items():
        for seg, url in urls.items():
            logger.info("Fetching ANIL Carte des Loyers %d (%s)...", yr, seg)
            req = urllib.request.Request(url, headers={"User-Agent": "lvt-idf-research/1.0"})
            with urllib.request.urlopen(req, timeout=30, context=_ssl_ctx()) as resp:
                raw = resp.read()
            text = raw.decode("latin-1", errors="replace")
            # Detect delimiter (';' or ',')
            first_line = text.splitlines()[0]
            delim = ";" if first_line.count(";") >= first_line.count(",") else ","
            reader = csv.DictReader(io.StringIO(text), delimiter=delim)
            for row in reader:
                row_l = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
                dep = (row_l.get("dep") or row_l.get("insee_c", "")[:2]).zfill(2)
                if dep not in idf_deps:
                    continue
                comm = row_l.get("insee_c") or row_l.get("insee") or ""
                loyer_s = row_l.get("loypredm2") or ""
                if not loyer_s:
                    continue
                try:
                    loyer = float(loyer_s.replace(",", "."))
                except ValueError:
                    continue
                nbobs_s = row_l.get("nbobs_com") or row_l.get("nbobs_mail") or "1"
                try:
                    nbobs = float(nbobs_s.replace(",", "."))
                except ValueError:
                    nbobs = 1.0
                all_rows.append(
                    {
                        "annee": yr,
                        "segment_loyer": seg,
                        "code_departement": dep,
                        "code_commune": comm,
                        "loyer_m2": loyer,
                        "nb_obs": nbobs,
                    }
                )

    df = pl.DataFrame(all_rows)
    df.write_parquet(out_p, compression="zstd")
    logger.info("Saved ANIL Carte des Loyers IDF (%d commune-year-segment rows) -> %s", df.height, out_p)
    return df


# ---------------------------------------------------------------------------
# 2. Non-Circular Observed Quarterly Price Indices (TAB, Repeat-Sales Houses, Exact-Lot Repeat-Sales Appts)
# ---------------------------------------------------------------------------


def _build_observed_tab_hedonic_index(panel: pl.DataFrame) -> pl.DataFrame:
    """Pure observed bare-land TAB quarterly index (commune FE + log surface + PLU + quarter FE, ZERO M3!)."""
    tab = panel.filter(
        pl.col("segment").is_in(["tab_explicite", "terrain_nu_urbain"])
        & pl.col("prix_m2_terrain").is_between(5.0, 20000.0)
        & pl.col("surface_terrain_dvf").is_between(50.0, 20000.0)
        & pl.col("code_commune").is_not_null()
    ).with_columns(
        (pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter"),
        pl.col("prix_m2_terrain").log().alias("log_pm2"),
        pl.col("surface_terrain_dvf").log().alias("log_surf"),
    )

    qs = sorted(tab["quarter"].unique().to_list())
    base_q = "2020Q1" if "2020Q1" in qs else qs[len(qs) // 2]
    q_cols = [q for q in qs if q != base_q]

    # Exact within-commune demeaning (Frisch-Waugh-Lovell) for fast commune FE
    y = tab["log_pm2"].to_numpy()
    comm = tab["code_commune"].to_numpy()
    _, inv, cnts = np.unique(comm, return_inverse=True, return_counts=True)
    keep = cnts[inv] >= 5
    tab = tab.filter(pl.Series(keep))
    y = tab["log_pm2"].to_numpy()
    comm = tab["code_commune"].to_numpy()
    _, inv, cnts = np.unique(comm, return_inverse=True, return_counts=True)

    q_arr = tab["quarter"].to_numpy()
    X_list = [
        tab["log_surf"].to_numpy(),
        (tab["plu_typezone"].fill_null("U") == "U").cast(pl.Float64).to_numpy(),
        tab["is_mono_parcelle"].fill_null(True).cast(pl.Float64).to_numpy(),
    ]
    for q in q_cols:
        X_list.append((q_arr == q).astype(np.float64))
    X = np.column_stack(X_list)

    # Demean y and X by commune
    y_dm = y - (np.bincount(inv, weights=y) / cnts)[inv]
    X_dm = X.copy()
    for j in range(X_dm.shape[1]):
        X_dm[:, j] = X_dm[:, j] - (np.bincount(inv, weights=X_dm[:, j]) / cnts)[inv]

    beta, *_ = np.linalg.lstsq(X_dm, y_dm, rcond=None)
    q_coefs = {base_q: 0.0}
    for j, q in enumerate(q_cols):
        q_coefs[q] = float(beta[3 + j])

    return pl.DataFrame(
        {"quarter": qs, "tab_hedonic_idx": [100.0 * float(np.exp(q_coefs[q])) for q in qs]}
    )


def _build_bmn_repeat_sales_index(
    pairs_df: pl.DataFrame,
    q1_col: str,
    q2_col: str,
    dlogp_col: str,
    out_col: str,
) -> pl.DataFrame:
    """Standard Bailey-Muth-Nourse (1963) repeat-sales log index normalized to 2020Q1 = 100."""
    qs = sorted(set(pairs_df[q1_col].to_list()) | set(pairs_df[q2_col].to_list()))
    base_q = "2020Q1" if "2020Q1" in qs else qs[len(qs) // 2]
    q_cols = [q for q in qs if q != base_q]
    q_to_j = {q: j for j, q in enumerate(q_cols)}

    n = pairs_df.height
    p = len(q_cols)
    X = np.zeros((n, p), dtype=np.float64)
    q1s = pairs_df[q1_col].to_list()
    q2s = pairs_df[q2_col].to_list()
    for i in range(n):
        if q2s[i] in q_to_j:
            X[i, q_to_j[q2s[i]]] += 1.0
        if q1s[i] in q_to_j:
            X[i, q_to_j[q1s[i]]] -= 1.0

    y = pairs_df[dlogp_col].to_numpy()
    # Ridge tiny stability for sparse early/late quarters
    xtx = X.T @ X + 1e-4 * np.eye(p)
    beta = np.linalg.solve(xtx, X.T @ y)
    coefs = {base_q: 0.0}
    for j, q in enumerate(q_cols):
        coefs[q] = float(beta[j])
    return pl.DataFrame({"quarter": qs, out_col: [100.0 * float(np.exp(coefs[q])) for q in qs]})


def build_exact_lot_repeat_sales_pairs(
    interim_dir: Path,
    pc_df: pl.DataFrame,
    deps: list[str] | None = None,
) -> pl.DataFrame:
    """Build exact same-apartment repeat-sales pairs directly from raw DVF using (id_parcelle, lot1_numero).

    Eliminates the Phase 6 referee critique: strictly matches the EXACT SAME condo lot (lot1_numero),
    single-unit residential sale (1 appartement, 0 maison, 0 local pro), surface_reelle_bati ±3%,
    >= 180 days apart, and excludes parcels with Sit@del permits between the two sales!
    """
    raw_files = sorted(interim_dir.glob("dvf_idf_raw_*.parquet"))
    logger.info("Scanning %d raw DVF files for exact same-lot apartment repeat sales...", len(raw_files))
    frames = []
    for fp in raw_files:
        df = pl.read_parquet(
            fp,
            columns=[
                "date_mutation",
                "nature_mutation",
                "valeur_fonciere",
                "code_departement",
                "code_commune",
                "id_parcelle",
                "lot1_numero",
                "lot2_numero",
                "type_local",
                "surface_reelle_bati",
            ],
        )
        if deps:
            df = df.filter(pl.col("code_departement").is_in(deps))
        # Aggregate per mutation to keep ONLY clean mono-apartment, mono-parcel sales with non-null lot1_numero
        df = df.filter(
            (pl.col("nature_mutation") == "Vente")
            & pl.col("valeur_fonciere").is_between(30_000.0, 15_000_000.0)
            & pl.col("id_parcelle").is_not_null()
        )
        # Group by (date_mutation, valeur_fonciere, id_parcelle) to isolate mono-apartment transactions cleanly
        agg = (
            df.group_by(["date_mutation", "valeur_fonciere", "code_departement", "code_commune", "id_parcelle"])
            .agg(
                (pl.col("type_local") == "Appartement").sum().alias("n_app"),
                (pl.col("type_local") == "Maison").sum().alias("n_mai"),
                (pl.col("type_local").str.contains("industriel|commercial").fill_null(False)).sum().alias("n_pro"),
                pl.col("surface_reelle_bati").filter(pl.col("type_local") == "Appartement").first().alias("surf"),
                pl.col("lot1_numero").filter(pl.col("type_local") == "Appartement").drop_nulls().first().alias("lot1"),
            )
            .filter(
                (pl.col("n_app") == 1)
                & (pl.col("n_mai") == 0)
                & (pl.col("n_pro") == 0)
                & pl.col("surf").is_between(10.0, 350.0)
                & pl.col("lot1").is_not_null()
                & (pl.col("lot1").cast(pl.Utf8).str.strip_chars() != "")
            )
            .select(
                [
                    "date_mutation",
                    "valeur_fonciere",
                    "code_departement",
                    "code_commune",
                    "id_parcelle",
                    pl.col("lot1").cast(pl.Utf8).str.strip_chars().alias("lot1_numero"),
                    "surf",
                ]
            )
        )
        frames.append(agg)

    all_appts = (
        pl.concat(frames, how="vertical")
        .with_columns(
            (pl.col("valeur_fonciere") / pl.col("surf")).alias("pm2"),
            (
                pl.col("date_mutation").dt.year().cast(pl.Utf8)
                + "Q"
                + pl.col("date_mutation").dt.quarter().cast(pl.Utf8)
            ).alias("quarter"),
        )
        .filter(pl.col("pm2").is_between(1500.0, 45000.0))
        .sort(["id_parcelle", "lot1_numero", "date_mutation"])
    )

    # Exclude parcels with major Sit@del permit during study period (removes renovation/redevelopment flips!)
    pc_pids = pc_df.select("id_parcelle").unique()

    pairs = (
        all_appts.with_columns(
            pl.col("date_mutation").shift(1).over(["id_parcelle", "lot1_numero"]).alias("d1"),
            pl.col("quarter").shift(1).over(["id_parcelle", "lot1_numero"]).alias("q1"),
            pl.col("pm2").shift(1).over(["id_parcelle", "lot1_numero"]).alias("pm2_1"),
            pl.col("surf").shift(1).over(["id_parcelle", "lot1_numero"]).alias("surf1"),
        )
        .filter(pl.col("d1").is_not_null())
        .with_columns(
            (pl.col("date_mutation") - pl.col("d1")).dt.total_days().alias("dt_days"),
            (pl.col("pm2") / pl.col("pm2_1")).log().alias("dlogp"),
            (pl.col("surf") / pl.col("surf1")).alias("s_ratio"),
        )
        .filter(
            (pl.col("dt_days") >= 180)
            & pl.col("s_ratio").is_between(0.97, 1.03)
            & pl.col("dlogp").is_between(-0.7, 0.7)
        )
        .join(pc_pids, on="id_parcelle", how="anti")
        .rename({"date_mutation": "d2", "quarter": "q2"})
    )
    logger.info("Built %d EXACT same-lot apartment repeat-sales pairs (75/92/93/94)!", pairs.height)
    return pairs


def _build_house_repeat_sales_pairs(panel: pl.DataFrame, pc_df: pl.DataFrame) -> pl.DataFrame:
    """Clean same-parcel house repeat-sales pairs (surface ±5%, >=180d, no Sit@del permits)."""
    pc_pids = pc_df.select("id_parcelle").unique()
    h = (
        panel.filter(
            (pl.col("segment") == "maison_simple")
            & pl.col("prix_m2_bati").is_between(800.0, 25000.0)
            & pl.col("surface_bati_maison").is_between(25.0, 450.0)
        )
        .select(["id_parcelle", "date_mutation", "annee", "trimestre", "prix_m2_bati", "surface_bati_maison"])
        .with_columns((pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter"))
        .sort(["id_parcelle", "date_mutation"])
    )
    pairs = (
        h.with_columns(
            pl.col("date_mutation").shift(1).over("id_parcelle").alias("d1"),
            pl.col("quarter").shift(1).over("id_parcelle").alias("q1"),
            pl.col("prix_m2_bati").shift(1).over("id_parcelle").alias("p1"),
            pl.col("surface_bati_maison").shift(1).over("id_parcelle").alias("s1"),
        )
        .filter(pl.col("d1").is_not_null())
        .with_columns(
            (pl.col("date_mutation") - pl.col("d1")).dt.total_days().alias("dt_days"),
            (pl.col("prix_m2_bati") / pl.col("p1")).log().alias("dlogp"),
        )
        .filter(
            (pl.col("dt_days") >= 180)
            & (pl.col("surface_bati_maison") / pl.col("s1")).is_between(0.95, 1.05)
            & pl.col("dlogp").is_between(-0.7, 0.7)
        )
        .join(pc_pids, on="id_parcelle", how="anti")
        .rename({"date_mutation": "d2", "quarter": "q2"})
    )
    return pairs


# ---------------------------------------------------------------------------
# 3. Staggered Event-Study & DiD on Metro / Grand Paris Express Openings (2020–2024)
# ---------------------------------------------------------------------------


def run_gpe_metro_did_study(
    panel: pl.DataFrame,
    gares_path: Path,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Run cohort-by-cohort & stacked event-study DiD around newly opened Metro 4, 11, 14 (GPE) stations.

    Directly tests whether real local infrastructure improvements are cleanly separable from the
    2022–2025 ECB rate crash via macro-purged relative values Delta phi_{i,t} = log P_{it} - gamma_t!
    """
    gares = pl.read_parquet(gares_path)

    # Match exact coordinates of the newly opened stations
    st_records = []
    for name_pat, line, cohort, open_yr in GPE_NEW_STATIONS:
        clean_pat = name_pat.lower().replace("’", "'")
        hits = gares.filter(
            (pl.col("res_com") == line)
            & pl.col("nom_gares").str.replace_all("\u200b", "").str.replace_all("’", "'").str.to_lowercase().str.contains(clean_pat)
        )
        if hits.height > 0:
            r0 = hits.row(0, named=True)
            st_records.append(
                {
                    "station": str(r0["nom_gares"]).replace("\u200b", ""),
                    "line": line,
                    "cohort": cohort,
                    "open_yr": open_yr,
                    "x_l93": float(r0["x_l93"]),
                    "y_l93": float(r0["y_l93"]),
                }
            )
        else:
            logger.warning("GPE station not found in idfm_gares: %s (%s)", name_pat, line)

    st_df = pl.DataFrame(st_records)
    logger.info("Matched %d newly opened Metro/GPE stations across 4 corridors.", st_df.height)

    # Filter observed residential sales (apartments + houses) in Petite Couronne (92, 93, 94)
    # where these 4 suburban extensions opened (2014–2026 S1)
    sales = panel.filter(
        pl.col("code_departement").is_in(["92", "93", "94"])
        & pl.col("segment").is_in(["appartement_simple", "maison_simple"])
        & pl.col("x_l93").is_not_null()
        & pl.col("prix_m2_bati").is_between(1200.0, 20000.0)
    ).select(
        [
            "id_mutation",
            "id_parcelle",
            "code_commune",
            "code_departement",
            "segment",
            "annee",
            "trimestre",
            "x_l93",
            "y_l93",
            "prix_m2_bati",
            "surface_bati_residentiel",
            "nb_pieces",
            "dist_cbd_km",
            "annee_construction_best",
        ]
    )

    sx = sales["x_l93"].to_numpy()
    sy = sales["y_l93"].to_numpy()
    st_xy = np.column_stack([st_df["x_l93"].to_numpy(), st_df["y_l93"].to_numpy()])
    dists, nearest_i = cKDTree(st_xy).query(np.column_stack([sx, sy]), k=1)

    st_names = st_df["station"].to_numpy()
    st_cohorts = st_df["cohort"].to_numpy()
    st_open_yr = st_df["open_yr"].to_numpy()

    # Keep parcels within 2,000 m of a new station, excluding the ambiguous buffer zone [650 m, 900 m]
    # Treated = 0–650 m walking radius; Control = 900–2,000 m in the exact same corridor!
    in_sample = (dists <= 2000.0) & ~((dists > 650.0) & (dists < 900.0))
    df = (
        sales.filter(pl.Series(in_sample))
        .with_columns(
            pl.Series("dist_new_st_m", dists[in_sample]),
            pl.Series("nearest_station", st_names[nearest_i[in_sample]]),
            pl.Series("cohort", st_cohorts[nearest_i[in_sample]]),
            pl.Series("open_yr", st_open_yr[nearest_i[in_sample]]),
        )
        .with_columns(
            (pl.col("dist_new_st_m") <= 650.0).cast(pl.Int32).alias("treated"),
            (pl.col("annee") + (pl.col("trimestre") - 1) / 4.0).alias("t_yr"),
            pl.col("prix_m2_bati").log().alias("log_pm2"),
            (
                (pl.col("x_l93") // 250).cast(pl.Int64).cast(pl.Utf8)
                + "_"
                + (pl.col("y_l93") // 250).cast(pl.Int64).cast(pl.Utf8)
            ).alias("cell_250m"),
            (pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter"),
        )
        .with_columns(
            (pl.col("t_yr") - pl.col("open_yr")).floor().cast(pl.Int32).alias("rel_year"),
            (pl.col("t_yr") >= pl.col("open_yr")).cast(pl.Int32).alias("post_open"),
            # Also capture late construction / pre-opening anticipation (from 2 years before opening onward)
            (pl.col("t_yr") >= (pl.col("open_yr") - 2.0)).cast(pl.Int32).alias("post_or_near_open"),
        )
    )
    logger.info(
        "GPE/Metro DiD sample: %d sales (%d treated <=650m, %d controls 900–2000m) across 4 corridors.",
        df.height,
        int(df["treated"].sum()),
        int((df["treated"] == 0).sum()),
    )

    # ------------------------------------------------------------------
    # A. Cohort-Specific DiD (avoids TWFE negative-weight bias completely!)
    # Spec: log P_{it} = alpha_{cell_250m} + gamma_{quarter} + beta * (Treated_i x Post_t) + X_i'theta + eps
    # Reference baseline: rel_year <= -4 (well before final opening anticipation!)
    # Compare:
    #   (1) Pre-opening / late-construction period: rel_year in [-3, -1] vs [<= -4]
    #   (2) Post-opening period: rel_year >= 0 vs [<= -4]
    #   (3) Sharp opening DiD: rel_year >= 0 vs [-3, -1]
    # ------------------------------------------------------------------
    cohort_results: dict[str, Any] = {}
    event_study_rows: list[dict[str, Any]] = []

    def _fit_cell_and_q_fe_ols(
        sub: pl.DataFrame,
        rhs_cols: list[tuple[str, np.ndarray]],
    ) -> dict[str, dict[str, float]]:
        """Two-way FE (250m cell + quarter) via alternating projections (exact!) + cell-clustered SE."""
        y = sub["log_pm2"].to_numpy()
        X_ctrl = [
            np.log(np.maximum(sub["surface_bati_residentiel"].fill_null(50.0).to_numpy(), 9.0)),
            (sub["segment"] == "maison_simple").cast(pl.Float64).to_numpy(),
            sub["nb_pieces"].fill_null(3.0).to_numpy(),
            (sub["annee_construction_best"].fill_null(1975.0).to_numpy() - 1975.0) / 50.0,
        ]
        names = [nm for nm, _ in rhs_cols]
        X = np.column_stack([arr for _, arr in rhs_cols] + X_ctrl)

        cells = sub["cell_250m"].to_numpy()
        qs = sub["quarter"].to_numpy()
        _, c_inv, c_cnt = np.unique(cells, return_inverse=True, return_counts=True)
        _, q_inv, q_cnt = np.unique(qs, return_inverse=True, return_counts=True)

        # Iterative Frisch-Waugh-Lovell alternating demeaning (converges to 1e-10 in ~15 sweeps!)
        def _demean_2way(v: np.ndarray) -> np.ndarray:
            z = v.copy()
            for _ in range(25):
                z -= (np.bincount(c_inv, weights=z) / c_cnt)[c_inv]
                z -= (np.bincount(q_inv, weights=z) / q_cnt)[q_inv]
            return z

        y_dm = _demean_2way(y)
        X_dm = np.column_stack([_demean_2way(X[:, j]) for j in range(X.shape[1])])

        ols = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": cells})
        out = {}
        for j, nm in enumerate(names):
            b = float(ols.params[j])
            se = float(ols.bse[j])
            out[nm] = {
                "coef": round(b, 4),
                "se": round(se, 4),
                "t": round(float(ols.tvalues[j]), 2),
                "pct": round(100.0 * (np.exp(b) - 1.0), 2),
            }
        return out

    cohorts_order = ["M14_Nord_2020", "M4_Sud_2022", "M11_Est_2024", "M14_GPE_2024"]
    for coh in cohorts_order:
        sub = df.filter(pl.col("cohort") == coh)
        if sub.height < 500:
            continue
        tr_arr = sub["treated"].to_numpy().astype(np.float64)
        ry = sub["rel_year"].to_numpy()

        # Baseline period = earliest 3 years in sample for that cohort (rel_year <= min_ry + 2)
        min_ry = int(np.min(ry))
        # Use rel_year = -4 (or -5..-4) as clean pre-anticipation reference; compare post >= 0 & pre [-2,-1]
        is_post = (ry >= 0).astype(np.float64)
        is_antic = ((ry >= -3) & (ry <= -1)).astype(np.float64)
        # Estimate both vs early baseline (<= -4)
        did_full = _fit_cell_and_q_fe_ols(
            sub,
            [
                ("treated_x_anticipation_m3_m1", tr_arr * is_antic),
                ("treated_x_post_opening", tr_arr * is_post),
            ],
        )

        # Raw nominal change (2022Q1 peak -> 2024Q4-2025Q2 trough) vs Macro-Purged relative change!
        raw_2022 = sub.filter((pl.col("treated") == 1) & pl.col("annee").is_in([2021, 2022]))["prix_m2_bati"].median()
        raw_2025 = sub.filter((pl.col("treated") == 1) & pl.col("annee").is_in([2024, 2025, 2026]))["prix_m2_bati"].median()
        raw_pct = round(100.0 * (float(raw_2025) / float(raw_2022) - 1.0), 2) if (raw_2022 and raw_2025) else None

        cohort_results[coh] = {
            "n_sales": sub.height,
            "n_treated": int(sub["treated"].sum()),
            "n_control": int((sub["treated"] == 0).sum()),
            "min_rel_year": min_ry,
            "raw_treated_change_2021_22_to_2024_26_pct": raw_pct,
            "did_vs_early_baseline": did_full,
        }

        # Event study coefficients for this cohort (reference k = -4 or -5)
        ref_k = -4 if np.sum(ry == -4) >= 100 else -3
        ks = [k for k in range(max(-7, min_ry), int(np.max(ry)) + 1) if k != ref_k and np.sum((ry == k) & (tr_arr == 1)) >= 40]
        es_rhs = [(f"k_{k}", tr_arr * (ry == k).astype(np.float64)) for k in ks]
        if es_rhs:
            es_out = _fit_cell_and_q_fe_ols(sub, es_rhs)
            for k in ks:
                d = es_out[f"k_{k}"]
                event_study_rows.append({"cohort": coh, "rel_year": k, **d})
            event_study_rows.append({"cohort": coh, "rel_year": ref_k, "coef": 0.0, "se": 0.0, "t": 0.0, "pct": 0.0})

    # B. Stacked Cohort-Clean Event Study across ALL 4 Metro/GPE extensions
    # (Each cohort has its own cohort x quarter FE -> zero TWFE negative-weight contamination!)
    df_stack = df.with_columns((pl.col("cohort") + "_" + pl.col("quarter")).alias("coh_quarter"))
    y = df_stack["log_pm2"].to_numpy()
    tr_all = df_stack["treated"].to_numpy().astype(np.float64)
    ry_all = np.clip(df_stack["rel_year"].to_numpy(), -6, 3)
    ref_k_all = -4
    ks_all = [k for k in range(-6, 4) if k != ref_k_all]
    X_es = np.column_stack(
        [tr_all * (ry_all == k).astype(np.float64) for k in ks_all]
        + [
            np.log(np.maximum(df_stack["surface_bati_residentiel"].fill_null(50.0).to_numpy(), 9.0)),
            (df_stack["segment"] == "maison_simple").cast(pl.Float64).to_numpy(),
            df_stack["nb_pieces"].fill_null(3.0).to_numpy(),
            (df_stack["annee_construction_best"].fill_null(1975.0).to_numpy() - 1975.0) / 50.0,
        ]
    )
    cells_s = df_stack["cell_250m"].to_numpy()
    cq_s = df_stack["coh_quarter"].to_numpy()
    _, c_inv, c_cnt = np.unique(cells_s, return_inverse=True, return_counts=True)
    _, q_inv, q_cnt = np.unique(cq_s, return_inverse=True, return_counts=True)

    def _dm2(v: np.ndarray) -> np.ndarray:
        z = v.copy()
        for _ in range(25):
            z -= (np.bincount(c_inv, weights=z) / c_cnt)[c_inv]
            z -= (np.bincount(q_inv, weights=z) / q_cnt)[q_inv]
        return z

    y_dm = _dm2(y)
    X_dm = np.column_stack([_dm2(X_es[:, j]) for j in range(X_es.shape[1])])
    ols_s = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": cells_s})
    stacked_es = [{"rel_year": ref_k_all, "coef": 0.0, "se": 0.0, "t": 0.0, "pct": 0.0}]
    for j, k in enumerate(ks_all):
        b = float(ols_s.params[j])
        se = float(ols_s.bse[j])
        stacked_es.append(
            {"rel_year": k, "coef": round(b, 4), "se": round(se, 4), "t": round(float(ols_s.tvalues[j]), 2), "pct": round(100.0 * (np.exp(b) - 1.0), 2)}
        )
    stacked_es.sort(key=lambda r: r["rel_year"])

    # Pooled clean stacked DiD: Post (k >= 0) and Anticipation (-3..-1) vs Early Pre (<= -4)
    X_did = np.column_stack(
        [
            tr_all * ((ry_all >= -3) & (ry_all <= -1)).astype(np.float64),
            tr_all * (ry_all >= 0).astype(np.float64),
            X_es[:, len(ks_all) :],
        ]
    )
    X_did_dm = np.column_stack([_dm2(X_did[:, j]) for j in range(X_did.shape[1])])
    ols_did = sm.OLS(y_dm, X_did_dm).fit(cov_type="cluster", cov_kwds={"groups": cells_s})
    pooled_did = {
        "n_sales": df_stack.height,
        "n_cells_250m": len(c_cnt),
        "anticipation_m3_m1_vs_early": {
            "coef": round(float(ols_did.params[0]), 4),
            "se": round(float(ols_did.bse[0]), 4),
            "t": round(float(ols_did.tvalues[0]), 2),
            "pct": round(100.0 * (np.exp(float(ols_did.params[0])) - 1.0), 2),
        },
        "post_opening_vs_early": {
            "coef": round(float(ols_did.params[1]), 4),
            "se": round(float(ols_did.bse[1]), 4),
            "t": round(float(ols_did.tvalues[1]), 2),
            "pct": round(100.0 * (np.exp(float(ols_did.params[1])) - 1.0), 2),
        },
    }

    return (
        {
            "stations_matched": st_records,
            "pooled_stacked_did": pooled_did,
            "stacked_event_study": stacked_es,
            "cohort_results": cohort_results,
            "cohort_event_study": event_study_rows,
        },
        df,
    )


# ---------------------------------------------------------------------------
# 4. Figures & Report
# ---------------------------------------------------------------------------


def _plot_price_vs_rent_macro(
    q_df: pl.DataFrame,
    anil_summary: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))
    qs = q_df["quarter"].to_list()
    x = np.arange(len(qs))
    ticks = [i for i, q in enumerate(qs) if q.endswith("Q1")]
    tlabs = [qs[i][:4] for i in ticks]

    # Panel A: Observed Non-Circular Prices vs Real Rents (IRL) vs 20y Borrowing Capacity
    ax = axes[0]
    ax.plot(x, q_df["tab_hedonic_idx"], lw=2.2, color="#d62728", label="Terrains nus purs (TAB observés, hédonique)")
    ax.plot(x, q_df["rs_houses_idx"], lw=2.0, color="#1f77b4", label="Maisons IDF (ventes répétées, même parcelle)")
    ax.plot(x, q_df["rs_appts_lot_idx"], lw=2.0, color="#9467bd", label="Appartements Métropole (ventes répétées, même lot)")
    ax.plot(x, q_df["irl_idx"], lw=2.5, color="#2ca02c", ls="-", label="IRL INSEE (indice légal de révision, nominal)")
    ax.plot(x, q_df["borrow_cap_idx"], lw=2.0, color="#ff7f0e", ls="--", label="Capacité d'emprunt 20 ans (taux MIR)")
    ax.axhline(100.0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlabs, fontsize=8.5)
    ax.set_ylabel("Indice (2020Q1 = 100)")
    ax.plot(x, q_df["cpi_idx"], lw=1.4, color="#2ca02c", ls=":", label="IPC INSEE (inflation)")
    ax.set_title("A. Prix observés vs IRL, IPC & capacité d'emprunt\n(séries observées, sans modèle M3)")
    ax.set_ylim(74, 129)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")

    # Panel B: Implied Price-to-Rent Capitalization Multiple M_t = P_t / IRL_t vs Mortgage Rate
    ax = axes[1]
    m_tab = 100.0 * q_df["tab_hedonic_idx"].to_numpy() / q_df["irl_idx"].to_numpy()
    m_hou = 100.0 * q_df["rs_houses_idx"].to_numpy() / q_df["irl_idx"].to_numpy()
    m_app = 100.0 * q_df["rs_appts_lot_idx"].to_numpy() / q_df["irl_idx"].to_numpy()
    ax.plot(x, m_tab, lw=2.2, color="#d62728", label="Multiple Prix/Loyer — TAB purs")
    ax.plot(x, m_hou, lw=2.0, color="#1f77b4", label="Multiple Prix/Loyer — Maisons (VR)")
    ax.plot(x, m_app, lw=2.0, color="#9467bd", label="Multiple Prix/Loyer — Apparts (VR lot)")
    ax.axhline(100.0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlabs, fontsize=8.5)
    ax.set_ylabel("Ratio Prix / IRL (2020Q1 = 100)")
    ax2 = ax.twinx()
    ax2.plot(x, q_df["fr_mortgage_rate"], lw=1.8, ls=":", color="black", alpha=0.75, label="Taux crédit immobilier FR (%)")
    ax2.set_ylabel("Taux crédit immobilier (%)")
    ax2.spines["top"].set_visible(False)
    ax.set_title("B. Compression du multiple de capitalisation (Prix / Loyer)\nsous l'effet de la hausse des taux (2022–2024)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, loc="lower left")

    # Panel C: Official ANIL Communal Market Rents IDF (2018 -> 2022 -> 2023 -> 2024) vs DVF Prices
    ax = axes[2]
    yrs = [2018, 2022, 2023, 2024]
    r_app = [anil_summary["idf_app_idx_2018"][str(y)] for y in yrs]
    r_mai = [anil_summary["idf_mai_idx_2018"][str(y)] for y in yrs]
    r_par = [anil_summary["paris_app_idx_2018"][str(y)] for y in yrs]
    p_app_yr = [anil_summary["dvf_appts_rs_idx_2018"][str(y)] for y in yrs]
    p_tab_yr = [anil_summary["dvf_tab_idx_2018"][str(y)] for y in yrs]

    ax.plot(yrs, r_app, "o-", lw=2.2, color="#2ca02c", label="Loyers d'annonce ANIL — Apparts IDF")
    ax.plot(yrs, r_par, "s--", lw=2.0, color="#17becf", label="Loyers d'annonce ANIL — Apparts Paris")
    ax.plot(yrs, r_mai, "^-", lw=1.8, color="#8c564b", label="Loyers d'annonce ANIL — Maisons IDF")
    ax.plot(yrs, p_app_yr, "o-", lw=2.3, color="#9467bd", label="Prix de vente DVF — Apparts (VR lot)")
    ax.plot(yrs, p_tab_yr, "D-", lw=2.3, color="#d62728", label="Prix de vente DVF — Terrains nus (TAB)")
    ax.axhline(100.0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(yrs)
    ax.set_ylabel("Indice (2018 = 100)")
    ax.set_title("C. Loyers d'annonce ANIL (nominaux) vs prix DVF\n(éditions 2018 et 2022–2024 : méthodes non strictement comparables)")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")

    fig.suptitle("Cycle de taux 2022–2025 : prix observés, loyers nominaux indexés et capacité d'emprunt (2014–2026)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "01_price_vs_rent_macro_cycle.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_gpe_event_study(did_res: dict[str, Any], df_did: pl.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))
    rob = did_res["inference_robustness"]
    n_st = len(did_res["stations_matched"])

    # Panel A: stacked event study, station-clustered 95 % CI, with fitted pre-period linear trend
    ax = axes[0]
    es = sorted(rob["event_study_station_clustered"] + [{"rel_year": -4, "coef": 0.0, "se_station": 0.0}], key=lambda r: r["rel_year"])
    ks = np.array([r["rel_year"] for r in es])
    cf = np.array([r["coef"] for r in es])
    se = np.array([r["se_station"] for r in es])
    ax.errorbar(ks, 100.0 * cf, yerr=100.0 * 1.96 * se, fmt="o-", lw=2.0, color="#1f77b4", capsize=4, label="Coefficients (IC 95 %, cluster station)")
    pre = ks <= -1
    a, b = np.polyfit(ks[pre], cf[pre], 1)
    kk = np.linspace(-6, 3, 50)
    ax.plot(kk, 100.0 * (a * kk + b), ls="--", color="#7f7f7f", lw=1.4, label="Tendance linéaire pré-ouverture extrapolée")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.axvline(-0.5, color="#d62728", ls="--", lw=1.2, label="Ouverture (k = 0)")
    ax.set_xlabel("Années relatives à l'ouverture (k ≤ −6 et k ≥ 3 regroupés ; réf. k = −4)")
    ax.set_ylabel("Écart traités − témoins (log-points × 100)")
    ax.set_title(f"A. Étude d'événement empilée ({n_st} stations M4 / M11 / M14)\n0–650 m vs 900–2 000 m, FE maille 250 m + cohorte × trimestre")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")

    # Panel B: pooled post-opening effect across specifications, station-clustered 95 % CI
    ax = axes[1]
    rows = rob["pooled"]
    labels = [r["label"].replace(" (", "\n(").replace(" + ", "\n+ ") for r in rows]
    vals = np.array([r["post_pct"] for r in rows])
    logb = np.log1p(vals / 100.0)
    tst = np.array([r["post_t_station"] for r in rows])
    se_l = np.abs(logb / np.where(tst == 0, np.nan, tst))
    lo = 100.0 * (np.exp(logb - 1.96 * se_l) - 1.0)
    hi = 100.0 * (np.exp(logb + 1.96 * se_l) - 1.0)
    y = np.arange(len(rows))[::-1]
    ax.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="o", color="#2ca02c", capsize=4)
    for yi, r in zip(y, rows):
        ax.text(hi[list(y).index(yi)] + 0.4, yi, f"p wild = {r['post_p_wild_station']:.3f}", va="center", fontsize=7.6)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlabel("Écart post-ouverture (%), IC 95 % cluster station")
    ax.set_title("B. Robustesse de l'écart post-ouverture\n(le contrôle de tendance l'annule)")

    # Panel C: raw medians around M14 South / Pleyel (descriptive)
    ax = axes[2]
    m14g = df_did.filter(pl.col("cohort") == "M14_GPE_2024")
    yr_s = m14g.group_by(["annee", "treated"]).agg(pl.col("prix_m2_bati").median().alias("pm2")).sort(["treated", "annee"])
    for tr_val, col, lbl in [(1, "#2ca02c", "Traités (0–650 m, M14 Sud / Pleyel)"), (0, "#7f7f7f", "Témoins (900–2 000 m)")]:
        sub_y = yr_s.filter(pl.col("treated") == tr_val)
        yrs = sub_y["annee"].to_numpy()
        v = sub_y["pm2"].to_numpy()
        base = v[yrs == 2016][0] if 2016 in yrs else v[0]
        ax.plot(yrs, 100.0 * v / base, "o-", lw=2.2, color=col, label=lbl)
    ax.axvline(2024.48, color="#d62728", ls="--", lw=1.2, label="Ouverture (juin 2024)")
    ax.set_xlabel("Année")
    ax.set_ylabel("Prix médian observé au m² (2016 = 100)")
    ax.set_title("C. Médianes brutes, cohorte M14 Sud / Pleyel\n(descriptif, sans contrôles)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.suptitle("Capitalisation des nouvelles stations de métro 2020–2024 : niveau robuste, mais indissociable d'une pré-tendance", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "02_gpe_metro_event_study_did.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_lvt_fiscal_stability(q_df: pl.DataFrame, out_dir: Path) -> Path:
    """Compare municipal LVT revenue stability under Market-Price vs Rate-Neutralized / Rental-Value base."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    qs = q_df["quarter"].to_list()
    x = np.arange(len(qs))
    ticks = [i for i, q in enumerate(qs) if q.endswith("Q1")]
    tlabs = [qs[i][:4] for i in ticks]

    # Simulated 10 Md€ (2020Q1 = 100) LVT revenue under fixed statutory rate on:
    # (1) Raw market bare-land prices (TAB index)
    # (2) Raw market built-house prices (Repeat-sales)
    # (3) Rate-neutralized / Rental-value base (IRL / imputed annual land rent)
    rev_tab = q_df["tab_hedonic_idx"].to_numpy()
    rev_hou = q_df["rs_houses_idx"].to_numpy()
    rev_rent = q_df["irl_idx"].to_numpy()
    # Borrowing-capacity neutralized bare-land index: P_t / (Cap_t^0.65) or P_t / M_t = IRL
    rev_cap_adj = 100.0 * rev_tab / np.maximum(q_df["borrow_cap_idx"].to_numpy(), 1.0)

    ax = axes[0]
    ax.plot(x, rev_tab, lw=2.2, color="#d62728", label="LVT taux fixe sur prix de marché TAB (pro-cyclique)")
    ax.plot(x, rev_hou, lw=1.8, color="#1f77b4", ls="--", label="Taxe valeur vénale taux fixe (Maisons VR)")
    ax.plot(x, rev_rent, lw=2.5, color="#2ca02c", label="Assise indexée sur l'IRL (≈ inflation)")
    ax.plot(x, rev_cap_adj, lw=1.8, color="#ff7f0e", ls=":", label="Foncier purgé de la capacité d'emprunt (P / Cap)")
    ax.axhline(100.0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlabs, fontsize=8.5)
    ax.set_ylabel("Recettes fiscales annuelles (2020Q1 = 100)")
    ax.set_title("A. Stabilité budgétaire de la LVT face au choc de taux BCE")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    # Panel B: Peak-to-trough 2022–2025 revenue shock (%)
    ax = axes[1]
    m_pk = np.array([q.startswith(("2021Q4", "2022Q1", "2022Q2")) for q in qs])
    m_tr = np.array([q.startswith(("2024Q4", "2025Q1", "2025Q2")) for q in qs])
    bars = [
        ("LVT prix marché\n(TAB purs)", 100.0 * (np.mean(rev_tab[m_tr]) / np.mean(rev_tab[m_pk]) - 1.0), "#d62728"),
        ("Taxe valeur vénale\n(Maisons VR)", 100.0 * (np.mean(rev_hou[m_tr]) / np.mean(rev_hou[m_pk]) - 1.0), "#1f77b4"),
        ("Foncier purgé\ncapacité d'emprunt", 100.0 * (np.mean(rev_cap_adj[m_tr]) / np.mean(rev_cap_adj[m_pk]) - 1.0), "#ff7f0e"),
        ("Assise indexée\nIRL (≈ inflation)", 100.0 * (np.mean(rev_rent[m_tr]) / np.mean(rev_rent[m_pk]) - 1.0), "#2ca02c"),
    ]
    xb = np.arange(len(bars))
    vals = [b[1] for b in bars]
    ax.bar(xb, vals, 0.55, color=[b[2] for b in bars], alpha=0.88)
    ax.axhline(0.0, color="black", lw=0.9)
    for i, v in enumerate(vals):
        ax.text(xb[i], v + (0.6 if v >= 0 else -0.9), f"{v:+.1f} %", ha="center", va="bottom" if v >= 0 else "top", fontweight="bold", fontsize=9)
    ax.set_ylim(-19.5, 11.2)
    ax.set_xticks(xb)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    ax.set_ylabel("Variation des recettes 2022 → 2025 (%)")
    ax.set_title("B. Choc budgétaire 2022–2025 selon le design d'assiette LVT")

    fig.suptitle("Implication fiscale : une assiette en valeur vénale à taux fixe est pro-cyclique ; un produit voté réparti en valeur relative ne l'est pas", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = out_dir / "03_lvt_cyclical_stability_design.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_phase8_longitudinal(cfg: ProjectConfig, force_download: bool = False) -> dict[str, Any]:
    """Run complete Phase 8A longitudinal macro-vs-local separation pipeline."""
    interim = cfg.path("interim")
    out_dir = cfg.path("reports_phase8_longitudinal")

    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    pc_df = pl.read_parquet(interim / "sitadel_idf_pc.parquet")
    ecb = pl.read_parquet(interim / "ecb_rates_monthly.parquet")

    # 1. Fetch official open-data rents (INSEE IRL + ANIL Carte des Loyers IDF)
    irl_df = fetch_insee_irl_quarterly(interim, force=force_download)
    anil_df = fetch_anil_carte_loyers_idf(interim, force=force_download)
    cpi_df = fetch_insee_cpi_quarterly(interim, force=force_download)

    # 2. Build 100% observed, non-circular quarterly price indices
    tab_idx = _build_observed_tab_hedonic_index(panel)
    house_pairs = _build_house_repeat_sales_pairs(panel, pc_df)
    house_idx = _build_bmn_repeat_sales_index(house_pairs, "q1", "q2", "dlogp", "rs_houses_idx")

    # Exact same-lot apartment repeat-sales pairs (75, 92, 93, 94)
    lot_pairs_path = interim / "dvf_exact_lot_repeat_sales_metropole.parquet"
    if lot_pairs_path.exists() and not force_download:
        lot_pairs = pl.read_parquet(lot_pairs_path)
    else:
        lot_pairs = build_exact_lot_repeat_sales_pairs(interim, pc_df, deps=["75", "92", "93", "94"])
        lot_pairs.write_parquet(lot_pairs_path, compression="zstd")
    appt_idx = _build_bmn_repeat_sales_index(lot_pairs, "q1", "q2", "dlogp", "rs_appts_lot_idx")

    # Aggregate ECB monthly mortgage rate to quarterly
    ecb_q = (
        ecb.with_columns(
            (pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter")
        )
        .group_by("quarter")
        .agg(
            pl.col("fr_mortgage_rate").mean(),
            pl.col("ecb_dfr").mean(),
            pl.col("fr_oat_10y").mean(),
        )
        .sort("quarter")
    )

    q_df = (
        tab_idx.join(house_idx, on="quarter", how="inner")
        .join(appt_idx, on="quarter", how="inner")
        .join(irl_df, on="quarter", how="inner")
        .join(cpi_df, on="quarter", how="inner")
        .join(ecb_q, on="quarter", how="inner")
        .sort("quarter")
    )
    qs = q_df["quarter"].to_list()
    b_i = qs.index("2020Q1") if "2020Q1" in qs else 0
    irl_arr = q_df["irl"].to_numpy()
    irl_idx = 100.0 * irl_arr / irl_arr[b_i]
    bcap_idx = compute_borrowing_capacity_index(q_df["fr_mortgage_rate"].to_numpy(), term_years=20, base_idx=b_i)
    cpi_arr = q_df["cpi"].to_numpy()
    cpi_idx = 100.0 * cpi_arr / cpi_arr[b_i]
    q_df = q_df.with_columns(
        pl.Series("irl_idx", irl_idx),
        pl.Series("cpi_idx", cpi_idx),
        pl.Series("irl_real_idx", 100.0 * irl_idx / cpi_idx),
        pl.Series("borrow_cap_idx", bcap_idx),
    )

    # Summarize ANIL communal market rents (2018 -> 2022 -> 2023 -> 2024) vs annual DVF indices
    anil_agg = (
        anil_df.group_by(["annee", "segment_loyer"])
        .agg(pl.col("loyer_m2").median().alias("med_loyer"))
        .sort(["segment_loyer", "annee"])
    )
    anil_par = (
        anil_df.filter((pl.col("code_departement") == "75") & (pl.col("segment_loyer") == "app"))
        .group_by("annee")
        .agg(pl.col("loyer_m2").median().alias("med_loyer"))
        .sort("annee")
    )
    q_yr = (
        q_df.with_columns(pl.col("quarter").str.slice(0, 4).cast(pl.Int32).alias("annee"))
        .group_by("annee")
        .agg(
            pl.col("rs_appts_lot_idx").mean(),
            pl.col("tab_hedonic_idx").mean(),
            pl.col("rs_houses_idx").mean(),
        )
        .sort("annee")
    )

    def _to_idx2018(df_sub: pl.DataFrame, col: str) -> dict[str, float]:
        d = {int(r["annee"]): float(r[col]) for r in df_sub.to_dicts()}
        b = d[2018]
        return {str(y): round(100.0 * d[y] / b, 2) for y in (2018, 2022, 2023, 2024) if y in d}

    cpi_yr = {
        int(r["annee"]): float(r["cpi"])
        for r in cpi_df.with_columns(pl.col("quarter").str.slice(0, 4).cast(pl.Int32).alias("annee"))
        .group_by("annee")
        .agg(pl.col("cpi").mean())
        .to_dicts()
    }
    anil_summary = {
        "idf_app_idx_2018": _to_idx2018(anil_agg.filter(pl.col("segment_loyer") == "app"), "med_loyer"),
        "idf_mai_idx_2018": _to_idx2018(anil_agg.filter(pl.col("segment_loyer") == "mai"), "med_loyer"),
        "paris_app_idx_2018": _to_idx2018(anil_par, "med_loyer"),
        "dvf_appts_rs_idx_2018": _to_idx2018(q_yr, "rs_appts_lot_idx"),
        "dvf_tab_idx_2018": _to_idx2018(q_yr, "tab_hedonic_idx"),
        "dvf_houses_rs_idx_2018": _to_idx2018(q_yr, "rs_houses_idx"),
        "cpi_idx_2018": {str(y): round(100.0 * cpi_yr[y] / cpi_yr[2018], 2) for y in (2018, 2022, 2023, 2024) if y in cpi_yr},
    }

    # Peak (2021Q4–2022Q2) to Trough (2024Q4–2025Q2) changes
    m_pk = q_df["quarter"].is_in(["2021Q4", "2022Q1", "2022Q2"]).to_numpy()
    m_tr = q_df["quarter"].is_in(["2024Q4", "2025Q1", "2025Q2"]).to_numpy()

    def _pk_tr(col: str) -> float:
        a = q_df[col].to_numpy()
        return round(100.0 * (float(np.mean(a[m_tr])) / float(np.mean(a[m_pk])) - 1.0), 2)

    macro_cycle_summary = {
        "n_quarters": q_df.height,
        "n_house_rs_pairs": house_pairs.height,
        "n_exact_lot_appt_rs_pairs": lot_pairs.height,
        "peak_2022_to_trough_2025_pct": {
            "tab_observed_hedonic": _pk_tr("tab_hedonic_idx"),
            "houses_repeat_sales": _pk_tr("rs_houses_idx"),
            "appts_exact_lot_repeat_sales": _pk_tr("rs_appts_lot_idx"),
            "insee_irl_nominal": _pk_tr("irl_idx"),
            "insee_cpi": _pk_tr("cpi_idx"),
            "insee_irl_deflated_by_cpi": _pk_tr("irl_real_idx"),
            "borrowing_capacity_20y": _pk_tr("borrow_cap_idx"),
            "price_to_rent_multiple_tab": round(
                100.0
                * (
                    (float(np.mean(q_df["tab_hedonic_idx"].to_numpy()[m_tr])) / float(np.mean(q_df["irl_idx"].to_numpy()[m_tr])))
                    / (float(np.mean(q_df["tab_hedonic_idx"].to_numpy()[m_pk])) / float(np.mean(q_df["irl_idx"].to_numpy()[m_pk])))
                    - 1.0
                ),
                2,
            ),
            "price_to_rent_multiple_appts": round(
                100.0
                * (
                    (float(np.mean(q_df["rs_appts_lot_idx"].to_numpy()[m_tr])) / float(np.mean(q_df["irl_idx"].to_numpy()[m_tr])))
                    / (float(np.mean(q_df["rs_appts_lot_idx"].to_numpy()[m_pk])) / float(np.mean(q_df["irl_idx"].to_numpy()[m_pk])))
                    - 1.0
                ),
                2,
            ),
        },
        "anil_2018_2024": anil_summary,
    }

    # 3. Stacked event study around newly opened Metro 4 / 11 / 14 stations
    did_res, df_did = run_gpe_metro_did_study(panel, interim / "idfm_gares.parquet")
    logger.info("Running few-cluster inference & pre-trend robustness for the GPE event study...")
    did_res["inference_robustness"] = run_gpe_inference_robustness(df_did)

    # 4. Plots
    _plot_price_vs_rent_macro(q_df, anil_summary, out_dir)
    _plot_gpe_event_study(did_res, df_did, out_dir)
    _plot_lvt_fiscal_stability(q_df, out_dir)

    summary = {
        "macro_price_vs_rent": macro_cycle_summary,
        "gpe_metro_did": did_res,
    }
    with open(out_dir / "phase8_longitudinal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Write French report (revised after the Phase 8 audit: cautious wording, few-cluster inference)
    pk = macro_cycle_summary["peak_2022_to_trough_2025_pct"]
    pdid = did_res["pooled_stacked_did"]
    rob = did_res["inference_robustness"]
    an = anil_summary

    def _chg(d: dict[str, float], a: str = "2022", b: str = "2024") -> float:
        return 100.0 * (d[b] / d[a] - 1.0)

    cpi_22_24 = _chg(an["cpi_idx_2018"])
    anil_idf_nom = _chg(an["idf_app_idx_2018"])
    anil_par_nom = _chg(an["paris_app_idx_2018"])
    anil_idf_real = 100.0 * ((1 + anil_idf_nom / 100) / (1 + cpi_22_24 / 100) - 1)
    anil_par_real = 100.0 * ((1 + anil_par_nom / 100) / (1 + cpi_22_24 / 100) - 1)
    n_st = len(did_res["stations_matched"])
    lines = [
        "# Phase 8A — Cycle de taux 2022–2025 et capitalisation des nouvelles stations de métro (séries observées)",
        "",
        ("> Version révisée après l'audit de la Phase 8 (`reports/phase8_audit/claude_audit_phase8.md`) : liste des stations corrigée, "
        "inférence par station (wild bootstrap), test de pré-tendance, et lecture de l'IRL comme indice nominal de révision."),
        "",
        ("Toutes les séries de cette phase sont **observées** (aucune sortie du modèle `M3`) : indice hédonique des terrains à bâtir (TAB), "
        "ventes répétées de maisons (même parcelle), ventes répétées d'appartements (même lot DVF, `lot1_numero`), IRL et IPC INSEE, "
        "loyers d'annonce de la Carte des loyers ANIL/DHUP."),
        "",
        "## 1. Le cycle de taux : les prix baissent, les loyers suivent l'inflation",
        "",
        "| Série observée | Variation 2021T4–22T2 → 2024T4–25T2 | Lecture |",
        "|---|---:|---|",
        f"| Capacité d'emprunt 20 ans (taux MIR, mensualité constante) | **{pk['borrowing_capacity_20y']:+.1f} %** | Choc de taux |",
        f"| TAB, indice hédonique | **{pk['tab_observed_hedonic']:+.1f} %** | Suit la capacité d'emprunt quasiment 1 pour 1 |",
        f"| Appartements 75/92/93/94, ventes répétées même lot ($N = {lot_pairs.height:,}$ paires) | **{pk['appts_exact_lot_repeat_sales']:+.1f} %** | |",
        f"| Maisons IDF, ventes répétées même parcelle ($N = {house_pairs.height:,}$ paires) | **{pk['houses_repeat_sales']:+.1f} %** | |",
        f"| IRL INSEE (nominal) | {pk['insee_irl_nominal']:+.1f} % | Indice légal de révision, plafonné à 3,5 % (2022T3–2024T1) |",
        f"| IPC INSEE | {pk['insee_cpi']:+.1f} % | |",
        f"| **IRL déflaté par l'IPC** | **{pk['insee_irl_deflated_by_cpi']:+.1f} %** | Loyers des baux en cours ≈ stables en termes réels |",
        f"| Loyers d'annonce ANIL, appartements IDF, 2022 → 2024 | {anil_idf_nom:+.1f} % nominal / **{anil_idf_real:+.1f} % réel** | Loyers de relocation |",
        f"| Loyers d'annonce ANIL, appartements Paris, 2022 → 2024 | {anil_par_nom:+.1f} % nominal / **{anil_par_real:+.1f} % réel** | |",
        "",
        (f"Lecture : le multiple prix/IRL des TAB se comprime de {pk['price_to_rent_multiple_tab']:+.1f} % et celui des appartements de "
        f"{pk['price_to_rent_multiple_appts']:+.1f} %. La baisse des prix 2022–2025 est un **choc d'actualisation et de crédit**, "
        "non une baisse des loyers : les loyers des baux en cours suivent l'inflation (par construction de l'IRL), et les loyers de relocation "
        "progressent un peu plus vite. Il s'agit d'un seul cycle, sans variation exogène : ces chiffres sont **descriptifs**. "
        "Les éditions 2018 et 2022–2024 de la Carte des loyers reposent sur des méthodes différentes ; seule la comparaison 2022 → 2024 est retenue."),
        "",
        f"## 2. Capitalisation des nouvelles stations de métro ({n_st} stations, 2020–2024)",
        "",
        ("Design : ventes à **0–650 m** d'une nouvelle station (M14 Nord 12/2020 dont Porte de Clichy ; M4 Sud 01/2022 ; M11 Est 06/2024 ; "
        "M14 Sud et Saint-Denis Pleyel 06/2024, dont Villejuif–Gustave Roussy et Maison Blanche) contre ventes à **900–2 000 m** du même corridor "
        "(92/93/94), effets fixes maille 250 m et cohorte × trimestre, contrôles de surface, type, pièces et âge. Les VEFA sont exclues du panel. "
        f"$N = {pdid['n_sales']:,}$ ventes, {pdid['n_cells_250m']:,} mailles."),
        "",
        "### 2.1 Estimations poolées et inférence à peu de clusters",
        "",
        "| Spécification | Ventes | Stations | Anticipation (−3 à −1 an) | Post-ouverture | t (maille 250 m) | t (station) | p wild bootstrap (station) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rob["pooled"]:
        lines.append(
            f"| {r['label']} | {r['n_sales']:,} | {r['n_stations']} | {r['anticipation_pct']:+.2f} % (p = {r['anticipation_p_wild_station']:.3f}) | "
            f"**{r['post_pct']:+.2f} %** | {r['post_t_cell250']:.2f} | {r['post_t_station']:.2f} | **{r['post_p_wild_station']:.3f}** |"
        )
    pe = rob["pretrend_extrapolation"]
    lines += [
        "",
        "### 2.2 Pré-tendance",
        "",
        (f"Les coefficients d'étude d'événement augmentent de façon régulière avant l'ouverture. Écart moyen post-ouverture (k = 0…3) brut : "
        f"**{pe['post_avg_raw_pct']:+.2f} %**. Après extrapolation linéaire de la tendance pré-ouverture (cas M = 0 de Rambachan & Roth, 2023 ; "
        "erreurs-types par station) :"),
        "",
        "| Fenêtre de pré-tendance | Pente pré (%/an) | Écart post − tendance | t (station) |",
        "|---|---:|---:|---:|",
    ]
    for lbl, key in [("k ∈ [−6, −4] (hors anticipation)", "pre_k_-6_to_-4"), ("k ∈ [−6, −1]", "pre_k_-6_to_-1")]:
        e = pe[key]
        lines.append(f"| {lbl} | {e['pre_slope_pct_per_year']:+.2f} | **{e['post_avg_minus_trend_pct']:+.2f} %** | {e['t_station']:.2f} |")
    lines += [
        "",
        "### 2.3 Par corridor (erreurs-types et bootstrap par station ; 2 à 7 stations par cohorte)",
        "",
        "| Corridor | Ventes | Stations | Anticipation | Post-ouverture | t (station) | p wild |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rob["by_cohort"]:
        lines.append(
            f"| {r['label']} | {r['n_sales']:,} | {r['n_stations']} | {r['anticipation_pct']:+.2f} % | **{r['post_pct']:+.2f} %** | "
            f"{r['post_t_station']:.2f} | {r['post_p_wild_station']:.3f} |"
        )
    lines += [
        "",
        "### 2.4 Lecture",
        "",
        "- Le niveau de l'écart post-ouverture (+5 à +7 %) est stable au choix des stations, à l'exclusion de Pleyel et au sous-échantillon des appartements.",
        "- L'inférence par maille de 250 m surestimait la précision d'un facteur ~2 ; avec un clustering par station, l'effet poolé reste significatif.",
        ("- En revanche, l'écart **ne se distingue pas d'une tendance différentielle préexistante** (gentrification des quartiers de gare en cours) : "
        "une fois la tendance contrôlée, l'effet chute à +2 % environ et n'est plus significatif. L'« anticipation » ne peut pas être séparée de cette tendance."),
        ("- Conclusion à retenir : capitalisation descriptive de l'ordre de +5 à +7 % autour des nouvelles stations, avec une borne inférieure proche de zéro "
        "sous hypothèse de tendance linéaire. Aucune revendication causale forte."),
        "",
        "## 3. Conséquence pour le design d'une assiette foncière",
        "",
        (f"- Une taxe à **taux fixe sur la valeur vénale** du sol aurait vu son assiette TAB baisser de {pk['tab_observed_hedonic']:+.1f} % entre 2022 et 2025, "
        "sans dégradation des loyers : l'assiette vénale transmet le cycle de taux au budget."),
        ("- Un **produit voté puis réparti** selon la valeur relative $\\phi_{i,t} = \\log P_{L,it} - \\gamma_t$ neutralise ce cycle tout en conservant les écarts "
        "de valeur entre parcelles. C'est la pratique des taux ajustés au produit (*levy-based rates*) des impôts fonciers américains, et la logique "
        "des valeurs locatives cadastrales françaises : ce n'est pas une innovation, mais un choix de design que nos séries justifient empiriquement."),
        "",
        "## Figures",
        "- [01_price_vs_rent_macro_cycle.png](01_price_vs_rent_macro_cycle.png)",
        "- [02_gpe_metro_event_study_did.png](02_gpe_metro_event_study_did.png)",
        "- [03_lvt_cyclical_stability_design.png](03_lvt_cyclical_stability_design.png)",
    ]
    (out_dir / "phase8_longitudinal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Phase 8A longitudinal report written to %s", out_dir / "phase8_longitudinal_report.md")
    return summary
