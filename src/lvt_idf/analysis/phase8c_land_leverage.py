"""Phase 8C — Cross-sectional test of land leverage on observed repeat sales.

Idea (Bostic, Longhofer & Redfearn 2007; Bourassa et al. 2011). If a dwelling's value is land + structure,
    d log P_c,t ≈ d log B_t + s_c * (d log L_t - d log B_t),
where s_c is the local land share. In a repeat-sales (BMN) regression with common period effects and an
interaction between the pre-shock land share s_c and period dummies, the interaction path theta_t is an
estimate of the log land-minus-structure index — recovered only from how *observed* price changes load on
the land share, without the M3 decomposition.

Non-mechanical tests:
  1. theta_t should co-move with an independent observed land index (TAB hedonic index, minus BT01)
     and with borrowing capacity (credit-cost channel), in particular falling over 2022–2025.
  2. The 2021/22 -> 2024/25 change in theta should be negative (high land-share places fall more).
The land share s_c is measured on OTHER sales of the pre-period (2014–2019) with a fixed construction cost
(residual method), so the pairs' own price changes never enter s_c. The *scale* of theta depends on the
cost anchor (shares are scaled), not its timing; results are reported for several anchors.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from lvt_idf.analysis.did_inference import cluster_ols
from lvt_idf.analysis.phase8_longitudinal_gpe_rents import (
    _build_house_repeat_sales_pairs,
    _build_observed_tab_hedonic_index,
    compute_borrowing_capacity_index,
)
from lvt_idf.config import ProjectConfig

logger = logging.getLogger(__name__)

YEARS = list(range(2014, 2027))
BASE_YEAR = 2014
PRE_YEARS = (2014, 2019)


def commune_land_share_houses(panel: pl.DataFrame, c_2020: float) -> pl.DataFrame:
    """Pre-period (2014–2019) commune median residual land share of houses, fixed unit cost c_2020."""
    h = panel.filter(
        (pl.col("segment") == "maison_simple")
        & pl.col("annee").is_between(*PRE_YEARS)
        & pl.col("surface_bati_maison").is_between(25.0, 450.0)
        & pl.col("valeur_fonciere").is_between(50_000.0, 5_000_000.0)
    ).with_columns(
        (1.0 - c_2020 * pl.col("bt01_idx_2020").fill_null(1.0) * pl.col("surface_bati_maison") / pl.col("valeur_fonciere"))
        .clip(0.05, 0.95)
        .alias("_s")
    )
    return h.group_by("code_commune").agg(pl.col("_s").median().alias("s_land"), pl.len().alias("n_pre")).filter(pl.col("n_pre") >= 15)


def commune_land_share_appts(panel: pl.DataFrame, c_2020: float) -> pl.DataFrame:
    """Pre-period (2014–2019) commune/arrondissement median residual land share of apartments (€/m² hab)."""
    a = panel.filter(
        (pl.col("segment") == "appartement_simple")
        & pl.col("code_departement").is_in(["75", "92", "93", "94"])
        & pl.col("annee").is_between(*PRE_YEARS)
        & pl.col("prix_m2_bati").is_between(800.0, 35_000.0)
    ).with_columns((1.0 - c_2020 * pl.col("bt01_idx_2020").fill_null(1.0) / pl.col("prix_m2_bati")).clip(0.05, 0.95).alias("_s"))
    return a.group_by("code_commune").agg(pl.col("_s").median().alias("s_land"), pl.len().alias("n_pre")).filter(pl.col("n_pre") >= 30)


def estimate_land_share_loading(
    pairs: pl.DataFrame,
    shares: pl.DataFrame,
    within_dep: bool,
) -> dict[str, Any]:
    """BMN repeat-sales regression with year effects (common or by département) + s_c x year interactions.

    pairs needs: d1, d2 (dates), dlogp, code_commune, code_departement.
    Returns theta_y (log-points per unit of land share, base year 2014) with commune-clustered SEs.
    """
    df = (
        pairs.join(shares, on="code_commune", how="inner")
        .with_columns(pl.col("d1").dt.year().alias("y1"), pl.col("d2").dt.year().alias("y2"))
        .filter((pl.col("y1") >= YEARS[0]) & (pl.col("y2") <= YEARS[-1]) & (pl.col("y2") > pl.col("y1")))
    )
    s = df["s_land"].to_numpy()
    s_c = s - float(np.mean(s))
    y1 = df["y1"].to_numpy()
    y2 = df["y2"].to_numpy()
    yrs = [y for y in YEARS if y != BASE_YEAR]
    diff = np.column_stack([(y2 == y).astype(float) - (y1 == y).astype(float) for y in yrs])
    if within_dep:
        dep = df["code_departement"].to_numpy()
        fe = [diff * (dep == d)[:, None] for d in np.unique(dep)]
        X_fe = np.column_stack(fe)
    else:
        X_fe = diff
    X_int = diff * s_c[:, None]
    X = np.column_stack([X_int, X_fe])
    keep = np.abs(X).sum(axis=0) > 0
    keep[: len(yrs)] = True
    X = X[:, keep]
    res = cluster_ols(X, df["dlogp"].to_numpy(), df["code_commune"].to_numpy())
    theta = {BASE_YEAR: (0.0, 0.0)}
    for j, y in enumerate(yrs):
        theta[y] = (float(res.beta[j]), float(res.se[j]))
    return {
        "n_pairs": df.height,
        "n_communes": int(df["code_commune"].n_unique()),
        "s_land_mean": round(float(np.mean(s)), 4),
        "s_land_p10_p90": [round(float(np.quantile(s, 0.1)), 4), round(float(np.quantile(s, 0.9)), 4)],
        "theta_by_year": {str(y): {"theta": round(b, 4), "se": round(se, 4)} for y, (b, se) in sorted(theta.items())},
    }


def _annual_log(q_df: pl.DataFrame, col: str) -> dict[int, float]:
    a = (
        q_df.with_columns(pl.col("quarter").str.slice(0, 4).cast(pl.Int32).alias("annee"))
        .group_by("annee")
        .agg(pl.col(col).mean())
        .sort("annee")
    )
    d = {int(r["annee"]): float(np.log(r[col])) for r in a.to_dicts()}
    return {y: v - d[BASE_YEAR] for y, v in d.items()}


def _compare(theta: dict[str, Any], ref: dict[int, float]) -> dict[str, float]:
    ys = [y for y in YEARS if str(y) in theta and y in ref]
    t = np.array([theta[str(y)]["theta"] for y in ys])
    r = np.array([ref[y] for y in ys])
    corr = float(np.corrcoef(t, r)[0, 1])
    slope = float(np.polyfit(r, t, 1)[0])
    return {"corr_levels": round(corr, 3), "slope_theta_on_ref": round(slope, 3)}


def _change(theta: dict[str, Any], a: tuple[int, ...], b: tuple[int, ...]) -> dict[str, float]:
    ta = np.mean([theta[str(y)]["theta"] for y in a])
    tb = np.mean([theta[str(y)]["theta"] for y in b])
    # conservative SE (ignores covariance): mean of variances
    se = float(np.sqrt(np.mean([theta[str(y)]["se"] ** 2 for y in a]) / len(a) + np.mean([theta[str(y)]["se"] ** 2 for y in b]) / len(b)))
    return {"delta_theta": round(float(tb - ta), 4), "se_approx": round(se, 4)}


def run_phase8c_land_leverage(cfg: ProjectConfig) -> dict[str, Any]:
    interim = cfg.path("interim")
    out_dir = cfg.path("reports_phase8c")
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = pl.read_parquet(cfg.path("processed") / "panel_idf_enriched.parquet")
    pc_df = pl.read_parquet(interim / "sitadel_idf_pc.parquet")
    ecb = pl.read_parquet(interim / "ecb_rates_monthly.parquet")

    # Independent reference series (quarterly -> annual log, base 2014)
    tab_q = _build_observed_tab_hedonic_index(panel)
    bt01_q = (
        panel.with_columns((pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter"))
        .group_by("quarter")
        .agg(pl.col("bt01_idx_2020").median().alias("bt01"))
    )
    rate_q = (
        ecb.with_columns((pl.col("annee").cast(pl.Utf8) + "Q" + pl.col("trimestre").cast(pl.Utf8)).alias("quarter"))
        .group_by("quarter")
        .agg(pl.col("fr_mortgage_rate").mean())
        .sort("quarter")
    )
    q = tab_q.join(bt01_q, on="quarter").join(rate_q, on="quarter").sort("quarter")
    q = q.with_columns(pl.Series("cap", compute_borrowing_capacity_index(q["fr_mortgage_rate"].to_numpy(), term_years=20, base_idx=0)))
    tab_y = _annual_log(q, "tab_hedonic_idx")
    bt_y = _annual_log(q, "bt01")
    cap_y = _annual_log(q, "cap")
    tab_minus_bt = {y: tab_y[y] - bt_y[y] for y in tab_y if y in bt_y}

    # Repeat-sales pairs
    house_pairs = _build_house_repeat_sales_pairs(panel, pc_df).with_columns(
        pl.col("id_parcelle").str.slice(0, 5).alias("code_commune"),
        pl.col("id_parcelle").str.slice(0, 2).alias("code_departement"),
    )
    lot_pairs = pl.read_parquet(interim / "dvf_exact_lot_repeat_sales_metropole.parquet")

    results: dict[str, Any] = {"reference_series_log_base2014": {"tab_minus_bt01": tab_minus_bt, "tab": tab_y, "borrow_capacity": cap_y}}
    specs = [
        ("maisons_IDF", house_pairs, commune_land_share_houses, (1400.0, 1710.0, 2000.0)),
        ("appartements_75_92_93_94", lot_pairs, commune_land_share_appts, (1200.0, 2400.0, 3600.0)),
    ]
    for seg, pairs, share_fn, costs in specs:
        results[seg] = {}
        for c in costs:
            sh = share_fn(panel, c)
            for within in (False, True):
                key = f"c{int(c)}_{'within_dep' if within else 'common'}"
                est = estimate_land_share_loading(pairs, sh, within_dep=within)
                th = est["theta_by_year"]
                est["vs_tab_minus_bt01"] = _compare(th, tab_minus_bt)
                est["vs_borrow_capacity"] = _compare(th, cap_y)
                est["shock_2021_22_to_2024_25"] = _change(th, (2021, 2022), (2024, 2025))
                est["boom_2015_16_to_2020_21"] = _change(th, (2015, 2016), (2020, 2021))
                results[seg][key] = est
                logger.info(
                    "%s %s: N=%d, d_theta(21/22->24/25)=%.3f (se %.3f), corr TAB-BT01=%.2f, corr Cap=%.2f",
                    seg,
                    key,
                    est["n_pairs"],
                    est["shock_2021_22_to_2024_25"]["delta_theta"],
                    est["shock_2021_22_to_2024_25"]["se_approx"],
                    est["vs_tab_minus_bt01"]["corr_levels"],
                    est["vs_borrow_capacity"]["corr_levels"],
                )

    (out_dir / "phase8c_land_leverage_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot(results, out_dir)
    _write_report(results, out_dir)
    return results


def _plot(res: dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    ref = res["reference_series_log_base2014"]
    for ax, seg, key, title in [
        (axes[0], "maisons_IDF", "c1710_common", "A. Maisons IDF (part foncière à c = 1 710 €/m²)"),
        (axes[1], "appartements_75_92_93_94", "c2400_common", "B. Appartements 75/92/93/94 (c = 2 400 €/m²)"),
    ]:
        for k2, ls, lbl in [(key, "-", "θ effets annuels communs"), (key.replace("common", "within_dep"), "--", "θ effets annuels par département")]:
            th = res[seg][k2]["theta_by_year"]
            ys = sorted(int(y) for y in th)
            v = np.array([th[str(y)]["theta"] for y in ys])
            se = np.array([th[str(y)]["se"] for y in ys])
            ax.plot(ys, v, ls, marker="o", lw=2.0, color="#1f77b4", label=lbl)
            if k2 == key:
                ax.fill_between(ys, v - 1.96 * se, v + 1.96 * se, color="#1f77b4", alpha=0.15)
        ys = sorted(ref["tab_minus_bt01"])
        ax.plot(ys, [ref["tab_minus_bt01"][y] for y in ys], color="#d62728", lw=2.0, label="log TAB observés − log BT01")
        ys = sorted(ref["borrow_capacity"])
        ax.plot(ys, [ref["borrow_capacity"][y] for y in ys], color="#ff7f0e", lw=1.6, ls=":", label="log capacité d'emprunt 20 ans")
        ax.axvspan(2021.5, 2025.5, color="grey", alpha=0.08)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Année")
        ax.set_ylabel("log-points (base 2014)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    fig.suptitle(
        "Land leverage en coupe : chargement des ventes répétées sur la part foncière communale (θ) vs séries indépendantes",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = out_dir / "01_land_leverage_theta.png"
    fig.savefig(out, bbox_inches="tight", dpi=130)
    plt.close(fig)
    return out


def _write_report(res: dict[str, Any], out_dir: Path) -> Path:
    lines = [
        "# Phase 8C — Test en coupe du *land leverage* sur ventes répétées observées",
        "",
        ("Modèle : $\\Delta \\log P_{c,t} \\approx \\Delta \\log B_t + s_c(\\Delta \\log L_t - \\Delta \\log B_t)$. Régression de ventes répétées "
        "(Bailey–Muth–Nourse) avec effets annuels communs (ou par département) et interactions part foncière communale × année. "
        "Le chemin $\\theta_t$ estime l'indice log (sol − bâti), base 2014, **sans le modèle `M3`**. La part foncière $s_c$ est mesurée "
        "sur les ventes 2014–2019 (méthode résiduelle à coût unitaire fixe), hors paires. Erreurs-types groupées par commune."),
        "",
        ("Si le *land leverage* est vrai, $\\theta_t$ doit suivre l'indice observé des TAB (moins BT01) et la capacité d'emprunt, "
        "et baisser entre 2021–22 et 2024–25."),
        "",
        "| Segment | Coût (€/m²) | Effets annuels | Paires | Communes | $\\bar s$ | Δθ boom 2015–16 → 2020–21 | **Δθ choc 2021–22 → 2024–25** | corr(θ, TAB − BT01) | corr(θ, capacité) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seg in ("maisons_IDF", "appartements_75_92_93_94"):
        for key, e in res[seg].items():
            c, fe = key.split("_", 1)
            sh = e["shock_2021_22_to_2024_25"]
            bo = e["boom_2015_16_to_2020_21"]
            lines.append(
                f"| {seg} | {c[1:]} | {'par dép.' if fe == 'within_dep' else 'communs'} | {e['n_pairs']:,} | {e['n_communes']} | "
                f"{e['s_land_mean']:.2f} | {bo['delta_theta']:+.3f} ({bo['se_approx']:.3f}) | **{sh['delta_theta']:+.3f}** ({sh['se_approx']:.3f}) | "
                f"{e['vs_tab_minus_bt01']['corr_levels']:.2f} | {e['vs_borrow_capacity']['corr_levels']:.2f} |"
            )
    ref = res["reference_series_log_base2014"]
    lines += [
        "",
        (f"Séries de référence (log, variation 2021–22 → 2024–25) : TAB − BT01 = "
        f"{np.mean([ref['tab_minus_bt01'][y] for y in (2024, 2025)]) - np.mean([ref['tab_minus_bt01'][y] for y in (2021, 2022)]):+.3f} ; "
        f"capacité d'emprunt = {np.mean([ref['borrow_capacity'][y] for y in (2024, 2025)]) - np.mean([ref['borrow_capacity'][y] for y in (2021, 2022)]):+.3f}."),
        "",
        ("Lecture : θ est exprimé en log-points par unité de part foncière. Une commune dont la part foncière est supérieure de 0,1 "
        "a vu son prix varier de 0,1 × Δθ de plus que la moyenne. L'échelle de θ dépend du coût retenu (qui contracte ou dilate les parts) ; "
        "son profil temporel n'en dépend pas."),
        "",
        "## Figure",
        "- [01_land_leverage_theta.png](01_land_leverage_theta.png)",
    ]
    out = out_dir / "phase8c_land_leverage_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
