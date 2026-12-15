#!/usr/bin/env python3
"""Predict bare land share (%) and land vs structure decomposition for any location in Île-de-France.

Example usage:
  uv run python scripts/predict_land_share.py --lon 2.3488 --lat 48.8534 --type appartement --surface-bati 60 --annee-const 1900 --dpe D
  uv run python scripts/predict_land_share.py --lon 2.48 --lat 48.84 --type maison --surface-bati 110 --surface-terrain 400 --annee-const 1930 --dpe E
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from pyproj import Transformer
from scipy.spatial import cKDTree


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict bare land share (%) for an IDF property.")
    parser.add_argument("--lon", type=float, required=True, help="Longitude WGS84 (e.g., 2.3488)")
    parser.add_argument("--lat", type=float, required=True, help="Latitude WGS84 (e.g., 48.8534)")
    parser.add_argument("--type", choices=["maison", "appartement"], required=True, help="Property type")
    parser.add_argument("--surface-bati", type=float, default=65.0, help="Habitable built surface (m²)")
    parser.add_argument("--surface-terrain", type=float, default=450.0, help="Land lot area (m², for maisons)")
    parser.add_argument("--annee-const", type=float, default=1975.0, help="Construction year")
    parser.add_argument("--dpe", default="D", choices=["A", "B", "C", "D", "E", "F", "G"], help="DPE energy class")
    parser.add_argument("--niveaux", type=float, default=5.0, help="Building floor count (for appartements)")
    parser.add_argument("--model-path", default="data/processed/idf_land_models.joblib")
    args = parser.parse_args()

    payload = joblib.load(Path(args.model_path))
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    x_l93, y_l93 = tr.transform(args.lon, args.lat)
    x_cbd, y_cbd = tr.transform(2.3488, 48.8534)
    dist_cbd_km = float(np.hypot(x_l93 - x_cbd, y_l93 - y_cbd) / 1000.0)

    couronne = "paris" if dist_cbd_km < 5.2 else ("petite_couronne" if dist_cbd_km < 14.5 else "grande_couronne")

    d_metro = float(cKDTree(payload["gares_xy_metro"]).query([x_l93, y_l93])[0])
    tree_h = cKDTree(payload["gares_xy_heavy"])
    d_heavy = float(tree_h.query([x_l93, y_l93])[0])
    n_rail_1km = int(tree_h.query_ball_point([x_l93, y_l93], r=1000.0, return_length=True))

    row = pl.DataFrame(
        {
            "x_l93": [float(x_l93)],
            "y_l93": [float(y_l93)],
            "dist_cbd_km": [dist_cbd_km],
            "annee": [2025],
            "trimestre": [4],
            "couronne": [couronne],
            "fr_mortgage_lag4m_c2020": [0.0],
            "bt01_idx_2020": [1.22],
            "surface_terrain_dvf": [args.surface_terrain],
            "surface_bati_maison": [args.surface_bati],
            "surface_bati_appartement": [args.surface_bati],
            "nb_pieces": [max(1, round(args.surface_bati / 22.0))],
            "bdnb_nb_niveau": [args.niveaux if args.type == "appartement" else 2.0],
            "bdnb_hauteur_mean": [args.niveaux * 3.0 if args.type == "appartement" else 6.0],
            "has_dependance": [False],
            "is_mono_parcelle": [True],
            "compacite": [0.75],
            "annee_construction_best": [args.annee_const],
            "bdnb_mat_mur": ["INCONNU"],
            "bdnb_bati_patrimonial": [False],
            "dpe_classe_clean": [args.dpe],
            "plu_typezone": ["U"],
            "dist_metro_m": [d_metro],
            "dist_rail_heavy_m": [d_heavy],
            "n_rail_1km": [n_rail_1km],
        }
    )

    if args.type == "maison":
        m = payload["m3_houses"]
        vl = float(m.predict_land_value(row, as_tab=False)[0])
        vb = float(m.predict_structure_value(row)[0])
        vt = vl + vb
        ls = 100.0 * vl / vt
        # Sensitivity range (-15% / +17% construction cost)
        ls_hi = 100.0 * max(0.05 * vt, vt - 0.85 * vb) / vt
        ls_lo = 100.0 * max(0.05 * vt, vt - 1.17 * vb) / vt
        print(f"Localisation : ({args.lat:.4f}, {args.lon:.4f}) | Dist. Châtelet = {dist_cbd_km:.1f} km | Rail = {d_heavy:.0f} m")
        print(f"Bien : Maison {args.surface_bati:.0f} m² sur terrain {args.surface_terrain:.0f} m² (const. {args.annee_const:.0f}, DPE {args.dpe})")
        print(f"  -> Valeur estimée totale (2025, taux neutralisés) : {vt:,.0f} € ({vt/args.surface_bati:,.0f} €/m² bâti)".replace(",", " "))
        print(f"  -> Valeur du foncier nu : {vl:,.0f} € ({vl/args.surface_terrain:,.0f} €/m² terrain)".replace(",", " "))
        print(f"  -> Valeur du bâti       : {vb:,.0f} € ({vb/args.surface_bati:,.0f} €/m² bâti)".replace(",", " "))
        print(f"  => PART DU FONCIER NU (Land Share) : {ls:.1f} %  [sensibilité coûts : {ls_lo:.1f} % – {ls_hi:.1f} %]")
    else:
        m = payload["m_appts"]
        cf_m2 = float(m.predict_charge_fonciere_m2(row, override_quarter="2025Q4", zero_rate_interaction=True)[0])
        st_m2 = float(m.predict_structure_m2(row)[0])
        p_m2 = cf_m2 + st_m2
        vl = cf_m2 * args.surface_bati
        vb = st_m2 * args.surface_bati
        vt = vl + vb
        ls = 100.0 * cf_m2 / p_m2
        ls_hi = 100.0 * max(0.05 * p_m2, p_m2 - (2000.0 / 2400.0) * st_m2) / p_m2
        ls_lo = 100.0 * max(0.05 * p_m2, p_m2 - (2800.0 / 2400.0) * st_m2) / p_m2
        print(f"Localisation : ({args.lat:.4f}, {args.lon:.4f}) | Dist. Châtelet = {dist_cbd_km:.1f} km | Rail = {d_heavy:.0f} m")
        print(f"Bien : Appartement {args.surface_bati:.0f} m² (imm. {args.niveaux:.0f} ét., const. {args.annee_const:.0f}, DPE {args.dpe})")
        print(f"  -> Valeur estimée totale (2025, taux neutralisés) : {vt:,.0f} € ({p_m2:,.0f} €/m²)".replace(",", " "))
        print(f"  -> Quote-part foncier nu (charge foncière)        : {vl:,.0f} € ({cf_m2:,.0f} €/m²)".replace(",", " "))
        print(f"  -> Quote-part bâti                                : {vb:,.0f} € ({st_m2:,.0f} €/m²)".replace(",", " "))
        print(f"  => PART DU FONCIER NU (Land Share) : {ls:.1f} %  [sensibilité coûts : {ls_lo:.1f} % – {ls_hi:.1f} %]")


if __name__ == "__main__":
    main()
