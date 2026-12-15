"""Phase 4 Maps, Land-Share Predictability Analysis, Interactive HTML Map, and Model Export.

Directly answers:
  "Can we predict the share of a property's price coming from bare land solely from its location?"
Produces:
1. High-resolution static Land Share map (Full IDF + 250 m Zoom Paris/Petite Couronne + variance
   decomposition R² of Land Share explained by location alone vs location + building density).
2. Self-contained interactive Leaflet HTML map (`reports/phase4/carte_interactive_land_share_idf.html`)
   allowing zoom/pan & hover/click inspection of every IDF municipality and Paris arrondissement:
   Land Share (%), bare land price (€/m²), houses vs apartments, real TFPB 2025 rate, and LVT shift.
3. Serialized trained models (`data/processed/idf_land_models.joblib`) for instant address/location
   prediction via `scripts/predict_land_share.py`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingRegressor

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def evaluate_land_share_predictability(val_stock: pl.DataFrame) -> dict[str, Any]:
    """Quantify how much of parcel-level Land Share variance is explained by:
    (1) Location (x, y) alone,
    (2) Location + housing type (maison vs collectif),
    (3) Location + housing type + property density (FAR / surface_bati / surface_terrain).
    """
    sample = val_stock.sample(n=min(val_stock.height, 250_000), seed=42)
    y = sample["land_share"].to_numpy()
    x_km = sample["x_l93"].to_numpy() / 1000.0
    y_km = sample["y_l93"].to_numpy() / 1000.0
    dist = sample["dist_cbd_km"].to_numpy()
    is_coll = (sample["stock_type"] == "collectif").cast(pl.Float64).to_numpy()
    log_surf_sol = np.log(np.maximum(sample["surface_cadastrale"].to_numpy(), 1.0))
    log_sdp = np.log(np.maximum(sample["sdp_hab_parcelle"].to_numpy(), 1.0))
    log_far = log_sdp - log_surf_sol

    # Deterministic 80/20 spatial block split (1 km blocks)
    gx = (sample["x_l93"] // 1000).cast(pl.Int64).to_numpy()
    gy = (sample["y_l93"] // 1000).cast(pl.Int64).to_numpy()
    is_test = (((gx * 73856093) ^ (gy * 19349663)) % 5) == 0
    tr = ~is_test
    te = is_test

    specs = {
        "loc_only": np.column_stack([x_km, y_km, dist]),
        "loc_plus_type": np.column_stack([x_km, y_km, dist, is_coll]),
        "loc_type_density": np.column_stack([x_km, y_km, dist, is_coll, log_surf_sol, log_sdp, log_far]),
    }

    res: dict[str, Any] = {}
    for name, X in specs.items():
        m = HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.06, random_state=42)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        yt = y[te]
        r2 = 1.0 - float(np.sum((yt - pred) ** 2) / np.sum((yt - np.mean(yt)) ** 2))
        mae_pp = 100.0 * float(np.mean(np.abs(yt - pred)))
        res[name] = {"r2": r2, "mae_pp": mae_pp}

    # Also compute separately within Maisons vs within Collectif for loc_only
    for stype in ("maison", "collectif"):
        smask = (sample["stock_type"] == stype).to_numpy()
        X_loc = specs["loc_only"]
        m = HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.06, random_state=42)
        m.fit(X_loc[tr & smask], y[tr & smask])
        pred = m.predict(X_loc[te & smask])
        yt = y[te & smask]
        r2 = 1.0 - float(np.sum((yt - pred) ** 2) / np.sum((yt - np.mean(yt)) ** 2))
        mae_pp = 100.0 * float(np.mean(np.abs(yt - pred)))
        res[f"loc_only_{stype}"] = {"r2": r2, "mae_pp": mae_pp}

    logger.info(
        "Land Share Predictability (out-of-block 1km): loc_only R²=%.3f (MAE=%.1f pp) | +type R²=%.3f | +density R²=%.3f || Within maison loc_only R²=%.3f | Within collectif loc_only R²=%.3f",
        res["loc_only"]["r2"],
        res["loc_only"]["mae_pp"],
        res["loc_plus_type"]["r2"],
        res["loc_type_density"]["r2"],
        res["loc_only_maison"]["r2"],
        res["loc_only_collectif"]["r2"],
    )
    return res


def plot_land_share_maps(
    val_stock: pl.DataFrame,
    pred_stats: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Create publication-grade Land Share (%) maps for IDF + Paris zoom + predictability breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))

    # Panel A: Full IDF Land Share (%) map (1 km grid)
    g_idf = (
        val_stock.with_columns(
            (pl.col("x_l93") // 1000).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 1000).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            (100.0 * pl.col("val_foncier_eur").sum() / pl.col("val_totale_eur").sum()).alias("ls_pct"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 5)
    )
    ax = axes[0]
    sc1 = ax.scatter(
        g_idf["x_km"],
        g_idf["y_km"],
        c=np.clip(g_idf["ls_pct"].to_numpy(), 15.0, 85.0),
        cmap="RdYlBu_r",
        s=9,
        alpha=0.92,
        vmin=15.0,
        vmax=85.0,
    )
    plt.colorbar(sc1, ax=ax, label="Part du foncier nu dans le prix (%)")
    ax.set_title("A. Part du foncier nu (Land Share %) — Île-de-France")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    # Panel B: 250 m Zoom on Paris & Petite Couronne
    g_pc = (
        val_stock.filter(pl.col("couronne").is_in(["paris", "petite_couronne"]))
        .with_columns(
            (pl.col("x_l93") // 250).cast(pl.Int64).alias("gx"),
            (pl.col("y_l93") // 250).cast(pl.Int64).alias("gy"),
        )
        .group_by(["gx", "gy"])
        .agg(
            (pl.col("x_l93").mean() / 1000.0).alias("x_km"),
            (pl.col("y_l93").mean() / 1000.0).alias("y_km"),
            (100.0 * pl.col("val_foncier_eur").sum() / pl.col("val_totale_eur").sum()).alias("ls_pct"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 3)
    )
    ax = axes[1]
    sc2 = ax.scatter(
        g_pc["x_km"],
        g_pc["y_km"],
        c=np.clip(g_pc["ls_pct"].to_numpy(), 30.0, 85.0),
        cmap="RdYlBu_r",
        s=7,
        alpha=0.92,
        vmin=30.0,
        vmax=85.0,
    )
    plt.colorbar(sc2, ax=ax, label="Part du foncier nu (%)")
    ax.set_title("B. Zoom Paris & Petite Couronne (résolution 250 m)")
    ax.set_xlabel("Lambert-93 Est (km)")
    ax.set_ylabel("Lambert-93 Nord (km)")
    ax.set_aspect("equal")

    # Panel C: Variance decomposition — how well does location ALONE predict Land Share?
    ax = axes[2]
    keys = ["loc_only", "loc_only_maison", "loc_only_collectif", "loc_plus_type", "loc_type_density"]
    labs = [
        "Loc seule\n(tous biens)",
        "Loc seule\n(maisons)",
        "Loc seule\n(collectif)",
        "Loc +\ntype bien",
        "Loc + type\n+ densité",
    ]
    r2s = [100.0 * pred_stats[k]["r2"] for k in keys]
    maes = [pred_stats[k]["mae_pp"] for k in keys]
    x = np.arange(len(keys))
    bars = ax.bar(x, r2s, color=["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728"], alpha=0.88, edgecolor="black")
    for b, m in zip(bars, maes):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"±{m:.1f} pts", ha="center", fontsize=8.3)
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8.3)
    ax.set_ylabel("Part de variance du Land Share expliquée — R² (%)")
    ax.set_title("C. Prédictibilité du Land Share par la localisation (CV 1 km)")

    plt.tight_layout()
    out = out_dir / "01_carte_land_share_idf_et_paris.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def build_interactive_land_share_html(
    val_stock: pl.DataFrame,
    rei_com: pl.DataFrame,
    out_path: Path,
) -> Path:
    """Generate a self-contained interactive Leaflet HTML map of Land Share & LVT by IDF commune/arrondissement."""
    # Aggregate by exact commune / Paris arrondissement (`code_commune`)
    com_stats = (
        val_stock.group_by("code_commune")
        .agg(
            pl.col("code_departement").first(),
            pl.col("couronne").first(),
            pl.col("x_l93").mean().alias("x_l93"),
            pl.col("y_l93").mean().alias("y_l93"),
            pl.col("bdnb_nb_log_parcelle").sum().alias("n_log"),
            (100.0 * pl.col("val_foncier_eur").sum() / pl.col("val_totale_eur").sum()).alias("ls_all"),
            (
                100.0
                * pl.col("val_foncier_eur").filter(pl.col("stock_type") == "maison").sum()
                / pl.col("val_totale_eur").filter(pl.col("stock_type") == "maison").sum()
            ).alias("ls_maison"),
            (
                100.0
                * pl.col("val_foncier_eur").filter(pl.col("stock_type") == "collectif").sum()
                / pl.col("val_totale_eur").filter(pl.col("stock_type") == "collectif").sum()
            ).alias("ls_collectif"),
            pl.col("p_sol_eur_m2").median().alias("p_sol_med"),
            (pl.col("val_foncier_eur").sum() / 1e9).alias("vl_md"),
        )
        .with_columns(
            pl.when(pl.col("code_departement") == "75")
            .then(pl.lit("75056"))
            .otherwise(pl.col("code_commune"))
            .alias("code_commune_rei")
        )
        .join(
            rei_com.select(
                "code_commune_rei",
                "commune_rei",
                "tfpb_taux_cumule_pct",
                "shift_lvt_vs_rei_pct",
            ),
            on="code_commune_rei",
            how="left",
        )
        .filter(pl.col("n_log") >= 20)
    )

    tr = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
    lons, lats = tr.transform(com_stats["x_l93"].to_numpy(), com_stats["y_l93"].to_numpy())

    points_data = []
    for row, lon, lat in zip(com_stats.iter_rows(named=True), lons, lats):
        name = row["commune_rei"] or row["code_commune"]
        if row["code_departement"] == "75":
            arr = int(row["code_commune"][-2:])
            name = f"Paris {arr}e arr."
        points_data.append(
            {
                "c": row["code_commune"],
                "n": name,
                "d": row["code_departement"],
                "lat": round(float(lat), 5),
                "lon": round(float(lon), 5),
                "log": round(float(row["n_log"])),
                "ls": round(float(row["ls_all"]), 1) if row["ls_all"] is not None and np.isfinite(row["ls_all"]) else None,
                "lsm": round(float(row["ls_maison"]), 1) if row["ls_maison"] is not None and np.isfinite(row["ls_maison"]) else None,
                "lsc": round(float(row["ls_collectif"]), 1) if row["ls_collectif"] is not None and np.isfinite(row["ls_collectif"]) else None,
                "psol": round(float(row["p_sol_med"])) if row["p_sol_med"] is not None and np.isfinite(row["p_sol_med"]) else None,
                "vl": round(float(row["vl_md"]), 2),
                "taux": round(float(row["tfpb_taux_cumule_pct"]), 1) if row["tfpb_taux_cumule_pct"] is not None else None,
                "sh": round(float(row["shift_lvt_vs_rei_pct"]), 1) if row["shift_lvt_vs_rei_pct"] is not None else None,
            }
        )

    data_json = json.dumps(points_data, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Carte interactive — Part du Foncier Nu (Land Share) & LVT en Île-de-France</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  #map {{ width: 100vw; height: 100vh; }}
  .panel {{
    position: absolute; top: 12px; right: 12px; z-index: 1000;
    background: rgba(255,255,255,0.95); padding: 12px 14px; border-radius: 8px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2); max-width: 280px; font-size: 13px;
  }}
  .panel h3 {{ margin: 0 0 8px 0; font-size: 15px; }}
  .panel select {{ width: 100%; padding: 5px; margin-bottom: 8px; font-size: 13px; }}
  .legend {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; font-size: 11px; }}
  .grad {{ height: 10px; flex: 1; border-radius: 3px; background: linear-gradient(to right, #2c7bb6, #abd9e9, #ffffbf, #fdae61, #d7191c); }}
</style>
</head>
<body>
<div id="map"></div>
<div class="panel">
  <h3>Foncier Nu & LVT — Île-de-France</h3>
  <label for="metric">Indicateur affiché :</label>
  <select id="metric">
    <option value="ls">Part du foncier nu — Tous biens (%)</option>
    <option value="lsm">Part du foncier nu — Maisons (%)</option>
    <option value="lsc">Part du foncier nu — Collectif (%)</option>
    <option value="psol">Prix du sol nu médian (€/m², log)</option>
    <option value="sh">Transfert LVT vs TFPB réelle 2025 (%)</option>
  </select>
  <div id="legend-labels" class="legend">
    <span id="min-lbl">20 %</span>
    <div class="grad"></div>
    <span id="max-lbl">80 %</span>
  </div>
  <p style="margin:8px 0 0 0; color:#555; font-size:11px;">
    1 280+ communes & arrondissements (BDNB + DVF 2014–2026 + REI 2025). Cliquez ou survolez un cercle.
  </p>
</div>
<script>
const DATA = {data_json};
const map = L.map('map').setView([48.8566, 2.3522], 10);
const planIGN = L.tileLayer(
  'https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={{z}}&TILEROW={{y}}&TILECOL={{x}}',
  {{ attribution: '&copy; IGN Géoplateforme (Plan IGN v2)', maxZoom: 18 }}
);
const osm = L.tileLayer(
  'https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{ attribution: '&copy; OpenStreetMap contributors', maxZoom: 19 }}
);
const orthoIGN = L.tileLayer(
  'https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&FORMAT=image/jpeg&TILEMATRIXSET=PM&TILEMATRIX={{z}}&TILEROW={{y}}&TILECOL={{x}}',
  {{ attribution: '&copy; IGN Géoplateforme (BD ORTHO)', maxZoom: 19 }}
);
planIGN.addTo(map);
L.control.layers({{ 'Plan IGN (libre)': planIGN, 'OpenStreetMap': osm, 'Vue satellite IGN': orthoIGN }}, null, {{ position: 'topleft' }}).addTo(map);

function interpColor(t) {{
  t = Math.max(0, Math.min(1, t));
  const stops = [
    [44, 123, 182],
    [171, 217, 233],
    [255, 255, 191],
    [253, 174, 97],
    [215, 25, 28]
  ];
  const s = t * (stops.length - 1);
  const i = Math.min(Math.floor(s), stops.length - 2);
  const f = s - i;
  const rgb = stops[i].map((c, j) => Math.round(c + f * (stops[i+1][j] - c)));
  return `rgb(${{rgb[0]}},${{rgb[1]}},${{rgb[2]}})`;
}}

let layerGroup = L.layerGroup().addTo(map);

function render(metric) {{
  layerGroup.clearLayers();
  let vmin = 20, vmax = 80, minLbl = '20 %', maxLbl = '80 %';
  if (metric === 'psol') {{ vmin = Math.log10(150); vmax = Math.log10(25000); minLbl = '150 €/m²'; maxLbl = '25 000 €/m²'; }}
  if (metric === 'sh') {{ vmin = -60; vmax = 60; minLbl = '-60 % (gagnant)'; maxLbl = '+60 % (contributeur)'; }}
  document.getElementById('min-lbl').textContent = minLbl;
  document.getElementById('max-lbl').textContent = maxLbl;

  for (const d of DATA) {{
    let raw = d[metric];
    if (raw === null || raw === undefined) continue;
    let val = metric === 'psol' ? Math.log10(Math.max(raw, 50)) : raw;
    let t = (val - vmin) / (vmax - vmin);
    let r = Math.max(4, Math.min(16, Math.sqrt(d.log) / 14));
    let m = L.circleMarker([d.lat, d.lon], {{
      radius: r,
      fillColor: interpColor(t),
      color: '#333',
      weight: 0.6,
      fillOpacity: 0.85
    }});
    m.bindPopup(
      `<b>${{d.n}} (${{d.d}})</b><br/>` +
      `Logements : ${{d.log.toLocaleString('fr-FR')}}<br/>` +
      `<b>Part du foncier nu (tous biens) : ${{d.ls ?? '—'}} %</b><br/>` +
      `• Maisons : ${{d.lsm ?? '—'}} % | Collectif : ${{d.lsc ?? '—'}} %<br/>` +
      `Prix sol nu médian : ${{d.psol ? d.psol.toLocaleString('fr-FR') + ' €/m²' : '—'}}<br/>` +
      `Masse foncière : ${{d.vl}} Md€<br/>` +
      `Taux TFPB 2025 (REI) : ${{d.taux ?? '—'}} %<br/>` +
      `Transfert LVT vs TFPB réelle : ${{d.sh !== null ? (d.sh > 0 ? '+' : '') + d.sh + ' %' : '—'}}`
    );
    m.addTo(layerGroup);
  }}
}}

document.getElementById('metric').addEventListener('change', e => render(e.target.value));
render('ls');
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    logger.info("Interactive HTML map saved: %s (%d communes)", out_path, len(points_data))
    return out_path


def save_deployed_models(
    out_path: Path,
    m3_houses,
    m_appts,
    alpha_hab_by_ring: dict[str, float],
    gares_df: pl.DataFrame,
) -> Path:
    """Persist fitted IDF land-structure models for instant location-based Land Share prediction."""
    payload = {
        "m3_houses": m3_houses,
        "m_appts": m_appts,
        "alpha_hab_by_ring": alpha_hab_by_ring,
        "gares_xy_metro": np.column_stack(
            [
                gares_df.filter(pl.col("is_metro"))["x_l93"].to_numpy(),
                gares_df.filter(pl.col("is_metro"))["y_l93"].to_numpy(),
            ]
        ),
        "gares_xy_heavy": np.column_stack(
            [
                gares_df.filter(pl.col("is_metro") | pl.col("is_rer_train"))["x_l93"].to_numpy(),
                gares_df.filter(pl.col("is_metro") | pl.col("is_rer_train"))["y_l93"].to_numpy(),
            ]
        ),
    }
    joblib.dump(payload, out_path, compress=3)
    logger.info("Saved portable IDF models -> %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path
