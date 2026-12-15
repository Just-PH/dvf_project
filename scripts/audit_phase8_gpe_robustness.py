"""Robustness checks for Phase 8A GPE stacked DiD (audit by Claude)."""

import json
import sys

import numpy as np
import polars as pl
import statsmodels.api as sm

import lvt_idf.analysis.phase8_longitudinal_gpe_rents as m

ROOT = sys.argv[1]
panel = pl.read_parquet(f"{ROOT}/data/processed/panel_idf_enriched.parquet")
gares = f"{ROOT}/data/interim/idfm_gares.parquet"
ORIG = list(m.GPE_NEW_STATIONS)


def build(stations):
    m.GPE_NEW_STATIONS = stations
    _, df = m.run_gpe_metro_did_study(panel, gares)
    return df


def fit(df, trend=False, label=""):
    df = df.with_columns((pl.col("cohort") + "_" + pl.col("quarter")).alias("cq"))
    y = df["log_pm2"].to_numpy()
    tr = df["treated"].to_numpy().astype(float)
    ry = np.clip(df["rel_year"].to_numpy(), -6, 3)
    ctrl = [
        np.log(
            np.maximum(df["surface_bati_residentiel"].fill_null(50.0).to_numpy(), 9.0)
        ),
        (df["segment"] == "maison_simple").cast(pl.Float64).to_numpy(),
        df["nb_pieces"].fill_null(3.0).to_numpy(),
        (df["annee_construction_best"].fill_null(1975.0).to_numpy() - 1975.0) / 50.0,
    ]
    cols = [tr * ((ry >= -3) & (ry <= -1)), tr * (ry >= 0)]
    if trend:
        # cohort-specific treated linear trend in event time (Dobkin-style / trend-adjusted DiD)
        for c in np.unique(df["cohort"].to_numpy()):
            cc = (df["cohort"].to_numpy() == c).astype(float)
            cols.append(tr * cc * df["rel_year"].to_numpy())
    X = np.column_stack(cols + ctrl)
    _, ci, cn = np.unique(
        df["cell_250m"].to_numpy(), return_inverse=True, return_counts=True
    )
    _, qi, qn = np.unique(df["cq"].to_numpy(), return_inverse=True, return_counts=True)

    def dm(v):
        z = v.astype(float).copy()
        for _ in range(40):
            z -= (np.bincount(ci, weights=z) / cn)[ci]
            z -= (np.bincount(qi, weights=z) / qn)[qi]
        return z

    yd = dm(y)
    Xd = np.column_stack([dm(X[:, j]) for j in range(X.shape[1])])
    st = df["nearest_station"].to_numpy()
    o_cell = sm.OLS(yd, Xd).fit(
        cov_type="cluster", cov_kwds={"groups": df["cell_250m"].to_numpy()}
    )
    o_st = sm.OLS(yd, Xd).fit(cov_type="cluster", cov_kwds={"groups": st})
    # Wild cluster bootstrap (Rademacher, station clusters, null imposed) for post coef
    rng = np.random.default_rng(0)
    Xr = np.delete(Xd, 1, axis=1)
    br = np.linalg.lstsq(Xr, yd, rcond=None)[0]
    fit_r, u_r = Xr @ br, yd - Xr @ br
    _, si = np.unique(st, return_inverse=True)
    G = si.max() + 1
    t0 = o_st.tvalues[1]
    tb = []
    for _ in range(999):
        w = rng.choice([-1.0, 1.0], G)[si]
        yb = fit_r + u_r * w
        ob = sm.OLS(yb, Xd).fit(cov_type="cluster", cov_kwds={"groups": st})
        tb.append(ob.tvalues[1])
    p_wcb = float(np.mean(np.abs(tb) >= abs(t0)))
    pct = lambda b: round(100 * (np.exp(b) - 1), 2)
    r = {
        "label": label,
        "N": len(y),
        "n_stations": int(G),
        "antic_pct": pct(o_cell.params[0]),
        "post_pct": pct(o_cell.params[1]),
        "t_post_cell": round(float(o_cell.tvalues[1]), 2),
        "t_post_station": round(float(t0), 2),
        "p_wild_station": round(p_wcb, 3),
    }
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r


out = []
df0 = build(ORIG)
out.append(fit(df0, label="A. baseline Gemini (reproduction)"))
out.append(
    fit(df0, trend=True, label="B. baseline + tendance linéaire traités×cohorte")
)

fixed = [
    s if not s[0].startswith("Villejuif") else (s[0], s[1], s[2], 2024.48) for s in ORIG
]
fixed += [
    ("Porte de Clichy", "METRO 14", "M14_Nord_2020", 2020.95),
    ("Maison Blanche", "METRO 14", "M14_GPE_2024", 2024.48),
]
df1 = build(fixed)
out.append(
    fit(
        df1,
        label="C. stations corrigées (Villejuif 06/2024, +Porte de Clichy, +Maison Blanche)",
    )
)
df2 = df1.filter(pl.col("nearest_station") != "Saint-Denis Pleyel")
out.append(fit(df2, label="D. C sans Pleyel (village olympique)"))
out.append(fit(df2, trend=True, label="E. D + tendance linéaire"))
out.append(
    fit(
        df1.filter(pl.col("segment") == "appartement_simple"),
        label="F. C appartements seuls",
    )
)
for coh in ["M14_Nord_2020", "M4_Sud_2022", "M11_Est_2024", "M14_GPE_2024"]:
    out.append(fit(df2.filter(pl.col("cohort") == coh), label=f"G. D cohorte {coh}"))
with open(sys.argv[2], "w") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
