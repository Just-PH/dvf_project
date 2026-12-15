# Phase 7 — Généralisation Métropole dense (75, 92, 93, 94 — 80 % de la masse foncière IDF)

Extension complète du CAMA par **Graphe Parcellaire Anisotrope + Bruit ambiant officiel 2025 ($L_{\text{den}}$) + « Vide autour » 50 m** aux **4 départements du cœur métropolitain** (**124 communes + 20 arrondissements**, **~920 000 ventes résidentielles**, **~187 000 parcelles uniques**) :

---

## 1. Bilan CAMA IAAO par département (Appartements & Maisons — 0 variable sociale)

*(Normes officielles IAAO : COD `<= 15 %` résidentiel homogène / `<= 20 %` hétérogène, PRB `[-0.05 ; +0.05]`, Ratio médian `[0.90 ; 1.10]`)*

| Segment & Département | Ventes | $\sigma_{\text{tx}}$ diracien | COD Baseline lisse | COD brut (Graphe) | **COD débruité (Graphe)** | MdAPE | PRD | **IAAO PRB** | **2024–26 COD débruité** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Paris (75) — Appartements** | 361,598 | 13.7 % | 20.0 % | 18.6 % | **13.9 %** | 11.5 % | 1.068 | **-0.039** | **13.2 %** |
| **Hauts-de-Seine (92) — Appartements** | 202,020 | 11.2 % | 17.8 % | 15.3 % | **11.6 %** | 10.5 % | 1.041 | **-0.040** | **9.9 %** |
| **Seine-Saint-Denis (93) — Appartements** | 88,717 | 11.6 % | 16.9 % | 13.1 % | **8.5 %** | 10.1 % | 1.031 | **-0.040** | **6.7 %** |
| **Val-de-Marne (94) — Appartements** | 129,118 | 10.9 % | 17.0 % | 13.7 % | **9.8 %** | 10.1 % | 1.033 | **-0.041** | **7.8 %** |
| **Hauts-de-Seine (92) — Maisons** | 25,691 | 13.3 % | 29.5 % | 21.8 % | **18.0 %** | 14.6 % | 1.085 | **-0.100** | **17.9 %** |
| **Seine-Saint-Denis (93) — Maisons** | 44,681 | 12.3 % | 19.7 % | 17.1 % | **13.3 %** | 12.0 % | 1.058 | **-0.118** | **13.6 %** |
| **Val-de-Marne (94) — Maisons** | 39,163 | 12.7 % | 24.4 % | 18.2 % | **14.3 %** | 12.5 % | 1.065 | **-0.085** | **13.2 %** |

---

## 2. Externalités micro-spatiales intra-250 m : Paris vs Petite Couronne (92, 93, 94)

Effets conditionnels sur le **foncier nu implicite** à l'intérieur d'un **carré de 250 m × 250 m** (erreurs-types clusterisées par parcelle) :

| Département & Segment | $N$ | **+10 dB bruit routier $L_{\text{den}}$** | **+10 pts « vide autour » (50 m)** | **+10 m hauteur voisins (50 m)** | Proximité fleuve (`< 150 m`) | Proximité autoroute (`< 150 m`) |
|---|---:|---:|---:|---:|---:|---:|
| **Paris (75) — Appartements** | 361,515 | **-0.23 % (`t=-1.9`)** | **+0.53 % (`t=8.5`)** | +0.25 % (`t=0.9`) | -0.04 % (`t=-0.1`) | -4.02 % (`t=-5.2`) |
| **Hauts-de-Seine (92) — Appartements** | 201,376 | **-1.77 % (`t=-6.7`)** | **-0.25 % (`t=-2.3`)** | -0.91 % (`t=-1.7`) | +1.98 % (`t=1.0`) | -2.20 % (`t=-2.9`) |
| **Seine-Saint-Denis (93) — Appartements** | 86,674 | **-1.92 % (`t=-4.0`)** | **-0.33 % (`t=-2.0`)** | -1.25 % (`t=-1.7`) | -2.77 % (`t=-1.2`) | -5.36 % (`t=-4.0`) |
| **Val-de-Marne (94) — Appartements** | 127,756 | **-1.68 % (`t=-3.7`)** | **-0.31 % (`t=-1.9`)** | +1.22 % (`t=1.3`) | +2.16 % (`t=1.3`) | -2.29 % (`t=-2.3`) |
| **Hauts-de-Seine (92) — Maisons** | 23,454 | **-1.04 % (`t=-1.5`)** | **-0.99 % (`t=-4.4`)** | +0.31 % (`t=0.2`) | +3.28 % (`t=1.2`) | -0.76 % (`t=-0.7`) |
| **Seine-Saint-Denis (93) — Maisons** | 42,172 | **-1.27 % (`t=-2.1`)** | **-0.69 % (`t=-3.2`)** | -2.04 % (`t=-1.2`) | +0.84 % (`t=0.6`) | -1.03 % (`t=-1.1`) |
| **Val-de-Marne (94) — Maisons** | 36,604 | **-1.09 % (`t=-1.9`)** | **-0.24 % (`t=-1.1`)** | -0.78 % (`t=-0.5`) | +0.97 % (`t=0.8`) | -0.21 % (`t=-0.2`) |

---

## Figures
- [01_metropole_noise_openspace_land_maps.png](01_metropole_noise_openspace_land_maps.png)
- [02_metropole_cama_iaao_by_dep.png](02_metropole_cama_iaao_by_dep.png)
- [03_metropole_micro_externalities_75_92_93_94.png](03_metropole_micro_externalities_75_92_93_94.png)
