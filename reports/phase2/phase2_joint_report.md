# Phase 2 — Modèle Joint M3, Benchmark M4, RDD Frontière PLU & Transmission BCE

## 1. Benchmark multi-modèles sur TAB hors-échantillon (CV spatiale par blocs de 5×5 km)
| Modèle | Med. Ratio | MdAPE | IAAO COD | IAAO PRD | IAAO PRB | Petite C. (MdAPE/COD) | Grande C. (MdAPE/COD) | c_2020 (€/m²) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1_2000_lin | 0.946 | 22.1 % | 41.7 % | 1.532 | -0.165 | 40.8% / 79.1% | 20.7% / 36.0% | — |
| M2_houses_clean | 0.860 | 24.1 % | 41.1 % | 1.497 | -0.124 | 37.1% / 76.5% | 23.1% / 35.7% | 1760 |
| M3_joint_strict | 0.979 | 18.5 % | 37.4 % | 1.388 | -0.123 | 33.8% / 65.1% | 17.3% / 33.3% | 1709 |
| M3_joint_ipw | 0.969 | 20.1 % | 39.1 % | 1.375 | -0.090 | 32.0% / 63.2% | 19.0% / 35.6% | 1711 |
| M3_joint_shift | 0.970 | 20.1 % | 39.1 % | 1.375 | -0.090 | 32.1% / 63.2% | 19.0% / 35.6% | 1714 |
| M4_tab_only_gbdt | 0.972 | 16.8 % | 35.8 % | 1.317 | -0.101 | 28.7% / 63.5% | 15.9% / 31.9% | — |
| M4_joint_gbdt | 1.048 | 22.2 % | 40.5 % | 1.748 | -0.454 | 47.0% / 74.2% | 19.9% / 36.1% | — |

- **Prime explicite terrain viabilisé/TAB (`M3_joint_shift`, $\delta_{\text{TAB}}$)** : **+1.1 %** (écart systématique entre un TAB nu libre de construction et le foncier sous-jacent d'une maison occupée).

## 2. Quantification d'incertitude parcellaire (Mondrian Spatial Conformal Prediction)
| Modèle (IC nominal) | Couverture empirique | Facteur multiplicatif médian | Petite Couronne | Grande Couronne |
| --- | --- | --- | --- | --- |
| M3_joint_ipw (80%) | 80.0 % | ×1.58 (±58%) | 80.1% (×2.43) | 80.0% (×1.58) |
| M3_joint_ipw (90%) | 90.0 % | ×2.16 (±116%) | 89.8% (×3.55) | 90.0% (×2.16) |
| M4_joint_gbdt (80%) | 80.0 % | ×1.66 (±66%) | 80.2% (×3.58) | 80.0% (×1.66) |
| M4_joint_gbdt (90%) | 90.0 % | ×2.41 (±141%) | 89.7% (×6.55) | 90.0% (×2.41) |

## 3. Quasi-expérience : Discontinuité spatiale (RDD) à la frontière PLU (`Zone U` vs `Zones A / N`)
Effets fixes commune + contrôles distance linéaire de chaque côté + $\log(\text{surface})$ + effets fixes année (SE clusterisés par commune) :
| Fenêtre | N terrains nus | Communes | Médiane Zone U | Médiane Zones A/N | Δ log(p_L) (± SE) | Multiplicateur U / (A,N) |
| --- | --- | --- | --- | --- | --- | --- |
| ±200 m | 49 232 | 848 | 257 € | 13.0 € | +1.264 (±0.037) | ×3.54 |
| ±300 m | 57 378 | 882 | 271 € | 10.5 € | +1.407 (±0.038) | ×4.08 |
| ±500 m | 64 558 | 903 | 283 € | 8.3 € | +1.575 (±0.036) | ×4.83 |

## 4. Contrôle & Transmission des taux directeurs BCE / crédit immobilier (`2014–2026 S1`)
- **Foncier nu pur (M3, $\Delta_4 \log p_L$ sur $\Delta_4$ taux crédit FR lag 4m)** : **-5.15 % par +1 pp** (SE HAC = 1.02 %, t = -5.04, $R^2$ = 0.33)
- **Maisons prix total ($\Delta_4 \log P$ sur $\Delta_4$ taux crédit FR lag 4m)** : **-3.13 % par +1 pp** (SE HAC = 1.23 %, t = -2.55, $R^2$ = 0.25)
- **Coût de construction BT01 ($\Delta_4 \log \text{BT01}$ sur $\Delta_4$ taux crédit FR)** : **+0.69 % par +1 pp** (SE HAC = 0.73 %, t = 0.95)
- **Foncier nu pur sur taux de dépôt BCE (`DFR` lag 4m)** : **-2.65 % par +1 pp** (SE HAC = 0.40 %, t = -6.57)
- **Hétérogénéité spatiale de transmission dans M3** : `rate × petite_couronne` = **+0.0020** ; `rate × log_dist_cbd (std)` = **+0.0171**.

### Capitalisation implicite d'une LVT dans la valeur vénale du foncier
| Taux LVT annuel | Baisse valeur foncière (empirique BCE) | Baisse valeur foncière (perpétuité r=3,5%) | Assiette nette (emp.) | Assiette nette (perp.) |
| --- | --- | --- | --- | --- |
| 0.5 % / an | -2.5 % | -12.5 % | 97.5 % | 87.5 % |
| 1.0 % / an | -5.0 % | -22.2 % | 95.0 % | 77.8 % |
| 1.5 % / an | -7.4 % | -30.0 % | 92.6 % | 70.0 % |
| 2.0 % / an | -9.8 % | -36.4 % | 90.2 % | 63.6 % |

## 5. Figures générées (`reports/phase2/`)
- `01_benchmark_m1_m2_m3_m4.png` : Comparaison M1, M2, M3 Joint et M4 GBDT sur TAB hors-échantillon.
- `02_rdd_frontiere_plu.png` : Discontinuité spatiale (RDD) des prix fonciers à la frontière PLU U ↔ A/N.
- `03_transmission_bce_et_capitalisation.png` : Cycle foncier vs maisons vs BT01, transmission taux BCE/crédit et assiette purgée des taux.
- `04_conformal_et_non_linearite_surface.png` : Rendements décroissants de la surface parcellaire et intervalles Conformal Prediction.
- `05_champ_spatial_foncier_nu_idf.png` : Champ spatial continu du foncier nu normalisé (500 m², 2020Q1, taux BCE neutralisés).
