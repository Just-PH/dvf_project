# Phase 1 — Enrichissement & Premiers Tests d'Identifiabilité (Maisons → Validation aveugle TAB)

## 1. Échantillon enrichi & couverture des sources open data
- **Maisons individuelles (`maison_simple`)** : 462 357 transactions
- **Terrains à bâtir explicites (`tab_explicite`  hors-échantillon)** : 37 138 transactions
- **Couverture BDNB année de construction (Maisons)** : **94.9 %**
- **Couverture DPE observé (Maisons)** : **37.0 %**
- **Couverture zonage PLU GPU** : **95.4 %** (Maisons) / **92.9 %** (TAB)
- **Couverture Filosofi 200 m** : **99.9 %** (Maisons) / **99.1 %** (TAB)
- **Protocole de validation** : **CV spatiale par blocs de 5×5 km** (5 folds stratifiés par couronne). Tous les modèles sont entraînés **exclusivement sur les maisons bâties** et évalués à l'aveugle sur les **TAB des blocs tenus à l'écart**.

## 2. Benchmark M1 (Résiduel) vs M2 (Builder's Model libre & ancré)
| Modèle | c_2020 (€/m²) | γ (élasticité surf.) | V_L ≤ 0 (train) | TAB Med. Ratio | TAB MdAPE | TAB COD (IAAO) | TAB PRD | TAB PRB | Maisons R² log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1_1600_lin | 1600 | 0.249 | 1.5 % | 1.104 | 25.1 % | 39.6 % | 1.584 | -0.226 | — |
| M1_2000_lin | 2000 | 0.247 | 2.9 % | 0.915 | 24.6 % | 42.4 % | 1.544 | -0.156 | — |
| M1_2400_lin | 2400 | 0.246 | 5.3 % | 0.737 | 33.3 % | 46.9 % | 1.503 | -0.082 | — |
| M1_2000_dpe | 2000 | 0.248 | 3.9 % | 0.825 | 27.7 % | 43.9 % | 1.522 | -0.120 | — |
| M1_2000_nodepr | 2000 | 0.270 | 10.0 % | 0.592 | 43.9 % | 48.5 % | 1.453 | -0.022 | — |
| M2_free | 1763 | 0.314 | 0.0 % | 0.777 | 30.1 % | 44.4 % | 1.482 | -0.071 | 0.696 |
| M2_anc_1600 | 1600 | 0.297 | 0.0 % | 0.848 | 26.1 % | 42.4 % | 1.511 | -0.117 | 0.695 |
| M2_anc_2000 | 2000 | 0.335 | 0.0 % | 0.693 | 35.9 % | 47.5 % | 1.444 | -0.009 | 0.696 |
| M2_anc_2400 | 2400 | 0.364 | 0.0 % | 0.593 | 44.2 % | 52.4 % | 1.403 | +0.067 | 0.692 |

- **Accord épistémique inter-modèles (`M1_2000_lin` vs `M2_anc_2000`)** : **27.1 %** des maisons ont un écart ≤ 15 % sur le prix foncier normalisé $p_L(s)$ ; **22.8 %** divergent de ≥ 30 %.
- **Test d'identifiabilité sans ancrage (`M2_free`)** : estimé librement sur les seules maisons bâties, le coût implicite de construction est **c_2020 = 1763 ± 7 €/m²**.

## 3. Performance par couronne (Petite vs Grande Couronne)
| Couronne | N TAB | Land Share méd. (M2) | M1 Ratio / MdAPE | M2 ancré Ratio / MdAPE | M2 COD | M2 PRD |
| --- | --- | --- | --- | --- | --- | --- |
| petite_couronne | 4 742 | 56.1 % | 1.011 / 37.8% | 0.832 / 36.8% | 74.5 % | 2.208 |
| grande_couronne | 32 339 | 40.2 % | 0.906 / 23.4% | 0.681 / 35.8% | 42.4 % | 1.324 |

## 4. Ablation progressive des sources de données (sur `M2_anc_2000`)
| Étape d'enrichissement | Maisons R² log | Maisons MdAPE | TAB Med. Ratio | TAB MdAPE | TAB COD | TAB PRD | γ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. DVF seul | 0.6321 | 15.1 % | 0.571 | 46.3 % | 55.7 % | 1.405 | 0.359 |
| 2. +Cadastre/PLU | 0.6344 | 15.0 % | 0.577 | 45.7 % | 54.0 % | 1.390 | 0.373 |
| 3. +BDNB bâti | 0.6477 | 14.7 % | 0.716 | 33.6 % | 45.5 % | 1.438 | 0.350 |
| 4. +DPE | 0.6504 | 14.7 % | 0.767 | 30.0 % | 43.7 % | 1.455 | 0.341 |
| 5. +IDFM/Filosofi | 0.6955 | 13.4 % | 0.693 | 35.9 % | 47.5 % | 1.444 | 0.335 |

## 5. Paramètres structurels estimés (`M2_anc_2000`, moyenne ± écart-type sur 5 folds spatiaux)
### A. Contribution du bâti (âge/patrimoine, DPE, matériaux)
| Variable bâti | β (± sd folds) | Impact multiplicatif sur V_B |
| --- | --- | --- |
| period_pre_1914 | -0.190 (±0.005) | -17.3 % |
| period_1914_1944 | -0.169 (±0.005) | -15.6 % |
| period_1945_1960 | -0.175 (±0.005) | -16.0 % |
| period_1961_1974 | -0.136 (±0.003) | -12.7 % |
| period_1975_1989 | -0.092 (±0.004) | -8.8 % |
| period_2005_2014 | +0.000 (±0.003) | +0.0 % |
| period_post_2015 | -0.027 (±0.006) | -2.6 % |
| dpe_A | -0.040 (±0.006) | -3.9 % |
| dpe_B | +0.010 (±0.006) | +1.0 % |
| dpe_C | +0.007 (±0.002) | +0.7 % |
| dpe_E | -0.065 (±0.001) | -6.3 % |
| dpe_F | -0.162 (±0.003) | -14.9 % |
| dpe_G | -0.307 (±0.004) | -26.5 % |
| mat_pierre | -0.015 (±0.002) | -1.5 % |
| mat_meuliere | +0.072 (±0.002) | +7.5 % |
| bati_patrimonial | +0.118 (±0.011) | +12.5 % |
| has_dependance | +0.010 (±0.001) | +1.0 % |

### B. Fondamentaux du foncier (zonage PLU & aménités)
| Variable foncier | α (± sd folds) | Impact sur p_L(s) |
| --- | --- | --- |
| plu_AUc | +0.081 (±0.025) | +8.5 % |
| plu_AUs | +0.021 (±0.028) | +2.2 % |
| plu_N | -0.098 (±0.019) | -9.3 % |
| plu_A | +0.026 (±0.014) | +2.6 % |
| log_dist_rail | -0.026 (±0.003) | élasticité std |
| log_rev_moy | +0.334 (±0.014) | élasticité std |
| log_pop_dens | +0.126 (±0.005) | élasticité std |
| is_qpv | -0.015 (±0.002) | -1.5 % |

## 6. Figures générées (`reports/phase1/`)
- `01_validation_aveugle_tab.png` : Prédiction aveugle sur TAB, biais par distance au CBD et scores IAAO.
- `02_courbe_age_et_dpe.png` : Courbe non monotone de dépréciation/patrimoine et valeur verte DPE.
- `03_residus_negatifs_et_land_share.png` : Résidus négatifs M1, Land Share spatial et test de procyclicité 2014–2026.
- `04_desaccord_inter_modeles_m1_m2.png` : Carte et distribution de l'incertitude épistémique M1 vs M2.
- `05_ablation_donnees_et_plu_rdd.png` : Gain marginal des données sur le foncier nu et décote réglementaire PLU.
