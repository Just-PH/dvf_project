# Phase 0 — Audit quantitatif DVF & Cadastre en Île-de-France (2014–2026 S1)

## 1. Comptabilité de filtrage (Waterfall)
- **Lignes brutes DGFiP (IDF, 2014–2026 S1)** : 5 561 004
- **Mutations brutes** : 2 561 415
- **Mutations `Vente` valides (`5 000 € ≤ prix ≤ 50 M€`)** : 2 169 346
- **Géolocalisation Lambert-93 (`EPSG:2154`)** : **97.6 %** sur parcelle cadastrale exacte, **99.7 %** au total avec fallback section.
- **Validation de la déduplication foncière** : sur les maisons individuelles mono-parcelle appariées au cadastre, **99.0 %** ont un ratio `surface_terrain_dvf / surface_cadastrale` compris entre `0,95` et `1,05`.
- **Ventes répétées (*repeat sales*)** : **42 418 parcelles** de maisons mono-parcelle vendues ≥ 2 fois sur la période (**89 904 transactions**).

### Répartition brute par `nature_mutation`
| Nature | Mutations |
| --- | --- |
| Vente | 2 220 673 |
| Vente en l'état futur d'achèvement | 308 451 |
| Echange | 12 880 |
| Adjudication | 10 247 |
| Expropriation | 5 346 |
| Vente terrain à bâtir | 3 818 |

## 2. Taxonomie économique des ventes (`segment`)
| segment | N_mutations | Part_% | Prix_med_EUR | Surf_bati_med | Surf_terr_med | Prix_m2_bati_med | Prix_m2_terr_med | Dist_CBD_med_km | Match_cad_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| appartement_simple | 1 180 573 | 54.4 | 238 300.0 | 54.0 | 105.0 | 5 250.0 | — | 8.8 | 98.2 |
| maison_simple | 469 303 | 21.6 | 319 050.0 | 94.0 | 421.0 | 3 425.4 | 784.7 | 23.7 | 97.4 |
| vente_complexe_ou_bloc | 271 118 | 12.5 | 330 600.0 | 94.0 | 774.0 | — | — | 13.6 | 96.3 |
| dependance_seule | 157 055 | 7.2 | 23 000.0 | — | 333.0 | — | — | 6.8 | 98.5 |
| tab_explicite | 35 548 | 1.6 | 148 000.0 | — | 486.0 | — | 319.5 | 31.6 | 93.3 |
| terrain_nu_urbain | 30 118 | 1.4 | 130 000.0 | — | 382.0 | — | 295.7 | 28.6 | 93.3 |
| terrain_agricole_naturel | 25 631 | 1.2 | 40 000.0 | — | 3 922.0 | — | 9.4 | 41.9 | 90.5 |

## 3. Structure territoriale par département
| Dep | appartement_simple | maison_simple | tab_explicite | terrain_nu_urbain | terrain_agricole_naturel | TAB_med_EUR_m2 | Maison_med_EUR_m2_bati |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 75 | 369 838 | 1 240 | 104 | 202 | 26 | 5 249.6 | 13 269.0 |
| 92 | 206 370 | 26 147 | 969 | 1 642 | 112 | 1 377.4 | 7 335.9 |
| 93 | 111 323 | 46 755 | 2 036 | 2 029 | 328 | 578.1 | 3 713.2 |
| 94 | 137 632 | 40 066 | 1 982 | 1 997 | 352 | 648.9 | 4 758.1 |
| 78 | 110 650 | 83 602 | 5 393 | 6 372 | 6 042 | 296.0 | 3 635.9 |
| 91 | 86 552 | 83 153 | 8 496 | 4 101 | 3 652 | 325.0 | 3 260.3 |
| 95 | 79 142 | 74 060 | 3 658 | 5 183 | 3 690 | 380.4 | 3 428.6 |
| 77 | 79 066 | 114 280 | 12 910 | 8 592 | 11 429 | 246.4 | 2 763.6 |

## 4. Biais de sélection spatial des terrains à bâtir & domaines de sur-identification
| Couronne | Communes | Communes_avec_TAB | Communes_avec_Nu_Urb | Km2_Maisons>=5 | Km2_Maisons>=5_et_TAB>=3 | Km2_Mixte_M>=10_A>=10 |
| --- | --- | --- | --- | --- | --- | --- |
| paris | 20 | 11 | 20 | 42 | 7 | 31 |
| petite_couronne | 123 | 121 | 123 | 622 | 464 | 548 |
| grande_couronne | 1 157 | 1 003 | 1 136 | 4 636 | 2 221 | 1 609 |

## 5. Dynamique annuelle et cycle immobilier (2014–2026 S1)
| annee | Apparts | Maisons | TAB_AB | Nu_Urbain | Appart_med_EUR_m2 | Maison_med_EUR_m2 | TAB_med_EUR_m2 | Cadastre_exact_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 014 | 76 379 | 30 972 | 2 549 | 2 383 | 4 753.1 | 3 142.9 | 316.1 | 95.2 |
| 2 015 | 88 192 | 35 083 | 2 821 | 2 380 | 4 791.2 | 3 072.3 | 304.5 | 96.1 |
| 2 016 | 90 931 | 37 584 | 3 373 | 2 606 | 4 695.7 | 3 118.4 | 328.0 | 96.3 |
| 2 017 | 103 722 | 42 724 | 3 952 | 2 789 | 4 916.7 | 3 188.4 | 323.8 | 96.6 |
| 2 018 | 100 460 | 41 151 | 3 408 | 2 817 | 5 000.0 | 3 274.6 | 325.5 | 97.0 |
| 2 019 | 108 062 | 44 086 | 3 282 | 2 762 | 5 145.5 | 3 352.3 | 321.9 | 97.4 |
| 2 020 | 95 730 | 40 841 | 3 099 | 2 300 | 5 233.1 | 3 478.3 | 332.7 | 97.7 |
| 2 021 | 109 416 | 47 026 | 3 775 | 2 753 | 5 552.9 | 3 693.2 | 309.1 | 97.9 |
| 2 022 | 111 214 | 42 693 | 3 434 | 2 704 | 5 923.9 | 3 905.0 | 307.6 | 98.2 |
| 2 023 | 86 633 | 30 851 | 2 131 | 2 147 | 5 785.7 | 3 784.8 | 334.8 | 98.6 |
| 2 024 | 76 330 | 27 813 | 1 413 | 1 799 | 5 554.8 | 3 560.3 | 307.4 | 99.0 |
| 2 025 | 90 174 | 33 603 | 1 573 | 1 782 | 5 661.9 | 3 529.4 | 331.7 | 99.5 |
| 2 026 | 43 330 | 14 876 | 738 | 896 | 5 705.1 | 3 500.0 | 330.0 | 99.8 |

## 6. Figures diagnostiques générées
- `01_volumes_et_cycle_prix.png` : Volumes annuels et indice des prix médians (base 100 = 2015).
- `02_gradient_spatial_cbd.png` : Gradient de prix au m² bâti et au m² terrain selon la distance à Châtelet.
- `03_biais_selection_tab.png` : Biais de sélection spatial des TAB vs maisons/appartements.
- `04_zones_coexistence_spatiale.png` : Cartes des mailles 1×1 km de coexistence (Maisons+TAB et Maisons+Appartements).
- `05_qualite_cadastre_et_surfaces.png` : Appariement cadastral par année et concordance des surfaces DVF/Cadastre.
