# Phase 3 — Droits à bâtir, Validation CAMA réaliste, Appartements/Paris & Simulation LVT IDF

## 1. Validation CAMA réaliste & apport des proxies de droits à bâtir (BDNB + PLU)
| Protocole de validation | Med. Ratio | MdAPE | IAAO COD | IAAO PRD | Petite C. (MdAPE/COD) | Grande C. (MdAPE/COD) |
| --- | --- | --- | --- | --- | --- | --- |
| 5 km CV (base, sans droits à bâtir) | 0.972 | 16.9 % | 35.7 % | 1.317 | 29.1% / 62.3% | 15.9% / 31.9% |
| 5 km CV (+ droits à bâtir BDNB/PLU) | 0.974 | 16.9 % | 34.5 % | 1.299 | 28.0% / 61.9% | 15.9% / 30.7% |
| 1 km CV (+ droits à bâtir BDNB/PLU) | 0.974 | 15.6 % | 33.4 % | 1.294 | 26.8% / 59.1% | 14.6% / 29.8% |
| Temporelle 2014–23 → 2024–26 (GBDT) | 1.076 | 23.0 % | 44.5 % | 1.541 | 39.8% / 81.6% | 21.3% / 39.5% |
| Temporelle 2014–23 → 2024–26 (M3 Joint) | 1.039 | 22.1 % | 47.4 % | 1.610 | 42.5% / 89.3% | 20.4% / 41.6% |
| Temporelle 24–26 — TAB pavillonnaires (200–2000 m²) | 1.082 | 19.2 % | 32.6 % | 1.243 | — | — |

## 2. Extension aux 1,18 M d'appartements (Paris inclus) & test de sur-identification
- **Appartements analysés** : **1 162 272** (dont **356 737** à Paris intra-muros)
- **Coût collectif implicite estimé librement (`M_appts_free`)** : **$c_{\text{coll},2020} = 1200$ €/m²** (ancrage retenu : `2 400 €/m²`)
- **Paris intra-muros** : **Land Share médian = 77.7 %** | **Prix du sol nu médian = 21 642 €/m² de terrain**
- **Effets bâtis collectifs (réf. 1990–2004, DPE D)** : `<1914` (Haussmann/ancien) = **-23.8 %**, `DPE F` = **-2.7 %**, `DPE G` = **-6.9 %**, `bâti patrimonial` = **+6.5 %**.

### Test de continuité Maisons ↔ Appartements (2 065 mailles mixtes 1×1 km)
- **Corrélation spatiale brute** $\text{corr}(\log p_{\text{sol,appart}}, \log p_{\text{sol,maison}})$ = **0.803** | **Après normalisation densité FAR** = **0.920**
- **Élasticité de densité réglementaire** $\hat{\eta}_{\text{FAR}}$ = **0.86** (un doublement du COS/FAR multiplie le prix du m² de sol par **×1.82**)
| Couronne | Mailles 1 km | Sol Maisons (€/m²) | Sol Apparts (€/m²) | FAR (Mais. → App.) | Ratio brut A/M | Ratio normalisé FAR |
| --- | --- | --- | --- | --- | --- | --- |
| paris | 25 | 2 205 € | 20 564 € | 1.08 → 2.92 | ×9.80 | 4.01 |
| petite_couronne | 535 | 792 € | 2 068 € | 0.29 → 1.14 | ×2.60 | 0.81 |
| grande_couronne | 1505 | 366 € | 452 € | 0.21 → 0.68 | ×1.30 | 0.48 |

## 3. Simulation fiscale LVT sur l'ensemble du parc résidentiel d'Île-de-France (dédupliqué par bâtiment-groupe)
- **Parc résidentiel évalué (BDNB + Cadastre  réconcilié INSEE RP)** : **1 536 767 bâtiments-groupes** (**5 950 901 logements**)
- **Patrimoine résidentiel total IDF (2025  taux neutralisés)** : **2 275 Md€**
- **Dont valeur du foncier nu** : **1 325 Md€** (**Land Share agrégé = 58.2 %**)
- **Dont valeur du bâti** : **950 Md€**
- **Pour lever 10 Md€/an à recettes constantes** : taxe foncière uniforme sur valeur totale = **0.44 %** vs **LVT pure = 0.75 %** (statique) / **0.79 %** (post-capitalisation BCE) / **0.96 %** (perpétuité long terme r=3,5%).

### A. Masse foncière & transfert fiscal par département
| Dép. | Logements | Valeur totale | Foncier nu | Land Share | Sol médian (€/m²) | Transfert LVT vs TF unif. |
| --- | --- | --- | --- | --- | --- | --- |
| 75 | 1 378 746 | 818 Md€ | 636 Md€ | 77.7 % | 20 807 € | +33.5 % |
| 92 | 822 078 | 347 Md€ | 226 Md€ | 65.1 % | 2 206 € | +11.7 % |
| 93 | 724 403 | 179 Md€ | 79 Md€ | 44.3 % | 682 € | -23.9 % |
| 94 | 655 912 | 211 Md€ | 113 Md€ | 53.5 % | 993 € | -8.1 % |
| 78 | 645 897 | 229 Md€ | 105 Md€ | 46.0 % | 453 € | -21.0 % |
| 91 | 569 550 | 161 Md€ | 57 Md€ | 35.4 % | 376 € | -39.2 % |
| 95 | 508 009 | 143 Md€ | 53 Md€ | 36.9 % | 468 € | -36.6 % |
| 77 | 646 306 | 187 Md€ | 56 Md€ | 29.8 % | 258 € | -48.9 % |

### B. Gagnants / Perdants par couronne & typologie (par logement, pour 10 Md€/an)
| Segment | Logements | Foncier nu | Land Share | TF uniforme / log | LVT pure / log | Variation (%) |
| --- | --- | --- | --- | --- | --- | --- |
| paris_maison | 4 766 | 4 Md€ | 65.1 % | 5 480 € | 6 126 € | +11.8 % |
| paris_collectif | 1 373 980 | 632 Md€ | 77.8 % | 2 598 € | 3 471 € | +33.6 % |
| petite_couronne_maison | 302 735 | 109 Md€ | 61.4 % | 2 576 € | 2 714 € | +5.4 % |
| petite_couronne_collectif | 1 899 658 | 309 Md€ | 55.3 % | 1 296 € | 1 230 € | -5.1 % |
| grande_couronne_maison | 971 376 | 183 Md€ | 44.0 % | 1 878 € | 1 420 € | -24.4 % |
| grande_couronne_collectif | 1 398 386 | 88 Md€ | 28.9 % | 958 € | 475 € | -50.4 % |

### C. Progressivité redistributive par décile de revenu Filosofi 200 m
| Décile | Revenu méd. | Part maisons | Land Share | TF uniforme / log | LVT pure / log | Variation (%) |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | 19 358 € | 72.9 % | 38.6 % | 858 € | 569 € | -33.6 % |
| D2 | 22 504 € | 81.3 % | 43.7 % | 1 192 € | 895 € | -24.9 % |
| D3 | 24 454 € | 85.5 % | 44.4 % | 1 307 € | 997 € | -23.7 % |
| D4 | 26 053 € | 87.5 % | 46.7 % | 1 418 € | 1 137 € | -19.8 % |
| D5 | 27 527 € | 89.0 % | 47.3 % | 1 468 € | 1 193 € | -18.7 % |
| D6 | 28 982 € | 89.6 % | 51.0 % | 1 595 € | 1 398 € | -12.3 % |
| D7 | 30 577 € | 88.9 % | 54.4 % | 1 696 € | 1 584 € | -6.6 % |
| D8 | 32 690 € | 86.4 % | 59.4 % | 1 832 € | 1 869 € | +2.0 % |
| D9 | 35 719 € | 80.1 % | 66.0 % | 2 114 € | 2 396 € | +13.3 % |
| D10 | 42 136 € | 71.0 % | 75.4 % | 3 313 € | 4 291 € | +29.5 % |

## 4. Figures générées (`reports/phase3/`)
- `01_cama_validation_realiste_et_droits_batir.png` : Gain des droits à bâtir et validation CAMA (5 km vs 1 km vs temporelle).
- `02_appartements_paris_et_continuite_maisons.png` : Courbe d'âge collective & test de continuité sur-identifié Maisons ↔ Appartements.
- `03_carte_foncier_nu_idf_et_paris.png` : Carte du foncier nu sur toute l'IDF + zoom 250 m sur Paris & Petite Couronne.
- `04_simulation_lvt_et_redistribution.png` : Masse foncière par département, gagnants/perdants et progressivité Filosofi D1–D10.
