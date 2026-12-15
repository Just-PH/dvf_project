# Phase 8A — Cycle de taux 2022–2025 et capitalisation des nouvelles stations de métro (séries observées)

> Version révisée après l'audit de la Phase 8 (`reports/phase8_audit/claude_audit_phase8.md`) : liste des stations corrigée, inférence par station (wild bootstrap), test de pré-tendance, et lecture de l'IRL comme indice nominal de révision.

Toutes les séries de cette phase sont **observées** (aucune sortie du modèle `M3`) : indice hédonique des terrains à bâtir (TAB), ventes répétées de maisons (même parcelle), ventes répétées d'appartements (même lot DVF, `lot1_numero`), IRL et IPC INSEE, loyers d'annonce de la Carte des loyers ANIL/DHUP.

## 1. Le cycle de taux : les prix baissent, les loyers suivent l'inflation

| Série observée | Variation 2021T4–22T2 → 2024T4–25T2 | Lecture |
|---|---:|---|
| Capacité d'emprunt 20 ans (taux MIR, mensualité constante) | **-16.4 %** | Choc de taux |
| TAB, indice hédonique | **-16.2 %** | Suit la capacité d'emprunt quasiment 1 pour 1 |
| Appartements 75/92/93/94, ventes répétées même lot ($N = 113,729$ paires) | **-5.7 %** | |
| Maisons IDF, ventes répétées même parcelle ($N = 46,458$ paires) | **-3.5 %** | |
| IRL INSEE (nominal) | +8.6 % | Indice légal de révision, plafonné à 3,5 % (2022T3–2024T1) |
| IPC INSEE | +9.9 % | |
| **IRL déflaté par l'IPC** | **-1.3 %** | Loyers des baux en cours ≈ stables en termes réels |
| Loyers d'annonce ANIL, appartements IDF, 2022 → 2024 | +8.1 % nominal / **+1.1 % réel** | Loyers de relocation |
| Loyers d'annonce ANIL, appartements Paris, 2022 → 2024 | +10.4 % nominal / **+3.2 % réel** | |

Lecture : le multiple prix/IRL des TAB se comprime de -22.8 % et celui des appartements de -13.1 %. La baisse des prix 2022–2025 est un **choc d'actualisation et de crédit**, non une baisse des loyers : les loyers des baux en cours suivent l'inflation (par construction de l'IRL), et les loyers de relocation progressent un peu plus vite. Il s'agit d'un seul cycle, sans variation exogène : ces chiffres sont **descriptifs**. Les éditions 2018 et 2022–2024 de la Carte des loyers reposent sur des méthodes différentes ; seule la comparaison 2022 → 2024 est retenue.

## 2. Capitalisation des nouvelles stations de métro (18 stations, 2020–2024)

Design : ventes à **0–650 m** d'une nouvelle station (M14 Nord 12/2020 dont Porte de Clichy ; M4 Sud 01/2022 ; M11 Est 06/2024 ; M14 Sud et Saint-Denis Pleyel 06/2024, dont Villejuif–Gustave Roussy et Maison Blanche) contre ventes à **900–2 000 m** du même corridor (92/93/94), effets fixes maille 250 m et cohorte × trimestre, contrôles de surface, type, pièces et âge. Les VEFA sont exclues du panel. $N = 88,754$ ventes, 1,154 mailles.

### 2.1 Estimations poolées et inférence à peu de clusters

| Spécification | Ventes | Stations | Anticipation (−3 à −1 an) | Post-ouverture | t (maille 250 m) | t (station) | p wild bootstrap (station) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Toutes stations (liste corrigée) | 88,754 | 18 | +3.18 % (p = 0.009) | **+7.11 %** | 7.99 | 3.57 | **0.002** |
| + tendance linéaire traités × cohorte (fenêtre entière) | 88,754 | 18 | +0.91 % (p = 0.539) | **+2.16 %** | 1.57 | 0.94 | **0.378** |
| Sans Saint-Denis Pleyel (village olympique) | 83,250 | 17 | +2.95 % (p = 0.017) | **+6.94 %** | 7.66 | 3.38 | **0.004** |
| Sans Pleyel + tendance linéaire | 83,250 | 17 | +0.96 % (p = 0.541) | **+2.29 %** | 1.59 | 0.95 | **0.366** |
| Appartements seuls | 77,088 | 18 | +3.07 % (p = 0.020) | **+7.21 %** | 7.72 | 3.38 | **0.004** |

### 2.2 Pré-tendance

Les coefficients d'étude d'événement augmentent de façon régulière avant l'ouverture. Écart moyen post-ouverture (k = 0…3) brut : **+6.05 %**. Après extrapolation linéaire de la tendance pré-ouverture (cas M = 0 de Rambachan & Roth, 2023 ; erreurs-types par station) :

| Fenêtre de pré-tendance | Pente pré (%/an) | Écart post − tendance | t (station) |
|---|---:|---:|---:|
| k ∈ [−6, −4] (hors anticipation) | +0.99 | **+0.16 %** | 0.03 |
| k ∈ [−6, −1] | +1.01 | **+0.21 %** | 0.13 |

### 2.3 Par corridor (erreurs-types et bootstrap par station ; 2 à 7 stations par cohorte)

| Corridor | Ventes | Stations | Anticipation | Post-ouverture | t (station) | p wild |
|---|---:|---:|---:|---:|---:|---:|
| M14_Nord_2020 | 19,686 | 3 | +4.00 % | **+10.92 %** | 3.44 | 0.066 |
| M4_Sud_2022 | 15,322 | 2 | +2.59 % | **+0.82 %** | 0.27 | 0.730 |
| M11_Est_2024 | 27,968 | 6 | +2.49 % | **+6.40 %** | 2.25 | 0.029 |
| M14_GPE_2024 | 25,778 | 7 | +4.54 % | **+8.63 %** | 4.45 | 0.047 |

### 2.4 Lecture

- Le niveau de l'écart post-ouverture (+5 à +7 %) est stable au choix des stations, à l'exclusion de Pleyel et au sous-échantillon des appartements.
- L'inférence par maille de 250 m surestimait la précision d'un facteur ~2 ; avec un clustering par station, l'effet poolé reste significatif.
- En revanche, l'écart **ne se distingue pas d'une tendance différentielle préexistante** (gentrification des quartiers de gare en cours) : une fois la tendance contrôlée, l'effet chute à +2 % environ et n'est plus significatif. L'« anticipation » ne peut pas être séparée de cette tendance.
- Conclusion à retenir : capitalisation descriptive de l'ordre de +5 à +7 % autour des nouvelles stations, avec une borne inférieure proche de zéro sous hypothèse de tendance linéaire. Aucune revendication causale forte.

## 3. Conséquence pour le design d'une assiette foncière

- Une taxe à **taux fixe sur la valeur vénale** du sol aurait vu son assiette TAB baisser de -16.2 % entre 2022 et 2025, sans dégradation des loyers : l'assiette vénale transmet le cycle de taux au budget.
- Un **produit voté puis réparti** selon la valeur relative $\phi_{i,t} = \log P_{L,it} - \gamma_t$ neutralise ce cycle tout en conservant les écarts de valeur entre parcelles. C'est la pratique des taux ajustés au produit (*levy-based rates*) des impôts fonciers américains, et la logique des valeurs locatives cadastrales françaises : ce n'est pas une innovation, mais un choix de design que nos séries justifient empiriquement.

## Figures
- [01_price_vs_rent_macro_cycle.png](01_price_vs_rent_macro_cycle.png)
- [02_gpe_metro_event_study_did.png](02_gpe_metro_event_study_did.png)
- [03_lvt_cyclical_stability_design.png](03_lvt_cyclical_stability_design.png)
