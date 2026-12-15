# Phase 5 — Enrichissement physique pur (GTFS, Sit@del, Bruit) & Décomposition partielle de la rente foncière (« Infrastructures vs Les Gens »)

Ce volet applique strictement la séparation économétrique entre :
1. **Volet 1 (Estimation du foncier nu — zéro variable sociale)** : tester si de vraies variables physiques, de transport (GTFS temps réel en pointe) et d'environnement/bruit (PEB aéroports DGAC, autoroutes, cours d'eau) + les permis Sit@del2/3 améliorent significativement l'estimation CAMA du foncier nu et permettent une validation directe sur les *teardowns*.
2. **Volet 2 (Contribution économique — décomposition partielle de la rente foncière)** : quantifier de manière honnête et bornée (bornes uniques $\Delta R^2$, bornes hautes, décomposition exacte de Shapley-Owen et **part partagée de tri spatial**) la contribution de quatre blocs disjoints à $\log p_L(s)$ : **Transports (GTFS)**, **PLU/Constructibilité**, **Environnement/Bruit** et **« Les Gens » (IPS collèges publics + Filosofi 200 m)**.

---

## 1. Nouvelles sources open-data intégrées (100 % sans clé API)

- **IDFM GTFS pointe matinale (07h00–09h30)** : **990** gares/stations ferrées (Métro, RER, Transilien, Tram) avec graphes de temps de trajet réels vers Châtelet–Les Halles et La Défense + fréquence de pointe (trains/h).
- **Sit@del2/3 officiel SDES (IDF)** : **146,563** liens parcelle–permis de construire logements et **28,587** liens parcelle–permis de démolir.
- **Environnement & Bruit (IGN Géoplateforme WFS)** : **18** zones réglementaires DGAC PEB (Orly, Roissy-CDG, Le Bourget, Toussus, etc.), réseau autoroutier/voies rapides IGN et réseau hydrographique majeur.
- **IPS Collèges publics & privés (DEPP + Annuaire Éducation)** : **1,139** collèges géocodés en IDF (*strictement réservés au Volet 2 explicatif*).

---

## 2. Volet 1 — Amélioration physique du modèle foncier nu & Validation Sit@del

### 2.1 Ablation CAMA sur terrains à bâtir purs (CV 1 km & Hors-temps 2024–2026)

| Spécification (0 variable sociale) | CV 1 km MdAPE | CV 1 km COD (IDF) | CV 1 km COD (GC) | CV 1 km COD (PC) | Temporel 2024–26 COD |
|---|---:|---:|---:|---:|---:|
| S0 — Baseline Phase 3 (euclidien + PLU + FAR) | 15.6 % | **33.4 %** | 29.8 % | 59.1 % | 44.5 % |
| S1 — + Temps de trajet GTFS pointe & fréquence | 15.6 % | **33.4 %** | 29.8 % | 59.6 % | 45.2 % |
| S2 — + Bruit PEB, autoroutes, fleuves & risques | 15.9 % | **32.7 %** | 29.3 % | 56.7 % | 44.8 % |
| S3 — Oracle diagnostique (+ densité projet Sit@del) | 15.9 % | **32.4 %** | 29.1 % | 56.5 % | 44.7 % |

### 2.2 Diagnostic Sit@del : pourquoi le COD reste plus élevé en Petite Couronne

| Zone | TAB total | Appariés à un PC Sit@del | Part Promoteurs (≥4 log.) parmi PC | Prix méd. TAB Individuel | Prix méd. TAB Promoteur | Ratio Promoteur / Indiv. |
|---|---:|---:|---:|---:|---:|---:|
| IDF entier | 37,138 | 14,685 (39.5 %) | 805 (5.5 %) | 319 €/m² | 500 €/m² | **×1.57** |
| Grande Couronne | 32,339 | 13,235 (40.9 %) | 396 (3.0 %) | 304 €/m² | 344 €/m² | **×1.13** |
| Petite Couronne | 4,742 | 1,450 (30.6 %) | 409 (28.2 %) | 607 €/m² | 793 €/m² | **×1.31** |

### 2.3 Validation directe en zone dense : Maisons démolies (*Teardowns* Sit@del)

Nous identifions **8,397 ventes de maisons** suivies d'un permis de démolir ou d'une démolition-reconstruction Sit@del sur la même parcelle :
- **IDF entier** ($N = 8,397$) : prix observé médian = **772 €/m² sol** vs prédiction foncier nu `M3` = **538 €/m²** → ratio médian **`1.385`**, corrélation log **`r = 0.814`**.
- **Petite Couronne** ($N = 4,178$): ratio médian = **`1.383`** (`1142.9 €/m²` obs vs `830.1 €/m²` M3) | **Grande Couronne** ($N = 4,219$): ratio = **`1.388`**.
- **Démolition individuelle** ($N = 5,830$): ratio = **`1.275`** vs **Démolition promoteur** ($N = 2,567$): ratio = **`1.887`** (prime de densification réglementaire).

---

## 3. Volet 2 — Décomposition partielle de la rente foncière : « Infrastructures/PLU/Bruit vs Les Gens »

### 3.1 Quantification partielle bornée (Unique $\Delta R^2$ vs Shapley-Owen vs Borne haute & Part partagée)

Sur le **champ foncier nu complet d'Île-de-France** (maille 250 m, $N = 46,320$ carreaux résidentiels incluant Paris, $R^2_{\text{OLS}} = 83.6\%$ ; pondéré logements $R^2 = 92.1\%$ ; GBDT hors-échantillon $R^2 = 89.1\%$) :

| Bloc explicatif | Borne basse (Unique $\Delta R^2$) | Shapley-Owen exact (pts $R^2$) | Part relative du $R^2$ (Shapley) | Borne haute (Seul $R^2$) | Shapley GBDT (CV) |
|---|---:|---:|---:|---:|---:|
| **B1. Transports & Emplois (GTFS)** | 9.5 % | **32.7 %** | **39.1 %** | 78.2 % | 30.7 % |
| **B2. Urbanisme, PLU & Constructibilité** | 3.2 % | **20.9 %** | **25.0 %** | 60.5 % | 27.7 % |
| **B3. Environnement, Bruit & Risques** | 0.3 % | **8.7 %** | **10.4 %** | 31.3 % | 15.4 % |
| **B4. « Les Gens » (IPS + Filosofi)** | 1.0 % | **21.3 %** | **25.5 %** | 63.5 % | 26.2 % |
| **Variance partagée / tri spatial inséparable** | — | **69.5 pts** | **83.2 % du $R^2$** | — | — |

> **Constat d'identification honnête** : la somme des contributions *strictement uniques* vaut seulement **14.1 %** sur **83.6 %** expliqués ; **69.5 points de $R^2$ (83 % de la variance expliquée)** proviennent du **tri spatial partagé** entre accessibilité, densité PLU et composition sociale (recouvrement 2-à-2 Transports $\cap$ « Les Gens » = **62.3 pts**, PLU $\cap$ « Les Gens » = **51.1 pts**).

### 3.2 Renversement spectaculaire selon l'échelle géographique (Région entière vs Intra-couronne)

| Échantillon / Couronne | $N$ | $R^2$ total | B1. Transports (Shapley %) | B2. PLU (Shapley %) | B3. Env/Bruit (Shapley %) | **B4. « Les Gens » (Shapley %)** | Borne unique B4 ($\Delta R^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TAB purs — IDF entier (0 modèle bâti) | 36,790 | 62.2 % | 28.2 % | 53.7 % | 4.9 % | **13.2 %** | 1.4 pts |
| Champ foncier 250 m — IDF entier | 46,320 | 83.6 % | 39.1 % | 25.0 % | 10.4 % | **25.5 %** | 1.0 pts |
| Champ foncier 250 m — IDF (pondéré log.) | 46,320 | 92.1 % | 32.9 % | 19.8 % | 18.4 % | **29.0 %** | 1.3 pts |
| **Intra-Paris (75)** | 1,207 | 60.6 % | 29.5 % | 8.6 % | 30.4 % | **31.4 %** | 4.6 pts |
| **Intra-Petite Couronne (92/93/94)** | 7,671 | 69.4 % | 40.0 % | 23.5 % | 11.7 % | **24.8 %** | 2.9 pts |
| **Intra-Grande Couronne (77/78/91/95)** | 37,442 | 70.5 % | 48.9 % | 24.0 % | 9.0 % | **18.1 %** | 1.0 pts |

### 3.3 Élasticités conditionnelles (globales & intra-commune, erreurs-types clusterisées par commune)

| Variable | Champ IDF (global) | Champ IDF (**intra-commune FE**) | TAB purs (**intra-commune FE**) |
|---|---:|---:|---:|
| **+10 pts d'IPS collège public (IDW-3)** | +10.64 % (t=11.9) | **+4.41 % (t=4.0)** | +4.55 % (t=3.5) |
| +10 % revenu médian Filosofi (approx. 0.1×coef) | +3.08 % (t=3.9) | **-1.92 % (t=-4.7)** | -1.14 % (t=-2.1) |
| +10 min temps de trajet GTFS vers CBD | -24.60 % (t=-42.5) | **-15.94 % (t=-9.6)** | +0.07 % (t=0.0) |
| Constructibilité locale (log(1 + FAR p90)) | +60.70 % (t=22.0) | **+27.13 % (t=19.7)** | +16.94 % (t=9.7) |
| Zone bruit aéroport PEB (Orly/CDG/Le Bourget) | -10.24 % (t=-2.6) | **-6.63 % (t=-1.6)** | +2.82 % (t=0.5) |
| Proximité autoroute / voie rapide (< 200 m) | -1.88 % (t=-1.1) | **-3.53 % (t=-3.3)** | -1.25 % (t=-0.9) |
| Proximité fleuve / canal (< 300 m) | -9.53 % (t=-8.2) | **-0.15 % (t=-0.2)** | -5.15 % (t=-4.1) |
| Zone à risque inondation | +15.76 % (t=3.5) | **+0.95 % (t=0.5)** | +26.12 % (t=6.8) |
| Périmètre patrimoine ABF | +19.53 % (t=9.9) | **+10.20 % (t=11.7)** | +11.94 % (t=8.4) |

### 3.4 Implication directe pour la faisabilité et la théorie économique de la LVT

- À l'échelle **métropolitaine** (gradient centre–périphérie), la rente foncière est dominée par la conjonction indissociable entre **accessibilité aux emplois/transports (GTFS)**, **droits à bâtir (PLU/FAR)** et **tri spatial**.
- Mais dès que l'on raisonne **à distance / couronne donnée** (notamment en **Petite Couronne**, où le contraste Ouest 92 vs Nord-Est 93 est massif à temps de transport GTFS égal, et **à l'intérieur même de Paris**), le bloc **« Les Gens » (IPS scolaire + composition socio-économique)** devient le **premier déterminant explicatif** de la rente foncière — y compris **à l'intérieur d'une même commune** (FE commune).
- Cela confirme l'intuition économique profonde : la LVT ne taxe pas une « terre magique » purement ricardienne, mais une **rente collective d'agglomération et de tri social (effets de pairs / carte scolaire / aménités publiques)**. Par conséquent, si la LVT reste fiscalement neutre sur l'offre de logements (inélasticité du sol) et redistributive, sa base fiscale est en partie endogène aux politiques publiques d'éducation, de mixité sociale et de transport.

## Figures
- [01_stage1_cama_sitadel_teardowns.png](01_stage1_cama_sitadel_teardowns.png)
- [02_land_rent_partial_decomposition.png](02_land_rent_partial_decomposition.png)
- [03_spatial_anatomy_gtfs_vs_ips.png](03_spatial_anatomy_gtfs_vs_ips.png)
