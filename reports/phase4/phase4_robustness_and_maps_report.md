# Phase 4 — Cartes du Land Share, Prédictibilité par localisation & Robustesses Referees

## 1. Peut-on prévoir la part du foncier nu (*Land Share*) à partir de la seule localisation ?
Évaluation hors-bloc spatial (blocs 1×1 km) sur le parc résidentiel complet d'Île-de-France :
- **Localisation seule `(x, y, dist_CBD)` — tous biens confondus** : **$R^2 = 47.6$ %** (MAE = **±10.9 points** de Land Share).
- **Localisation seule au sein des Maisons** : **$R^2 = 51.1$ %** (MAE = **±10.0 pts**).
- **Localisation seule au sein du Collectif** : **$R^2 = 96.6$ %** (MAE = **±3.6 pts**).
- **Localisation + type de bien (maison vs collectif)** : **$R^2 = 65.5$ %** (MAE = **±8.9 pts**).
- **Localisation + type + densité propre du bien (surfaces bâtie & terrain)** : **$R^2 = 95.5$ %** (MAE = **±3.2 pts**).
- **Carte interactive HTML** : `carte_interactive_land_share_idf.html` (1 280+ communes & arrondissements de Paris).

## 2. Robustesse 1 — Ventes répétées (*Repeat Sales*, qualité fixe inobservée du bâti annulée)
- **Paires propres consécutives sur même parcelle (≥ 180 j  surface bâtie ±5 %)** : **38 742 paires** sur **36 111 parcelles** (écart médian = **4.6 ans**).
- **Corrélation annuelle ($\Delta_4 \log$) Indice Ventes Répétées vs Indice Maisons** : **$r = 0.955$**.
- **Corrélation annuelle Foncier implicite Ventes Répétées vs Foncier pur M3** : **$r = 0.614$**.
- **Transmission taux crédit FR (`MIR` lag 4m) sur ventes répétées (SE HAC)** : Maisons = **-3.17 % / +1pp** ($\pm 1.07$ %) ; Foncier implicite = **-7.36 % / +1pp** ($\pm 1.51$ %) — **confirmation directe du résultat M3 (`-5,15 %`) hors tout biais de composition !**
- **Bruit idiosyncratique irréductible par transaction** (état intérieur, rénovations non déclarées, négociation) : $\sigma_{\text{tx}} = 18.7$ % (horizon <2 ans : 22.7 %), impliquant un **plancher théorique de COD** d'environ **11.3 %** sur maisons et **~22.6 %** sur le résidu foncier sans inspection physique.

## 3. Robustesse 2 — Sensibilité de la masse foncière & progressivité aux coûts de construction
| Scénario coûts (€/m² 2020) | Foncier nu IDF | Land Share IDF | Land Share Paris | Transfert Paris | Transfert D1 | Transfert D10 | Taux LVT 10 Md€ (stat./cap.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bas (c_mais≈1450 / c_coll=2000) | 1 479 Md€ | 65.0 % | 81.4 % | +25.3 % | -25.0 % | +22.2 % | 0.68 % / 0.70 % |
| Central (c_mais≈1710 / c_coll=2400) | 1 325 Md€ | 58.2 % | 77.7 % | +33.5 % | -33.6 % | +29.5 % | 0.75 % / 0.79 % |
| Haut (c_mais≈2000 / c_coll=2800) | 1 175 Md€ | 51.7 % | 74.0 % | +43.3 % | -42.2 % | +38.1 % | 0.85 % / 0.89 % |

## 4. Robustesse 3 — LVT régionale vs VRAIE Taxe Foncière 2025 (DGFiP REI)
Comparaison sur **1 262 communes** d'IDF (produit réel TFPB 2025 = **9.31 Md€**  incluant locaux pro ; taux LVT équivalent sur foncier résidentiel = **0.70 %**) :
| Dép. | Communes | Taux voté TFPB 2025 | Produit réel TFPB 2025 | TFPB / Val. rés. | LVT équiv. | Transfert LVT vs TFPB réelle |
| --- | --- | --- | --- | --- | --- | --- |
| 75 | 1 | 20.5 % | 1.84 Md€ | 0.23 % | 4.47 Md€ | +142.8 % |
| 92 | 36 | 23.9 % | 1.28 Md€ | 0.37 % | 1.59 Md€ | +24.3 % |
| 93 | 39 | 40.1 % | 1.24 Md€ | 0.69 % | 0.56 Md€ | -54.9 % |
| 94 | 47 | 37.5 % | 1.07 Md€ | 0.50 % | 0.80 Md€ | -25.4 % |
| 78 | 259 | 32.1 % | 1.02 Md€ | 0.45 % | 0.74 Md€ | -27.3 % |
| 91 | 194 | 39.8 % | 0.98 Md€ | 0.61 % | 0.40 Md€ | -59.1 % |
| 95 | 181 | 41.2 % | 0.87 Md€ | 0.60 % | 0.37 Md€ | -57.1 % |
| 77 | 505 | 47.1 % | 1.03 Md€ | 0.55 % | 0.39 Md€ | -62.0 % |

## 5. Livrables Phase 4 (`reports/phase4/`)
- `01_carte_land_share_idf_et_paris.png` : Cartes statiques du Land Share (%) IDF + Zoom 250 m Paris/Petite Couronne + R² de prédictibilité.
- `02_robustesses_repeat_sales_sensibilite_rei.png` : Indice Repeat Sales vs M3, sensibilité coûts D1/D10/Paris, et LVT vs vraie TFPB REI 2025.
- `carte_interactive_land_share_idf.html` : Carte interactive Leaflet des 1 280+ communes & arrondissements.
- `scripts/predict_land_share.py` : Outil CLI de prédiction du Land Share pour n'importe quelle localisation `(lon, lat)` ou commune en IDF.
