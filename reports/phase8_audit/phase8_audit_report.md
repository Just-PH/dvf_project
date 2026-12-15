# Phase 8B — Corrections d'audit sans fuite (réponse aux referees n° 1 et n° 2)

> Version révisée après l'audit de la Phase 8 (`claude_audit_phase8.md`). Les calculs sont inchangés ; le cadrage des seuils IAAO, l'interprétation du prior de coût et celle du ratio des démolitions sont corrigés, et le profil de l'ancrage collectif (M7) est ajouté.

## 1. `M3` : convergence, prior de coût et DPE postérieurs à la vente

- **Convergence** (L-BFGS-B, `maxiter = 1500`) : `success = True`, `status = 0`, `nit = 496`, $\|\nabla\|_\infty = 9.0e-06$, $c_{2020} = 1710.4$ €/m². Le modèle déployé en Phase 4 (arrêt à 300 itérations, `success = False`) donnait 1 710,5 €/m² : le point d'arrêt était donc déjà au voisinage de l'optimum.
- **Le prior détermine l'essentiel du niveau.** Avec un prior centré à 1 500 / 1 800 / 2 100 €/m² ($\lambda_c = 0{,}02$), $\hat c_{2020}$ = 1498.4 / 1710.4 / 1906.1 €/m², soit $\partial \hat c / \partial c_{\text{prior}} \approx 0.68$. Les prix ne contiennent qu'une information faible sur le coût unitaire du bâti : $c_{2020}$ est **faiblement identifié**, et tout ce qui dépend du partage sol/bâti (part foncière, masse foncière, transferts LVT) hérite du prior. L'incertitude doit être propagée par un intervalle sur le prior, justifié par une source externe (EPTB pour la maison individuelle).
- **DPE postérieurs à la vente** : 64,886 maisons dont le DPE est daté après la mutation passent en `MISSING` ; $\hat c_{2020}$ = 1736.9 €/m² (+1.5 %).

## 2. Ancrage du coût collectif $c_{\text{coll},2020}$ (demande M7) : profil d'ajustement

Modèle collectif ré-estimé à convergence (`maxiter = 1500`) pour chaque ancrage, sur 180,000 ventes d'entraînement, et évalué sur 120,000 ventes disjointes.

| Ancrage $c_{\text{coll},2020}$ (€/m²) | Convergence | Itérations | log-MSE validation | Part foncière méd. Paris | PC | GC |
|---:|:---:|---:|---:|---:|---:|---:|
| 1,200 | oui | 484 | 0.07479 | 87.1 % | 74.9 % | 55.0 % |
| 1,600 | oui | 508 | 0.07504 | 83.4 % | 68.3 % | 44.2 % |
| 2,000 | oui | 541 | 0.07558 | 80.2 % | 62.5 % | 34.8 % |
| 2,400 | oui | 506 | 0.07649 | 77.4 % | 57.9 % | 27.2 % |
| 2,800 | oui | 500 | 0.07785 | 75.3 % | 54.4 % | 21.7 % |
| 3,200 | oui | 476 | 0.07967 | 73.8 % | 51.9 % | 18.0 % |
| 3,600 | oui | 510 | 0.08188 | 72.6 % | 50.1 % | 15.5 % |
| 932 (libre, bornes 300–6 000) | oui | 505 | 0.07477 | 89.6 % | 79.5 % | 62.7 % |

La RMSE de validation (log) varie entre 27.35 % et 28.61 % sur la grille : l'ajustement s'améliore **de façon monotone quand le coût baisse**, et l'estimation libre converge vers 932 €/m², sous tout coût de construction collectif plausible. Les prix ne fournissent donc pas une identification crédible du coût : le gain d'ajustement est faible (≈ 1 point de RMSE), et le champ foncier absorbe vraisemblablement la dépréciation et la qualité du bâti non observées (mauvaise spécification de la composante bâtie plutôt qu'information sur le coût). La part foncière médiane de Paris passe de 73 % à 87 % sur la grille, celle de la Grande Couronne de 15 % à 55 %. Le niveau de la masse foncière est donc fixé par l'ancrage : il doit être présenté comme une fonction de l'ancrage, sur une fourchette justifiée par des coûts externes (ICC/PRLN, réhabilitation lourde, démolition-reconstruction observée dans Sit@del), et la composante bâtie doit intégrer une dépréciation explicite.

## 3. Bruit transactionnel $\sigma_{\text{tx}}$ sur le même lot DVF

Paires de ventes du même lot (`id_parcelle + lot1_numero`, surface ±3 %, aucun permis Sit@del sur la parcelle entre les deux ventes), écart détendancé par la médiane département × (année 1, année 2).

| Horizon | Paires | $\sigma_{\text{tx}}$ (MAD) | $\sigma_{\text{tx}}$ (écart-type tronqué) |
|---|---:|---:|---:|
| 0,5–1 an | 3,733 | **13.15 %** | 12.55 % |
| 1–2 ans | 9,125 | **10.98 %** | 11.07 % |
| 2–3 ans | 13,623 | **8.94 %** | 9.05 % |
| **0,5–3 ans (75/92/93/94)** | 26,481 | **10.17 %** | 10.25 % |

La dispersion **décroît avec l'horizon**, ce qui est l'inverse d'un bruit de transaction pur : les reventes rapides sont sélectionnées (marchands de biens, travaux non déclarés). La valeur à 2–3 ans (≈ 9 %) est la plus proche d'un bruit de négociation. Le débruitage du COD reste une **sensibilité diagnostique**, jamais un critère de conformité.

## 4. Évaluation de masse du collectif, sans fuite (métriques brutes)

Deux protocoles, **deux modèles différents** :

- *Hors-temps 2024–2026* : chaîne complète (modèle collectif de base + GBDT résiduel + graphe isotrope + calibration de Huber) estimée uniquement sur les ventes ≤ 2023 ; niveau de marché gelé à 2023T4 (aucun effet trimestriel futur) ; calibration apprise sur 2022–2023 avec un GBDT entraîné sur ≤ 2021.
- *CV parcellaire imbriquée 2014–2023* : GBDT autonome (coordonnées, attributs micro-spatiaux, date, taux, BT01) + graphe, réestimés dans chaque pli externe ; calibration de Huber sur une CV interne à 3 plis ; plis par parcelle (hachage SHA-256). Ce n'est **pas** une CV par blocs spatiaux : elle mesure l'interpolation sur un stock connu, pas le transfert vers un quartier sans comparables.

Aucun filtre sur le prix au m² (seulement valeur > 10 k€ et surface 9–400 m²). Les ventes hors marché (viagers, parts d'indivision, cessions intrafamiliales) sont écartées par le filtre IQR sur les log-ratios de l'annexe B de la norme IAAO.

| Dép. | Protocole | Ratio méd. | MdAPE | COD (3×IQR) [écartées] | COD (1,5×IQR) | COD non écrêté | PRD (3×IQR) | PRB | VEI approché | Ventes à > ±20 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | CV parcellaire 2014–23 | 1.019 | 11.6 % | **16.0 %** [3.0 %] | 13.4 % | 47.7 % | **1.047** | **-0.049** | -3.4 % | **27.7 %** |
| 75 | Hors-temps 2024–26 | 1.023 | 12.5 % | **16.7 %** [2.7 %] | 14.2 % | 49.8 % | **1.071** | **-0.058** | -5.9 % | **29.9 %** |
| 92 | CV parcellaire 2014–23 | 1.012 | 10.6 % | **14.5 %** [2.2 %] | 12.4 % | 25.5 % | **1.032** | **-0.038** | -3.5 % | **23.9 %** |
| 92 | Hors-temps 2024–26 | 1.039 | 10.8 % | **14.0 %** [1.9 %] | 12.2 % | 25.6 % | **1.042** | **-0.050** | -6.5 % | **23.3 %** |
| 93 | CV parcellaire 2014–23 | 1.007 | 11.6 % | **16.5 %** [1.9 %] | 13.7 % | 21.3 % | **1.042** | **-0.082** | -7.6 % | **27.6 %** |
| 93 | Hors-temps 2024–26 | 1.073 | 12.8 % | **15.9 %** [1.7 %] | 13.6 % | 20.6 % | **1.043** | **-0.072** | -7.8 % | **27.3 %** |
| 94 | CV parcellaire 2014–23 | 1.006 | 10.6 % | **14.5 %** [1.8 %] | 12.5 % | 19.9 % | **1.031** | **-0.048** | -5.3 % | **23.9 %** |
| 94 | Hors-temps 2024–26 | 1.047 | 10.8 % | **13.7 %** [1.3 %] | 12.1 % | 17.7 % | **1.035** | **-0.049** | -6.9 % | **22.0 %** |

**Lecture au regard des normes.** La norme IAAO 2013 (tableau 1-3) fixe un COD de 5–10 % pour le résidentiel récent ou homogène (copropriétés incluses) et de 5–15 % pour le résidentiel ancien ou hétérogène ; la norme révisée (2026) conserve des fourchettes par classe de biens et met en avant le VEI. Le PRD doit être compris entre 0,98 et 1,03, le PRB entre −0,05 et +0,05. Il en résulte :

- **Dispersion** : COD (3×IQR) de 13,7 à 16,7 % hors-temps. Les Hauts-de-Seine et le Val-de-Marne sont sous 15 %, ce qui ne vaut conformité que si le parc collectif francilien est classé « ancien/hétérogène » ; ils sont au-dessus du seuil de 10 % du résidentiel homogène.
- **Équité verticale** : le PRD est **hors norme dans tous les départements et protocoles** (1,031 à 1,071) ; le PRB est à la limite (−0,038 à −0,050) dans le 92 et le 94, hors de la fourchette cible à Paris (−0,058) et en Seine-Saint-Denis (−0,072 à −0,082). Les biens de faible valeur sont surévalués relativement aux biens chers.
- **Niveau** : le ratio médian hors-temps (1,01 à 1,07) reflète la baisse des prix 2024–2026 non anticipée par un niveau gelé à 2023T4 ; un rôle réel serait recalé chaque année sur un indice de marché.
- **Contribuables** : 22 à 30 % des ventes s'écartent de plus de 20 % de la médiane, seuil au-delà duquel un recours aboutit au Danemark.

Conclusion : la valeur totale du collectif dense est **proche de la conformité en dispersion, non conforme en équité verticale**. Le foncier nu implicite (non réévalué ici) reste nettement plus dispersé.

## 5. Démolitions postérieures à la vente : validation hors échantillon de `M3`

Échantillon : 5,477 maisons vendues puis visées par un permis (autorisation 1 à 1 460 jours après la vente) comportant un permis de démolir, au moins un logement démoli ou au moins 50 m² de surface habitable démolie. Ce critère inclut des **démolitions partielles** (annexes, extensions) : il ne garantit pas une démolition totale. Toutes les parcelles concernées sont exclues de l'estimation de `M3`.

| Sous-échantillon | N | Prix observé méd. (€/m² terrain) | `M3` aveugle méd. | Observé / `M3` | r log global (`M3` / médiane communale) | r log intra-commune `M3` |
|---|---:|---:|---:|---:|---:|---:|
| Toutes | 5,477 | 706 | 543 | ×1.310 | 0.857 / 0.773 | **0.659** |
| Projets individuels | 3,785 | 696 | 546 | ×1.288 | 0.873 / 0.798 | **0.678** |
| Projets promoteurs | 1,692 | 725 | 533 | ×1.362 | 0.822 / 0.715 | **0.608** |

- `M3` bat l'étalon naïf communal en corrélation globale et, surtout, **classe correctement les parcelles à l'intérieur d'une commune** (r ≈ 0,66), ce que l'étalon communal ne peut pas faire par construction.
- **Niveau** : le prix observé dépasse la prédiction de `M3` de ×1.29 même pour les projets individuels, où l'option de densification est faible. Deux lectures, non séparables ici : (i) `M3` **sous-estime le niveau du sol d'environ 20–25 %** sur ce segment (ce qui se répercute sur la masse foncière), (ii) le prix inclut encore la valeur résiduelle du bâti conservé ou une prime d'option. L'écart supplémentaire chez les promoteurs (×1.36) est compatible avec une prime de densification, sans la prouver (sélection des parcelles démolies non modélisée).

## Figure
- [01_leak_free_cama_and_teardowns.png](01_leak_free_cama_and_teardowns.png)
