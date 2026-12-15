# Pré-papier v3 — La valeur du sol nu en Île-de-France : mesure, validation hors échantillon et conséquences pour l'assiette d'une taxe foncière (2014–2026)

> **Statut** : v3, rédigée après les rapports des referees n° 1 (`referee_claude_opus.md`) et n° 2 (`referee_codex.md`), puis la Phase 8 (8A longitudinale, 8B corrections sans fuite) et son audit (`phase8_audit/claude_audit_phase8.md`).
> La v3 **scinde le programme en deux articles** et retire du corps du texte les résultats que les referees ont identifiés comme mécaniques. La correspondance demande par demande figure en Annexe A ; les corrections bibliographiques en Annexe B.
> Périmètre : DVF Île-de-France 2014–2026 S1, 2 169 346 mutations « Vente » valides.

---

## Partie I — Stratégie de publication

Les deux referees convergent : le manuscrit v2 contenait au moins trois articles, et plusieurs « résultats » découlaient de la construction des variables. La v3 retient **deux articles**, dans cet ordre.

| | Article 1 — mesure | Article 2 — finances publiques |
|---|---|---|
| **Revue cible** | *Regional Science and Urban Economics* (alternative : *Journal of Housing Economics*) | *Économie et Statistique / Economics and Statistics* |
| **Question** | Peut-on évaluer le sol nu en milieu dense avec des données ouvertes, et avec quelle précision selon le segment, le protocole et l'horizon ? | Quelle est la masse foncière résidentielle francilienne, comment varie-t-elle dans le cycle de taux, et que changerait une assiette foncière par rapport à la TFPB ? |
| **Estimand** | Valeur de marché du terrain (TAB observés) et valeur résiduelle du sol sous l'usage résidentiel existant | Masse foncière résidentielle à une date de valeur, en fonction de l'ancrage du coût de construction |
| **Résultats centraux** | (i) Hiérarchie de précision par segment et protocole ; (ii) validation hors échantillon sur ventes suivies de démolition ; (iii) évaluation sans fuite du collectif dense, avec métriques IAAO brutes ; (iv) identification faible du coût de construction | (i) Masse et gradients sous incertitude d'ancrage ; (ii) cycle 2022–2025 : prix vs loyers ; (iii) capitalisation autour des nouvelles stations de métro ; (iv) transferts comptables d'une assiette foncière |
| **Retiré** | Transmission BCE 1,64×, prédictibilité du *Land Share*, « continuité » r = 0,920 comme test, Shapley sur foncier prédit, vocabulaire « diracien / anisotrope / paradoxe » | Déciles présentés comme incidence sur les ménages, comparaison REI tous usages présentée comme résultat |
| **Reste à faire avant soumission** | CV par blocs spatiaux et par opération de lotissement ; étalons krigeage / GWR ; modèle de sélection des démolitions | Ventilation habitation/professionnel de la TFPB (Fichiers fonciers / REI détaillé) ; réconciliation avec les comptes de patrimoine ; RDD PLU sur frontières partagées |

Un article *JUE* sur la valeur d'option de densification (démolitions, PLU numérisé de la MGP) reste possible mais suppose un dessin de sélection que nous n'avons pas encore.

---

## Partie II — Article 1 : Évaluer le sol nu en milieu dense à partir de données ouvertes

**Titre provisoire (EN)** : *Valuing Bare Land in a Dense Metropolis with Open Data: Segment-Level Accuracy, Out-of-Sample Validation, and the Identification Limits of Builder's Models*

### Résumé

Nous évaluons la précision avec laquelle la valeur du sol nu peut être estimée dans une métropole dense à partir de données ouvertes. Nous apparions les mutations DVF d'Île-de-France (2014–2026) au cadastre, à la BDNB, au DPE, au zonage GPU et aux permis Sit@del. Trois résultats se dégagent.

1. **La précision dépend avant tout du segment.** Sur les terrains à bâtir (TAB) vendus à des particuliers et confirmés par un permis de maison individuelle, le COD atteint 17,5 % en validation croisée par blocs de 1 km. Il dépasse 60 % sur les TAB de Petite Couronne achetés par des promoteurs, faute de droits à bâtir chiffrés dans les données ouvertes.
2. **Un modèle joint maisons + TAB classe bien les parcelles hors échantillon.** Ré-estimé sans les parcelles concernées, il prédit le prix de 5 477 maisons vendues puis démolies avec une corrélation intra-commune de 0,66, alors qu'une médiane communale ne contient par construction aucune information intra-commune. Il **sous-estime en revanche le niveau** d'environ 29 % sur ces ventes.
3. **Le collectif dense est proche de la conformité en dispersion, mais pas en équité verticale.** Sur la valeur totale, un protocole sans fuite (chaîne entière estimée sur ≤ 2023, test 2024–2026) donne un COD de 13,7 à 16,7 % après filtre IAAO 3×IQR, mais un PRD hors norme dans les quatre départements (1,035 à 1,071).

Enfin, le partage sol/bâti n'est que faiblement identifié par les prix. Pour les maisons, environ 70 % de l'a priori sur le coût de construction se transmet à l'estimation. Pour le collectif, l'ajustement hors échantillon ne varie que d'environ 1 point de RMSE entre 1 200 et 3 600 €/m². Il s'améliore vers des coûts implausiblement bas (estimation libre : 932 €/m²), alors que la part foncière médiane de Paris passe de 73 % à 87 %. Les niveaux de sol en cœur dense sont donc conventionnels ; les gradients relatifs, eux, sont informatifs.

### 1. Introduction

L'imposition de la valeur du sol suppose une assiette parcellaire défendable, ce qui suppose à son tour de savoir mesurer le sol là où il ne se vend presque jamais nu. Paris ne compte que 104 ventes de TAB en douze ans, la Seine-et-Marne 12 910. Ce problème de support est le cœur de l'article.

**Positionnement.** L'article se situe dans trois littératures :

- **Mesure du prix du sol.** Combes, Duranton & Gobillon (2019) estiment déjà des prix de terrains à bâtir et leurs gradients pour les villes françaises, Paris compris : ils sont le précurseur direct de ce travail. Côté nord-américain, Albouy, Ehrlich & Shin (2018), Davis et al. (2021) et Bourassa & Hoesli (2022) comparent les méthodes hédoniques, résiduelles et d'appariement. Gedal & Ellen (2018) confrontent démolitions et ventes de terrains nus à New York.
- **Méthode résiduelle et *Builder's Model*.** Diewert, de Haan & Hendriks (2015) en formalisent la version additive. Clapp, Cohen & Lindenthal (2023) en montrent les biais en présence d'un bâti irréversible et d'une option de redéveloppement.
- **Évaluation de masse et équité verticale.** Références : IAAO (2013, 2026) ; McMillen & Singh (2020) ; Avenancio-León & Howard (2022).

**Contributions, formulées sans revendication de priorité.**

1. Une hiérarchie de précision par segment, protocole et horizon, sur une métropole de 12 M d'habitants et en données ouvertes.
2. L'usage des ventes de maisons suivies d'un permis de démolir comme cible de validation externe du modèle de sol, avec un étalon naïf et des corrélations intra-commune.
3. Une évaluation du collectif dense **sans aucune fuite** du modèle de base vers l'échantillon de test, avec métriques IAAO brutes et repère opérationnel danois.
4. Un diagnostic explicite de l'identification faible du coût de construction, que la littérature traite souvent par ancrage silencieux.

### 2. Estimand

Deux objets sont distingués et ne sont jamais confondus dans les validations :

- $V_L^{\text{TAB}}$ : **prix de marché d'un terrain nu**, constructible et vendu comme tel (TAB DVF). C'est l'objet que mesure une évaluation de terrain nu au sens de l'IAAO.
- $V_L^{\text{rés}}$ : **valeur résiduelle du sol** sous l'usage résidentiel existant, $P - \hat V_B$, où $\hat V_B$ est le coût de remplacement du bâti indexé par BT01. Cette valeur diverge de $V_L^{\text{TAB}}$ quand le bâti est irréversible (Clapp et al., 2023). Elle correspond aux méthodes d'**extraction/allocation** de la norme IAAO sur l'évaluation de masse.

Les validations sur TAB portent sur $V_L^{\text{TAB}}$. La validation par démolitions porte sur un prix de maison bâtie, qui contient en plus la valeur résiduelle du bâti et une éventuelle prime de densification. L'évaluation du collectif porte sur la **valeur totale**. La valeur du sol collectif implicite n'est pas une cible observée.

### 3. Données et échantillons

| Étape | Effectif |
|---|---:|
| Lignes DGFiP DVF IDF 2014–2026 S1 | 5 561 004 |
| Mutations « Vente » valides (hors VEFA, échanges, adjudications, expropriations ; 5 k€ ≤ prix ≤ 50 M€) | 2 169 346 |
| Maisons simples du panel analytique | 462 357 |
| TAB du panel analytique (dont 57 à Paris, 4 742 en Petite Couronne) | 37 138 |
| Appartements simples, Phase 3 (12–400 m², 800–35 000 €/m²) | 1 162 272 |
| Appartements 75/92/93/94, Phase 8B (VF > 10 k€, 9–400 m², sans filtre de prix au m²) | voir Tableau 4 |
| Paires de reventes du même lot DVF (`lot1_numero`), 0,5–3 ans | 26 481 |

Géolocalisation sur parcelle exacte : 97,6 %. DPE disponible pour 37 % des maisons, souvent daté **après** la vente : 64 886 DPE de maisons postérieurs à la mutation sont censurés en Phase 8B. Les millésimes des covariables (GPU, BDNB, GTFS, cartes de bruit) ne sont pas datés à la vente. C'est une limite pour les validations hors-temps, discutée au §6.

### 4. Méthodes

**Modèle joint `M3`.** Valeur totale des maisons = sol + bâti ; prix des TAB = sol seul. Les deux partagent un champ spatial RBF à deux échelles (80 + 320 nœuds), avec des splines de surface de lot propres à chaque segment :

$$P_i^{\mathcal H} = \exp\big(\Phi_i\alpha + B(\log S_i)\gamma_H\big) + c_{2020}\,\mathrm{BT01}_t\,S^{\text{bâti}}_i\,e^{X_i\beta}, \qquad P_j^{\mathcal T} = \exp\big(\Phi_j\alpha + B(\log S_j)\gamma_T\big).$$

L'objectif additionne deux pertes quadratiques en log, avec 50 % du poids alloué aux TAB et une repondération IPW maison/TAB sur la géographie, tronquée. S'y ajoutent des pénalités ridge sur les deux échelles RBF, un rapprochement pénalisé des splines et un a priori gaussien sur $\log c_{2020}$ centré à 1 800 €/m² ($\lambda_c = 0{,}02$). Optimisation par L-BFGS-B à convergence : `nit` = 496, $\|\nabla\|_\infty = 9\cdot10^{-6}$.

**Comparateurs.** GBDT sur TAB seuls ; résiduel `M1` ; *Builder's* maisons seul (`M2`). Les étalons demandés par les referees (krigeage, GWR, $k$-NN) restent à ajouter.

**Collectif.** Le modèle collectif (charge foncière RBF + coût collectif indexé BT01) sert de base. Un GBDT est ensuite ajusté sur les résidus avec des attributs micro-spatiaux, sans aucune variable sociale. Vient ensuite un lissage laplacien des résidus sur le graphe des parcelles, $(D + \lambda L + \gamma I)f = D\bar r$. C'est un champ gaussien markovien standard. Il est utilisé **isotrope**, car l'ablation de la Phase 6 ne montre aucun gain de l'anisotropie. Enfin, une calibration log-log de Huber est appliquée.

**Protocoles de validation.**

| Protocole | Ce qui est estimé dans l'apprentissage | Ce qu'il mesure |
|---|---|---|
| CV spatiale par blocs de 5 km et 1 km (TAB) | Tout le modèle | Transfert vers des zones voisines non vues |
| Hors-temps 2014–23 → 2024–26 (TAB, collectif) | Toute la chaîne, sur ≤ 2023 ; niveau de marché gelé à 2023T4 | Prévision à date gelée |
| CV parcellaire imbriquée 2014–23 (collectif) | GBDT et graphe dans chaque pli ; calibration en CV interne ; plis SHA-256 | Interpolation sur un stock connu |
| Démolitions postérieures à la vente | `M3` ré-estimé sans les parcelles concernées | Validité externe du classement et du niveau |

**Métriques.** Ratio = valeur estimée / prix. On rapporte le ratio médian, le MdAPE, le COD brut et après filtre IQR sur log-ratios (annexe B de la norme IAAO), le PRD, le PRB et un VEI approché (médiane du quartile haut − médiane du quartile bas, en % du ratio médian). On ajoute la part des ventes à plus de ±20 % de la médiane, repère du seuil de recours danois. Le COD « débruité » n'est qu'une décomposition diagnostique.

### 5. Résultats

#### 5.1 Le transfert maisons → TAB est instable selon les covariables

Tableau 1 : ablation, `M2` ancré, CV spatiale 5 km. Les prédictions des maisons sont hors pli.

| Étape d'enrichissement | Maisons $R^2_{\log}$ | Maisons MdAPE | TAB ratio méd. | TAB MdAPE | TAB COD | TAB PRD |
|---|---:|---:|---:|---:|---:|---:|
| 1. DVF seul | 0,632 | 15,1 % | 0,571 | 46,3 % | 55,7 % | 1,405 |
| 2. + cadastre / PLU | 0,634 | 15,0 % | 0,577 | 45,7 % | 54,0 % | 1,390 |
| 3. + BDNB | 0,648 | 14,7 % | 0,716 | 33,6 % | 45,5 % | 1,438 |
| 4. + DPE | 0,650 | 14,7 % | 0,767 | 30,0 % | 43,7 % | 1,455 |
| 5. + temps d'accès IDFM et revenus Filosofi | 0,696 | 13,4 % | 0,693 | 35,9 % | 47,5 % | 1,444 |

L'étape 5 améliore les maisons mais dégrade les TAB. Deux réserves en limitent la portée :

- l'étape allume ensemble les temps d'accès et les revenus, et ne permet donc pas d'attribuer la dégradation au seul bloc social ;
- l'étape 4 utilise des DPE en partie postérieurs à la vente.

Nous interprétons ce tableau comme un **problème de stabilité du transfert** entre marchés (déplacement de covariables entre lotissements et tissu pavillonnaire), pas comme une règle normative. L'exclusion des variables sociales d'un rôle fiscal est une contrainte de légitimité juridique, qui se justifie séparément. La valeur de marché du sol capitalise le tri résidentiel, et une assiette de marché l'inclut nécessairement.

#### 5.2 Précision sur les TAB selon le segment et le protocole

| Segment / modèle | Protocole | N | MdAPE | COD | PRD | PRB |
|---|---|---:|---:|---:|---:|---:|
| `M3` strict, tous TAB | CV 5 km | 37 138 | 18,5 % | 37,4 % | — | — |
| `M3` IPW, tous TAB | CV 5 km | 37 138 | 20,1 % | 39,1 % | 1,375 | −0,090 |
| GBDT TAB seuls | CV 5 km | 37 138 | 16,8 % | 35,8 % | — | −0,101 |
| GBDT + densités bâties voisines | CV 1 km | 37 138 | 15,6 % | 33,4 % | — | — |
| TAB individuels confirmés Sit@del | CV 1 km | 13 910 | — | **17,5 %** | 1,049 | — |
| TAB individuels confirmés Sit@del | Hors-temps 2024–26 | 1 582 | — | 19,2 % | 1,063 | — |
| TAB Petite Couronne | CV parcellaire | 4 742 | 23,9 % | 72,1 % (brut) | 1,625 | −0,123 |

Trois lectures :

- `M3` **coûte** de la précision prédictive sur les TAB par rapport à un GBDT dédié. Son intérêt est le champ commun maisons/TAB, qui permet d'évaluer le sol là où aucun TAB ne se vend.
- Le segment individuel est évaluable à un COD proche de 17–19 %, dans la fourchette IAAO 2013 du terrain nu (5–25 %), avec un PRD légèrement hors norme. **Attention** : la sélection de ce segment utilise un permis postérieur à la vente, information indisponible pour une parcelle non vendue.
- L'échec sur les TAB de Petite Couronne s'explique par la part des promoteurs (409 projets sur 1 450 TAB appariés à un permis) et l'absence de droits à bâtir chiffrés.

#### 5.3 Le coût de construction est faiblement identifié

*Maisons.* À convergence, $\hat c_{2020}$ = 1 710 €/m². Avec un a priori centré à 1 500 / 1 800 / 2 100 €/m², il vaut 1 498 / 1 710 / 1 906 €/m², soit $\partial\hat c/\partial c_{\text{prior}} \approx 0{,}68$. Censurer les DPE postérieurs à la vente déplace l'estimation de +1,5 % seulement.

*Collectif* (demande M7) : profil d'ajustement hors échantillon selon l'ancrage.

| Ancrage (€/m²) | Convergence | RMSE log validation | Part foncière méd. Paris | Petite Couronne | Grande Couronne |
|---:|:---:|---:|---:|---:|---:|
| 1 200 | oui | 27,35 % | 87,1 % | 74,9 % | 55,0 % |
| 1 600 | oui | 27,39 % | 83,4 % | 68,3 % | 44,2 % |
| 2 000 | oui | 27,49 % | 80,2 % | 62,5 % | 34,8 % |
| **2 400 (retenu en v2)** | oui | 27,66 % | 77,4 % | 57,9 % | 27,2 % |
| 2 800 | oui | 27,90 % | 75,3 % | 54,4 % | 21,7 % |
| 3 200 | oui | 28,23 % | 73,8 % | 51,9 % | 18,0 % |
| 3 600 | oui | 28,61 % | 72,6 % | 50,1 % | 15,5 % |
| 932 (libre, bornes 300–6 000) | oui | 27,35 % | 89,6 % | 79,5 % | 62,7 % |

Modèle ré-estimé à convergence (L-BFGS-B, 476 à 541 itérations) sur 180 000 ventes et évalué sur 120 000 ventes disjointes. L'ajustement s'améliore de façon monotone quand le coût baisse, mais faiblement (≈ 1 point de RMSE sur toute la grille). Il pousse vers un coût inférieur à tout coût de construction collectif plausible : le champ foncier absorbe vraisemblablement la dépréciation et la qualité du bâti non observées. Les prix **n'identifient donc pas de façon crédible** le coût collectif. La v2 avait raison de ne pas utiliser l'estimation libre, mais tort de ne pas propager l'ancrage. La composante bâtie doit recevoir une dépréciation explicite avant toute nouvelle tentative d'estimation.

Conséquence : le niveau de la part foncière parisienne, et donc environ la moitié de la masse foncière francilienne, est fixé par l'ancrage. Les comparaisons de niveau entre Paris et la banlieue doivent être présentées comme des fonctions de l'ancrage.

#### 5.4 Validation hors échantillon sur des ventes suivies de démolition

Échantillon : maisons vendues puis visées par un permis autorisé 1 à 1 460 jours **après** la vente, comportant un permis de démolir, un logement démoli ou au moins 50 m² démolis. `M3` est ré-estimé sans aucune de ces parcelles.

| Sous-échantillon | N | Prix obs. méd. (€/m² de terrain) | `M3` méd. | Obs / `M3` | r log global (`M3` / médiane communale) | r log intra-commune `M3` |
|---|---:|---:|---:|---:|---:|---:|
| Toutes | 5 477 | 706 | 543 | ×1,31 | 0,857 / 0,773 | **0,659** |
| Projets individuels | 3 785 | 696 | 546 | ×1,29 | 0,873 / 0,798 | **0,678** |
| Projets promoteurs | 1 692 | 725 | 533 | ×1,36 | 0,822 / 0,715 | **0,608** |

Le classement intra-commune est le résultat robuste. Le niveau ne l'est pas : l'écart de ×1,29 sur les projets individuels, où l'option de densification est faible, est compatible avec une **sous-estimation du sol par `M3` d'environ 20–25 %**, net d'une éventuelle valeur résiduelle du bâti. Nous ne l'interprétons plus comme une prime d'option. Le critère de démolition admet aussi des démolitions partielles, et la sélection des maisons démolies n'est pas modélisée (Dye & McMillen, 2007 ; Clapp & Salavei, 2010).

#### 5.5 Collectif dense : évaluation sans fuite de la valeur totale

Tableau 4 : appartements 75/92/93/94 (Phase 8B). Le filtre 3×IQR écarte de 1,3 à 3,0 % des ventes.

| Dép. | Protocole | Ratio méd. | MdAPE | COD 3×IQR | COD non écrêté | PRD | PRB | VEI approché | > ±20 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | CV parcellaire 2014–23 | 1,019 | 11,6 % | 16,0 % | 47,7 % | 1,047 | −0,049 | −3,4 % | 27,7 % |
| 75 | Hors-temps 2024–26 | 1,023 | 12,5 % | 16,7 % | 49,8 % | 1,071 | −0,058 | −5,9 % | 29,9 % |
| 92 | CV parcellaire 2014–23 | 1,012 | 10,6 % | 14,5 % | 25,5 % | 1,032 | −0,038 | −3,5 % | 23,9 % |
| 92 | Hors-temps 2024–26 | 1,039 | 10,8 % | 14,0 % | 25,6 % | 1,042 | −0,050 | −6,5 % | 23,3 % |
| 93 | CV parcellaire 2014–23 | 1,007 | 11,6 % | 16,5 % | 21,3 % | 1,042 | −0,082 | −7,6 % | 27,6 % |
| 93 | Hors-temps 2024–26 | 1,073 | 12,8 % | 15,9 % | 20,6 % | 1,043 | −0,072 | −7,8 % | 27,3 % |
| 94 | CV parcellaire 2014–23 | 1,006 | 10,6 % | 14,5 % | 19,9 % | 1,031 | −0,048 | −5,3 % | 23,9 % |
| 94 | Hors-temps 2024–26 | 1,047 | 10,8 % | 13,7 % | 17,7 % | 1,035 | −0,049 | −6,9 % | 22,0 % |

Lecture au regard de la norme IAAO 2013 : COD de 5–10 % pour le résidentiel homogène (copropriétés incluses), 5–15 % pour l'ancien hétérogène ; PRD dans [0,98 ; 1,03] ; PRB dans [−0,05 ; 0,05].

- **Dispersion** : le 92 et le 94 sont sous 15 %, mais au-dessus de 10 %. On ne peut parler de conformité que si le parc collectif francilien est classé « ancien/hétérogène ».
- **Équité verticale** : le PRD est hors norme partout. Le PRB est à la limite dans le 92 et le 94, hors cible à Paris et dans le 93. Les biens de faible valeur sont relativement surévalués.
- **Niveau** : un ratio médian hors-temps de 1,02 à 1,07 reflète la baisse de 2024–2026, non anticipée par un niveau gelé à 2023T4. Un rôle réel serait recalé chaque année.
- **Repère opérationnel** : 22 à 30 % des ventes s'écartent de plus de 20 % de la médiane.

Le COD non écrêté à Paris (47,7 %) montre le poids des cessions hors marché dans DVF brut (jusqu'à 181 €/m²). Un rôle fiscal devrait les identifier en amont, ce qui suppose les natures de cession de DV3F.

Ces chiffres portent sur la valeur **totale**. La valeur du sol implicite du collectif ajoute l'incertitude d'ancrage du §5.3 ; ses métriques de la Phase 7 (COD débruité 22–24 %) ne sont pas une évidence indépendante.

#### 5.6 Bruit de transaction sur le même lot

Paires de reventes du même lot de copropriété, sans permis entre les deux ventes :

| Horizon | Paires | $\sigma_{\text{tx}}$ (MAD) |
|---|---:|---:|
| 0,5–1 an | 3 733 | 13,2 % |
| 1–2 ans | 9 125 | 11,0 % |
| 2–3 ans | 13 623 | 8,9 % |
| 0,5–3 ans | 26 481 | 10,2 % (Paris 11,0 % ; 92 9,2 % ; 93 10,0 % ; 94 9,4 %) |

La dispersion décroît avec l'horizon, signe de reventes rapides sélectionnées. Le chiffre de la v2, apparié sur la parcelle et non sur le lot (13,4–13,7 % à Paris), surestimait le bruit.

### 6. Limites

1. **Support** : 57 TAB à Paris. Aucun résultat de niveau n'est validé en hyper-centre.
2. **Millésimes** : cadastre, PLU, BDNB, GTFS et bruit sont pris à leur millésime récent, non à la date de vente. Le protocole hors-temps n'est donc étanche que pour les prix.
3. **CV par blocs** : la CV du collectif est parcellaire. La CV par blocs spatiaux, et par opération de lotissement pour les TAB, reste à faire.
4. **Inférence** : pas encore d'intervalles *bootstrap* sur le COD, le PRD et le PRB.
5. **Démolitions** : critère incluant des démolitions partielles, pas de vérification de réalisation, sélection non modélisée.

---

## Partie III — Article 2 : Patrimoine foncier résidentiel francilien et assiette d'une taxe foncière (plan détaillé)

### 1. Masse foncière résidentielle

Stock : 1 536 767 bâtiments-groupes, 5 950 901 logements. Valeur résidentielle totale : 2 275 Md€. À l'ancrage de 2 400 €/m² pour le collectif et de 1 710 €/m² pour les maisons, le sol représente 1 325 Md€ (58 %), dont 636 Md€ à Paris.

Le §5.3 de l'article 1 montre que ce niveau dépend de l'ancrage. La masse sera donc présentée **comme une fonction de l'ancrage**, sur une fourchette justifiée par des coûts externes (ICC/PRLN, EPTB). Il faut aussi corriger le biais de niveau suggéré par les démolitions (×1,29) et réconcilier le total avec les comptes de patrimoine de l'INSEE (terrains bâtis des ménages).

### 2. Le cycle de taux 2022–2025 (Phase 8A, séries observées)

| Série observée | Variation 2021T4–22T2 → 2024T4–25T2 |
|---|---:|
| Capacité d'emprunt à 20 ans (taux MIR, mensualité constante) | −16,4 % |
| TAB, indice hédonique | −16,2 % |
| Appartements 75/92/93/94, ventes répétées du même lot (113 729 paires) | −5,7 % |
| Maisons IDF, ventes répétées de la même parcelle (46 458 paires) | −3,5 % |
| IRL INSEE (nominal ; indice légal de révision, plafonné à 3,5 % de 2022T3 à 2024T1) | +8,6 % |
| IPC INSEE | +9,9 % |
| **IRL déflaté par l'IPC** | **−1,3 %** |
| Loyers d'annonce ANIL, appartements IDF, 2022 → 2024 | +8,1 % nominal / **+1,1 % réel** |
| Loyers d'annonce ANIL, appartements Paris, 2022 → 2024 | +10,4 % nominal / **+3,2 % réel** |

Les terrains à bâtir suivent quasiment 1 pour 1 la capacité d'emprunt. Le multiple prix/IRL se comprime de 22,8 % pour les TAB et de 13,1 % pour les appartements. La v2 et la première version de la Phase 8A présentaient l'IRL comme des « loyers réels » en hausse : c'était une erreur, car l'IRL est un indice nominal de révision des baux, construit sur l'inflation.

Lecture : la baisse des prix est un choc d'actualisation et de crédit. Les loyers des baux en cours suivent l'inflation, par construction de l'IRL ; les loyers de relocation progressent un peu plus vite. Il s'agit d'un seul cycle, sans variation exogène : le constat est descriptif.

**Test en coupe du *land leverage* (Phase 8C).** On utilise des ventes répétées observées, avec la part foncière communale mesurée avant le choc, sans le modèle `M3`. Pour les maisons, les communes où le sol pèse le plus surperforment pendant la hausse de la capacité d'emprunt (2014–2021), puis baissent davantage pendant le choc de taux (Δθ = −0,10 par unité de part foncière, t ≈ 4). C'est la prédiction de Bostic et al. (2007) et de Bourassa et al. (2011), vérifiée sur prix observés et non imposée par construction. Pour les appartements de la petite couronne et de Paris, la sous-performance des zones à forte part foncière commence en 2020 (effet Covid) et ne s'accentue pas pendant le choc de taux. Il s'agit d'un seul cycle, sans choc de taux exogène : le résultat est descriptif mais non mécanique.

**Conséquence de design.** Une taxe à taux fixe sur la valeur vénale du sol transmet le cycle de taux au budget local (assiette TAB −16 % entre 2022 et 2025). Un produit voté puis réparti selon la valeur relative $\phi_{i,t} = \log P_{L,it} - \gamma_t$ neutralise ce cycle tout en conservant les écarts de valeur entre parcelles. C'est la logique des taux ajustés au produit des impôts fonciers américains, et celle des valeurs locatives cadastrales.

### 3. Capitalisation des nouvelles stations de métro (2020–2024)

Ventes de 92/93/94 à 0–650 m de 18 nouvelles stations, comparées à des ventes à 900–2 000 m du même corridor. Les stations sont :

- M14 Nord, 12/2020 (dont Porte de Clichy) ;
- M4 Sud, 01/2022 ;
- M11 Est, 06/2024 ;
- M14 Sud et Saint-Denis Pleyel, 06/2024.

Effets fixes maille 250 m et cohorte × trimestre, contrôles de structure, VEFA exclues ; 88 754 ventes. L'inférence est faite par station (CR1 et wild bootstrap restreint, poids de Webb ; Cameron, Gelbach & Miller, 2008 ; Webb, 2023).

| Spécification | Post-ouverture | t (maille 250 m) | t (station) | p wild (station) |
|---|---:|---:|---:|---:|
| 18 stations | +7,1 % | 8,0 | 3,6 | 0,002 |
| Sans Saint-Denis Pleyel (village olympique) | +6,9 % | 7,7 | 3,4 | 0,004 |
| Appartements seuls | +7,2 % | 7,7 | 3,4 | 0,004 |
| + tendance linéaire traités × cohorte | +2,2 % | 1,6 | 0,9 | 0,378 |
| Écart post − pré-tendance extrapolée, k ∈ [−6, −4] (Rambachan & Roth, 2023, M = 0) | +0,2 % | — | 0,03 | — |

Par corridor, l'écart va de +0,8 % (M4 Sud, non significatif) à +10,9 % (M14 Nord). Avec 2 à 7 stations par cohorte, l'inférence par corridor est fragile.

**Lecture.** Les prix montent plus vite près des nouvelles stations, de l'ordre de +7 % après l'ouverture. Mais cet écart prolonge une tendance différentielle d'environ +1 point par an, déjà visible six ans avant l'ouverture : on ne peut pas attribuer l'écart à l'ouverture elle-même. La v2/8A annonçait un « gain réel purgé de +5,2 %, t = 6,2 ». Ce chiffre reposait sur une inférence par maille, qui surestimait la précision d'un facteur 2, et ignorait la pré-tendance. Pour la fiscalité, le résultat utile est descriptif : une assiette en valeur relative capte les plus-values localisées autour des gares, quelle qu'en soit la cause (anticipation de long terme, gentrification ou effet propre de la station).

### 4. Transferts comptables d'une assiette foncière

À recettes régionales constantes, remplacer une taxe uniforme sur la valeur vénale par une taxe uniforme sur le sol produit des transferts. Leur **signe est entièrement déterminé** par la part foncière du groupe relativement à la part régionale (58,2 %) : Paris (77,7 %) et les Hauts-de-Seine (65,1 %) paient plus, la Grande Couronne (30–46 %) moins.

Ces transferts sont présentés comme une **identité comptable**. L'information empirique tient dans les parts foncières et dans leur incertitude, pas dans la « progressivité ». Les rangs par niveau de vie sont des **déciles de bâtiments-groupes classés selon le niveau de vie moyen de leur carreau Filosofi**, non pondérés (D1 = 1,30 M de logements, D10 = 0,86 M). Ils ne mesurent pas l'incidence sur les ménages.

### 5. Comparaison à la TFPB

La comparaison au produit REI 2025 (9,31 Md€, composantes E13 + E23 + E33) est **suspendue** tant que la part habitation n'est pas isolée. Le sens du biais introduit par les locaux professionnels est ambigu (referee n° 1, §4.11) : il dépend de la part professionnelle locale.

À faire :

- reconstruire la TFPB habitation par commune (Fichiers fonciers / MAJIC ou REI détaillé), puis comparer au niveau du local ;
- présenter des scénarios à recettes régionales constantes et à recettes locales préservées ;
- adopter une capitalisation de long terme complète (Høj, Jørgensen & Schou, 2018), dont l'incidence tombe sur les propriétaires à l'annonce ;
- traiter les exonérations du logement social ;
- situer la proposition par rapport à la RVLLH, reportée à 2031 ;
- discuter le foncier non résidentiel (Plummer, 2010).

### 6. Discontinuité PLU (annexe descriptive)

Le saut U vs A/N (×3,54 à ±200 m, croissant avec la bande) mesure la **valeur d'une autorisation de bâtir** (Plantinga, Lubowski & Stavins, 2002), pas une « taxe de zonage ». Il reste descriptif tant que les frontières partagées ne sont pas reconstruites segment par segment (Keele & Titiunik, 2015 ; estimateur CCT, McCrary, *donut*, exclusion des zones AU).

---

## Annexe A — Réponse aux demandes des referees

| Demande | Statut v3 | Où |
|---|---|---|
| M1 — Scinder, retirer le matériel d'audit | **Fait** : deux articles ; l'audit est déplacé en annexe | Parties I–III |
| M2 — Définir l'estimand | **Fait** | Art. 1 §2 |
| M3a — Transmission BCE mécanique | **Retirée** ; remplacée par un constat descriptif sur séries observées | Art. 2 §2 |
| M3b — Continuité maisons ↔ appartements | Retirée des résultats ; contrôle de cohérence à présenter en niveau par couronne (ratios 0,48 / 0,81 / 4,01) | — |
| M3c — Prédictibilité du *Land Share* | **Retirée** (propriété du modèle) | — |
| M3d — Shapley sur foncier prédit | **Retiré** ; seule la ligne TAB observés peut subsister en annexe, avec *bootstrap* spatial à faire | — |
| M4 — σ_tx sur le même lot, par horizon | **Fait** | Art. 1 §5.6 |
| M5 — Métriques IAAO brutes, seuils exacts, repère DK | **Fait**, hors intervalles *bootstrap* | Art. 1 §5.5 |
| M6 — Éliminer les fuites | **Fait pour le collectif** : base estimée sur ≤ 2023, calibration imbriquée, plis SHA-256, aucun filtre sur Y. CV par blocs : à faire | Art. 1 §4–5.5 |
| M7 — Ancrage du coût, convergence | **Fait** : convergence de `M3`, sensibilité à l'a priori, profil de l'ancrage collectif. Propagation jusqu'aux masses : à faire | Art. 1 §5.3 |
| M8 — Démolitions post-vente, étalon naïf, intra-commune, niveau | **Fait**, sauf modèle de sélection ; ratio réinterprété comme biais de niveau possible | Art. 1 §5.4 |
| M9 — RDD PLU | **À faire** (frontières partagées) | Art. 2 §6 |
| M10 — Simulation fiscale | **Partiel** : transferts requalifiés en identité comptable, déciles renommés ; TFPB habitation à faire | Art. 2 §4–5 |
| M11 — Externalités à 50 m | Retirées des articles ; vocabulaire « paradoxe » abandonné | — |
| M12 — Citations | **Fait** | Annexe B |
| Codex 1 — Validations de bout en bout | Partiel (voir M6) ; millésimes des covariables non datés | Art. 1 §6 |
| Codex 4.5 — Démolitions avec `as_tab=True` et M3 non aveugle | **Corrigé** : `M3` ré-estimé sans ces parcelles, spline maison | Art. 1 §5.4 |
| Codex 4.7 — `hash(str(p))` non reproductible | **Corrigé** (SHA-256) | Art. 1 §4 |
| Audit Phase 8 — GPE, IRL, IAAO, prior, ancrage | **Fait** | Art. 2 §2–3 ; Art. 1 §5.3, §5.5 |

## Annexe B — Corrections bibliographiques appliquées

1. Greenwald & Guren (2025, *AER*) : la fourchette est **32–53 %** (version publiée), et non 32–55 %.
2. Combes, Duranton & Gobillon (2021) : l'élasticité du capital vaut **0,65**. Ce papier ne traite pas de la non-identifiabilité d'un *Builder's Model*.
3. Combes, Duranton & Gobillon (2019) : les élasticités de 0,03–0,08 varient **selon la taille de l'aire urbaine**. Le papier est désormais cité comme précurseur direct.
4. Knoll, Schularick & Steger (2017) : les ~80 % de la hausse attribués au foncier concernent la période **depuis la Seconde Guerre mondiale**.
5. Davis & Heathcote (2007) : part foncière moyenne de **36 % sur 1975–2006** ; prix réel du sol 3,3 fois plus volatil que celui des structures.
6. Gloudemans (2011, *Fair & Equitable*) : **retiré** (non vérifiable). Le PRB est sourcé par IAAO (2013) et Gloudemans & Almy (2011). Ses limites sous erreur de mesure sont rappelées (McMillen & Singh, 2020).
7. Seuils IAAO : 2013, tableau 1-3, avec des fourchettes par classe de biens. La norme révisée, approuvée par le conseil d'administration de l'IAAO en 2026, place le VEI comme indicateur principal d'équité verticale. **Les fourchettes finales de la norme 2026 sont à vérifier sur le texte approuvé avant soumission.**
8. Glaeser & Gyourko : le saut U/A-N n'est pas une « taxe de zonage ». Il mesure la valeur d'une autorisation de bâtir (Plantinga et al., 2002).
9. Bonnet, Bono, Chapelle & Wasmer (2014) : cité sous son titre anglais.
10. « Shapley-Owen » remplacé par « valeur de Shapley par blocs » (Grömping, 2007).
11. Boes & Nüesch (2011) : il s'agit du bruit **aérien** et des **loyers** à Zurich.
12. Danemark : la *grundskyld* coexiste avec l'impôt sur la valeur immobilière. L'abattement de prudence de 20 % et le seuil de recours de 20 % sont deux règles distinctes.
13. Références ajoutées : Bostic, Longhofer & Redfearn (2007) ; Bourassa, Hoesli, Scognamiglio & Zhang (2011) ; Bourassa & Hoesli (2022) ; Gedal & Ellen (2018) ; Plummer (2010) ; Høj, Jørgensen & Schou (2018) ; Avenancio-León & Howard (2022) ; McMillen & Singh (2020) ; Keele & Titiunik (2015) ; Clapp & Salavei (2010) ; Plantinga, Lubowski & Stavins (2002) ; Grömping (2007) ; Rambachan & Roth (2023) ; Cameron, Gelbach & Miller (2008) ; Gibbons & Machin (2005).

## Bibliographie

- Albouy, D., Ehrlich, G., & Shin, M. (2018). Metropolitan land values. *Review of Economics and Statistics*, 100(3), 454–466.
- Avenancio-León, C. F., & Howard, T. (2022). The assessment gap: Racial inequalities in property taxation. *Quarterly Journal of Economics*, 137(3), 1383–1434.
- Bonnet, O., Bono, P.-H., Chapelle, G., & Wasmer, É. (2014). Does housing capital contribute to inequality? A comment on Thomas Piketty's *Capital in the 21st Century*. Sciences Po LIEPP Working Paper n° 25.
- Bonnet, O., Chapelle, G., Trannoy, A., & Wasmer, É. (2021). Land is back, it should be taxed, it can be taxed. *European Economic Review*, 134, 103696.
- Bostic, R. W., Longhofer, S. D., & Redfearn, C. L. (2007). Land leverage: Decomposing home price dynamics. *Real Estate Economics*, 35(2), 183–208.
- Bourassa, S. C., & Hoesli, M. (2022). Hedonic, residual, and matching methods for residential land valuation. *Journal of Housing Economics*, 58(A), 101870.
- Bourassa, S. C., Hoesli, M., Scognamiglio, D., & Zhang, S. (2011). Land leverage and house prices. *Regional Science and Urban Economics*, 41(2), 134–144.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414–427.
- Clapp, J. M., Cohen, J. P., & Lindenthal, T. (2023). Are estimates of rapid growth in urban land values an artifact of the land residual model? *Journal of Real Estate Finance and Economics*, 66(2), 373–421.
- Clapp, J. M., & Salavei, K. (2010). Hedonic pricing with redevelopment options: A new approach to estimating depreciation effects. *Journal of Urban Economics*, 67(3), 362–377.
- Combes, P.-P., Duranton, G., & Gobillon, L. (2019). The costs of agglomeration: House and land prices in French cities. *Review of Economic Studies*, 86(4), 1556–1589.
- Combes, P.-P., Duranton, G., & Gobillon, L. (2021). The production function for housing: Evidence from France. *Journal of Political Economy*, 129(10), 2766–2816.
- Davis, M. A., & Heathcote, J. (2007). The price and quantity of residential land in the United States. *Journal of Monetary Economics*, 54(8), 2595–2620.
- Davis, M. A., Larson, W. D., Oliner, S. D., & Shui, J. (2021). The price of residential land for counties, ZIP codes, and census tracts in the United States. *Journal of Monetary Economics*, 118, 413–431.
- Diewert, W. E., de Haan, J., & Hendriks, R. (2015). Hedonic regressions and the decomposition of a house price index into land and structure components. *Econometric Reviews*, 34(1–2), 106–126.
- Dye, R. F., & McMillen, D. P. (2007). Teardowns and land values in the Chicago metropolitan area. *Journal of Urban Economics*, 61(1), 45–63.
- Gedal, M., & Ellen, I. G. (2018). Valuing urban land: Comparing the use of teardown and vacant land sales. *Regional Science and Urban Economics*, 70, 190–203.
- Gibbons, S., & Machin, S. (2005). Valuing rail access using transport innovations. *Journal of Urban Economics*, 57(1), 148–169.
- Gloudemans, R. J., & Almy, R. R. (2011). *Fundamentals of Mass Appraisal*. Kansas City, MO: IAAO.
- Greenwald, D. L., & Guren, A. (2025). Do credit conditions move house prices? *American Economic Review*, 115(10), 3559–3596.
- Grömping, U. (2007). Estimators of relative importance in linear regression based on variance decomposition. *The American Statistician*, 61(2), 139–147.
- Høj, A. K., Jørgensen, M. R., & Schou, P. (2018). Land tax changes and full capitalisation. *Fiscal Studies*, 39(2), 365–380.
- IAAO (2013). *Standard on Ratio Studies*. Kansas City, MO: International Association of Assessing Officers.
- IAAO (2026). *Standard on Ratio Studies* (révision approuvée en 2026 ; texte final à vérifier).
- Keele, L. J., & Titiunik, R. (2015). Geographic boundaries as regression discontinuities. *Political Analysis*, 23(1), 127–155.
- Knoll, K., Schularick, M., & Steger, T. (2017). No price like home: Global house prices, 1870–2012. *American Economic Review*, 107(2), 331–353.
- McMillen, D., & Singh, R. (2020). Assessment regressivity and property taxation. *Journal of Real Estate Finance and Economics*, 60(1–2), 155–169.
- Plantinga, A. J., Lubowski, R. N., & Stavins, R. N. (2002). The effects of potential land development on agricultural land prices. *Journal of Urban Economics*, 52(3), 561–581.
- Plummer, E. (2010). Evidence on the distributional effects of a land value tax on residential households. *National Tax Journal*, 63(1), 63–92.
- Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends. *Review of Economic Studies*, 90(5), 2555–2591.
- Trannoy, A., & Wasmer, É. (2022). *Le grand retour de la terre dans les patrimoines*. Paris : Odile Jacob.
- Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. *Canadian Journal of Economics*, 56(3), 839–858.

*Les autres références de la v2 vérifiées par les referees restent valables (Ahlfeldt et al., 2015 ; Arnott & Stiglitz, 1979 ; Brueckner, 1986 ; Fack & Grenet, 2010 ; Oates & Schwab, 1997 ; Rosen, 1974 ; Turner, Haughwout & van der Klaauw, 2014, etc.) et seront reprises selon les besoins de chaque article.*
