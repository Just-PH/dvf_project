# Note de recherche / Pré-papier : Identification du foncier nu, décomposition de la rente urbaine et faisabilité d’une *Land Value Tax* en Île-de-France (2014–2026)

> **Statut** : Pré-papier de recherche (*pre-paper* interne — audit critique avant soumission).  
> **Périmètre** : Île-de-France (`75, 77, 78, 91, 92, 93, 94, 95`), 2014–2026 S1 (`2 169 346` mutations `Vente` valides ; `462 357` maisons simples ; `37 138` terrains à bâtir ; `1 162 272` appartements ; `1 536 767` bâtiments-groupes / `5 950 901` logements).

---

## 1. Titres provisoires, Résumé structuré (Abstract) & Ciblage éditorial

### 1.1 Titres provisoires

- **Titre (FR)** : *Séparer la terre de la pierre à l’échelle d’une métropole mondiale : identification du foncier nu, décomposition de la rente urbaine et faisabilité d’un impôt foncier pur en Île-de-France*
- **Title (EN)** : *Separating Land from Structures in a Global Megacity: Bare-Land Identification, Urban Rent Decomposition, and the Feasibility of a Pure Land Value Tax in Greater Paris*

### 1.2 Résumé structuré (Abstract)

L’imposition pure de la valeur du sol nu (*Land Value Tax*, LVT) se heurte à deux défis majeurs : l’inobservabilité du foncier nu dans les cœurs urbains densément bâtis et la capacité d’une administration à produire une assiette conforme aux standards de l’IAAO. En appariant l’exhaustivité des transactions franciliennes (DVF, 2014–2026 S1) au cadastre, au bâti (BDNB, DPE), au zonage (GPU PLU), aux temps d’accès ferrés en pointe (GTFS IDFM), aux permis Sit@del, aux cartes stratégiques de bruit routier ($L_{\text{den}}$) et aux données socio-fiscales (IPS collèges, Filosofi 200 m, REI 2025), nous testons l’identifiabilité économétrique et fiscale du foncier nu sur la première métropole d’Europe continentale.

Quatre résultats structurent l’article. Premièrement, un **paradoxe d’ablation** montre que l’ajout de variables socio-économiques améliore la prédiction intra-échantillon des maisons ($R^2_{\log}$ de `0,6504` à `0,6955`) mais dégrade l’estimation aveugle des terrains à bâtir tenus à l’écart (COD de `43,7 %` à `47,5 %`), imposant de purger le rôle fiscal de toute variable sociale. Un modèle structurel joint (`M3`, maisons + terrains à bâtir pondérés par IPW, ancré sur BT01) passe avec succès deux validations sur-identifiées : la continuité spatiale Maisons↔Appartements sur `2 065` mailles mixtes 1×1 km ($r = 0,920$ après normalisation par la densité FAR, $\hat{\eta}_{\text{FAR}} = 0,86$) et `8 397` démolitions-reconstructions (*teardowns* Sit@del, $r = 0,814$, prime promoteur `×1,887` contre `×1,275` pour les particuliers). Deuxièmement, trois mécanismes d’identification éclairent la rente : un saut PLU de `×3,54` à `±200 m` (`Zone U` vs `A/N`), une semi-élasticité au taux de crédit `1,65×` plus forte sur le sol nu (`-5,15 % / +1 pp`) que sur les maisons (`-3,13 %`), confirmée sur `38 742` paires de ventes répétées (`-7,36 %` vs `-3,17 %`), et une décomposition de Shapley-Owen sur `46 320` carreaux de 250 m révélant que `83,2 %` des `83,6 %` expliqués relèvent d’un tri spatial partagé, avec un basculement d’échelle où « Les Gens » (IPS et mixité) deviennent le premier corrélat intra-Paris (`31,4 %`). Troisièmement, un algorithme CAMA par **Graphe Parcellaire Anisotrope** sur `890 988` ventes (`75, 92, 93, 94`) atteint un PRB IAAO conforme (`-0,039` à `-0,041`) et un COD débruité du bruit transactionnel diracien $\sigma_{\text{tx}}$ de `8,5 %` à `13,9 %` sur la valeur totale en collectif (échouant en revanche sur les terrains de Petite Couronne à `63,0 %`), tout en révélant une décote acoustique nette en Petite Couronne (`-1,7 %` à `-1,9 % / +10 dB`) contre un paradoxe haussmannien à Paris (`-0,23 %`) et un changement de signe du « vide autour » à 50 m (`+0,53 %` à Paris vs `-0,25 %` à `-0,99 %` en banlieue). Quatrièmement, le foncier nu résidentiel francilien atteint **`1 325 Md€`** (`58,2 %` des `2 275 Md€` sur `5,95 M` de logements), rendant une LVT pure progressive de D1 (`-33,6 %`) à D10 (`+29,5 %`), mais avec d’importantes réserves méthodologiques face à la TFPB réelle (REI).

### 1.3 Ciblage éditorial

Le programme de recherche contient la matière de deux manuscrits complémentaires plutôt que d’un seul article surchargé :

| Revue cible | Angle éditorial recommandé | Atout principal pour la revue | Risque majeur devant les referees |
| :--- | :--- | :--- | :--- |
| ***Journal of Urban Economics* (JUE)** *(Cible n° 1)* | **Méthode & Anatomie du sol** : modèle joint `M3`, *teardowns* Sit@del, transmission BCE en ventes répétées, décomposition Shapley-Owen et externalités 50 m. | Double validation sur-identifiée (`r=0,92` et *teardowns*), ventes répétées 2014–2026, contraste micro-spatial Paris vs `92/93/94`. | Fragilités causales (RDD PLU sans McCrary, modèle additif critiqué par Clapp et al., 2023). |
| ***Journal of Public Economics* (JPubE)** *(Cible parallèle)* | **« Land is Back, Can It Be Assessed? »** : faisabilité CAMA IAAO (Graphe anisotrope, COD débruité, PRB), incidence spatiale et endogénéité de l’assiette au tri scolaire. | Test opérationnel direct des thèses de Bonnet et al. (2021) ; comparaison réelle TFPB REI 2025. | Assiette REI incluant les locaux pro vs LVT purement résidentielle ; équilibre partiel ; Filosofi écologique. |
| ***Regional Science and Urban Economics* (RSUE)** | Papier méthodologique unifié centré sur le Graphe Parcellaire Anisotrope, l’incertitude conforme et les gradients micro-locaux. | Richesse spatiale (`1,6 M+` ventes, maillage 250 m / 50 m) et rigueur métrique IAAO. | Risque d’apparaître trop orienté « ingénierie CAMA » sans modèle structurel d’équilibre spatial. |
| ***Économie et Statistique*** | **Synthèse française de politique publique** : patrimoine foncier francilien (`1 325 Md€`), diagnostic de la TFPB 2025, révision des valeurs locatives. | Pertinence directe pour le débat fiscal français (Trannoy & Wasmer, 2022) et exemplarité open data. | Exigence de ventilation résidentielle exacte des bases REI DGFiP et de réconciliation INSEE. |

---

## 2. Diagnostic de nouveauté : ce qui est vraiment neuf vs ce qui confirme la littérature

### 2.1 Contributions frontières (véritablement neuves)

1. **Le paradoxe d’ablation et la séparation épistémique du CAMA** : En Phase 1, l’ajout des variables Filosofi 200 m améliore la prédiction sur maisons bâties (MdAPE `14,7 % → 13,4 %`), mais dégrade l’estimation aveugle des terrains nus (MdAPE `30,0 % → 35,9 %`, COD `43,7 % → 47,5 %`). Nous quantifions ainsi le biais de tri social incorporé par les modèles hédoniques standards et formalisons la séparation stricte entre *évaluation fiscale physique* (zéro variable sociale) et *explication économique de la rente*.
2. **La double validation sur-identifiée en cœur métropolitain** : Rares sont les travaux reliant formellement maisons, terrains nus, appartements et démolitions dans une même métropole mondiale. La réconciliation Maisons↔Appartements sur `2 065` mailles mixtes ($r = 0,920$, $\hat{\eta}_{\text{FAR}} = 0,86$) et l’épreuve de vérité sur `8 397` *teardowns* Sit@del ($r = 0,814$, prime promoteur `×1,887` vs `×1,275` individuel) mesurent directement l’écart entre valeur résidentielle d’usage et option réelle de densification.
3. **Le basculement d’échelle macro/micro entre Paris et sa couronne** : La décomposition de Shapley-Owen (Phase 5) prouve que `83,2 %` de la variance expliquée (`69,5` pts sur `83,6 %`) résulte d’un tri spatial inséparable, mais qu’à échelle intra-métropolitaine (intra-Paris `31,4 %`, intra-commune IPS `+4,41 %`), la composition socio-scolaire devance les infrastructures physiques — nuançant la neutralité naïve d’une rente purement ricardienne. À l’échelle micro-locale de 50 m (Phases 6–7), l’inversion entre Paris et les départements `92/93/94` documente simultanément le *paradoxe acoustique haussmannien* (`-0,23 %` vs `-1,68 %` à `-1,92 % / +10 dB`) et le changement de signe du « vide autour » (`+0,53 %` à Paris vs `-0,25 %` à `-0,99 %` en Petite Couronne).
4. **Le Graphe Parcellaire Anisotrope et le COD débruité du bruit diracien** : En mesurant le bruit transactionnel irréductible $\sigma_{\text{tx}}$ par ventes répétées de court terme (`9,5 %` maisons IDF, `13,7 %` appartements Paris, `31,8 %` TAB), nous séparons pour la première fois l’aléa de négociation/état intérieur de l’erreur fondamentale du rôle fiscal CAMA sur près de `900 000` ventes.

### 2.2 Résultats qui confirment ou adaptent la littérature

- **Non-identifiabilité du *Builder’s Model* sans ancrage** : L’estimation libre du coût collectif donne `1 200 €/m²` (irréaliste face à `2 400 €/m²`), confirmant Diewert, de Haan & Hendriks (2015) et Combes, Duranton & Gobillon (2021).
- **Effet de levier foncier (*land leverage*)** : L’amplification `1,65×` du choc monétaire 2022–2024 sur le sol nu confirme Davis & Heathcote (2007), Nichols, Oliner & Mulhall (2013) et Knoll, Schularick & Steger (2017).
- **Discontinuité de zonage & masse fiscale** : Le saut PLU (`×3,54` à `±200 m`) confirme Turner, Haughwout & van der Klaauw (2014) et Glaeser & Gyourko (2003), tandis que la masse foncière (`1 325 Md€`, `58,2 %`) donne une contrepartie micro-empirique aux thèses de Bonnet et al. (2021) et Trannoy & Wasmer (2022).

---

## 3. Revue de littérature critique & Positionnement

### 3.1 Séparation foncier / bâti & part foncière (*Land Share*)

La séparation entre terre et pierre oscille entre trois approches. La méthode résiduelle inaugurée par **Davis & Heathcote (2007)** (sol moyen de `38 %` aux États-Unis sur 1970–2003, volatilité double du bâti) et **Davis & Palumbo (2008)** (46 métropoles, hausse de `32 %` à `50 %`), puis granulée jusqu’aux *census tracts* par **Davis, Larson, Oliner & Shui (2021)**, soustrait le coût de remplacement déprécié au prix total. Toutefois, **Clapp, Cohen & Lindenthal (2023)** montrent que l’irréversibilité du bâti et l’option de redéveloppement biaisent mécaniquement ce résidu — ce que confirme notre Phase 1 (`2,9 %` à `10,0 %` de valeurs négatives sous `M1` et seulement `27,1 %` d’accord à `±15 %` avec `M2`). La voie directe sur terrains nus (**Nichols, Oliner & Mulhall, 2013** ; **Albouy, Ehrlich & Shin, 2018**) bute quant à elle sur une sélection géographique sévère (`104` TAB seulement à Paris). La troisième voie, structurelle, identifie la fonction de production du logement (**Epple, Gordon & Sieg, 2010** ; **Combes, Duranton & Gobillon, 2021**, estimant sur maisons neuves françaises une Cobb-Douglas à élasticité capital de `~0,65–0,80`, complétant **Combes et al., 2019** sur les coûts urbains `0,03–0,08`) ou le *Builder’s Model* additif de **Diewert, de Haan & Hendriks (2015)**. Notre modèle joint `M3` hybride ces approches : il couple maisons et TAB pondérés par IPW tout en conservant l’ancrage exogène sur l’indice BT01.

### 3.2 *Land Value Tax* (LVT), faisabilité CAMA & débat français

Depuis **Arnott & Stiglitz (1979)** (théorème d’Henry George), la littérature normative a établi qu’une taxe pure sur la rente foncière évite les distorsions sur le capital productif, et **Banzhaf & Lavery (2010)** montrent en Pennsylvanie que la *split-rate tax* stimule la densification en nombre de logements plutôt que l’étalement. En France, **Bonnet, Chapelle, Trannoy & Wasmer (2021)** démontrent dans un cadre à la Judd-Chamley que la terre « est de retour, doit être taxée et peut être taxée », prolongeant la **Note du CAE de Trannoy & Wasmer (2013)** et leur ouvrage évaluant le patrimoine foncier national autour de `7 000 Md€` (**Trannoy & Wasmer, 2022**). Mais l’exécution fiscale exige de satisfaire aux normes **IAAO (2013)** (`Ratio ∈ [0,90 ; 1,10]`, `COD ≤ 15–20 %`, `PRD ∈ [0,98 ; 1,03]`, `PRB ∈ [-0,05 ; +0,05]`). Les difficultés récentes de l’agence danoise **Vurderingsstyrelsen** lors de la refonte de l’*ejendomsvurdering* et du *grundskyld* (gel 2013–2023, puis recours à une marge de prudence et des plafonds face aux écarts CAMA) rappellent que le passage du théorème à l’impôt dépend de la maîtrise de l’erreur parcellaire — objet central de nos Phases 6 et 7.

### 3.3 Transmission monétaire au foncier vs bâti

À l’échelle séculaire, **Knoll, Schularick & Steger (2017)** montrent sur 14 pays (1870–2012) que `80 %` de l’appréciation réelle du logement provient du sol. À l’échelle du cycle du crédit, **Favara & Imbs (2015)** prouvent grâce à la déréglementation bancaire américaine que l’offre de crédit gonfle les prix là où l’offre foncière est inélastique, tandis que **Greenwald & Guren (2021, 2025)** montrent que la segmentation frictionnelle des marchés explique `32 %` à `55 %` de l’envolée prix/loyer. Notre étude apporte la contrepartie micro-temporelle sur le cycle européen 2014–2026 : face au choc BCE 2022–2024 et à coût de construction inerte (`BT01 +0,69 %`), le sol encaisse `1,65×` la variation des prix totaux, confirmé hors biais de composition en ventes répétées.

### 3.4 Zonage / PLU & discontinuités spatiales

**Glaeser & Gyourko (2003, 2018)** interprètent l’écart prix–coût comme une « taxe de zonage » source de transfert intergénérationnel et de mauvaise allocation spatiale, tandis que **Hilber & Vermeulen (2016)** démontrent en Angleterre la prédominance des contraintes réglementaires sur la géographie. **Cheshire & Sheppard (2002)** et surtout **Turner, Haughwout & van der Klaauw (2014)** formalisent l’évaluation de ces règles aux frontières municipales (*own-lot* vs externalités vs offre). Notre RDD `U` vs `A/N` mesure l’ampleur brute de ce coin réglementaire en Île-de-France (`×3,54` à `±200 m`), tout en en soulignant les limites d’identification causale (section 5.4).

### 3.5 Rente foncière, tri scolaire, *teardowns* et externalités micro-spatiales

Le modèle spatial quantitatif d’**Ahlfeldt, Redding, Sturm & Wolf (2015)** établit la très forte décroissance spatiale des externalités d’agglomération et résidentielles à Berlin. Pour le tri scolaire, **Black (1999)** (`2,5 %` pour `+5 %` de scores aux frontières), **Bayer, Ferreira & McMillan (2007)** (effet direct `< 1 %` mais auto-ségrégation massive) et **Fack & Grenet (2010)** à Paris (`1,4 %` à `2,4 %` par écart-type, atténué par le secteur privé) révèlent combien la qualité scolaire et de voisinage se confond dans les prix. Notre décomposition de Shapley-Owen (**Huettner & Sunder, 2012 ; Shorrocks, 2013**) transpose ce débat sur le *foncier nu pur*. Côté redéveloppement, nous étendons **Rosenthal & Helsley (1994)** et **Dye & McMillen (2007)** sur `8 397` démolitions Sit@del ; côté externalités à 50 m, nous confrontons **Wilhelmsson (2000)** et **Boes & Nüesch (2011)** (`-0,5 %/dB` sur Zurich) ainsi que **Gibbons, Mourato & Resende (2014)** (prime aux espaces verts anglais) à une réalité métropolitaine non linéaire : à Paris intra-muros, la hiérarchie haussmannienne neutralise la décote acoustique (`-0,23 %`) et inverse le signe de l’ouverture spatiale par rapport aux communes de Petite Couronne.

---

## 4. Données, Stratégie d’identification & Synthèse rigoureuse des résultats (Phases 0–7)

### 4.1 Hygiène DVF, géolocalisation et sélection des TAB (Phase 0)

Sur `5 561 004` lignes brutes DGFiP (`2 561 415` mutations, 2014–2026 S1), le filtrage strict hors VEFA (`308 451`), échanges (`12 880`), adjudications (`10 247`) et expropriations (`5 346`), sans aucune troncature sur le prix au m², isole `2 169 346` mutations `Vente` valides (`1 180 573` appartements simples, `469 303` maisons simples, `35 548` TAB explicites, `30 118` terrains nus urbains, `25 631` terrains agricoles). En intégrant les `3 818` `Vente terrain à bâtir`, le panel analytique (Phases 1–6) retient **`462 357` maisons simples** et **`37 138` TAB**. L’appariement cadastral Lambert-93 réussit à **`97,6 %`** exactement sur parcelle (`99,7 %` avec section), avec `99,0 %` des maisons mono-parcelles concordant à `±5 %` avec la surface cadastrale. La distribution des TAB présente un biais périphérique extrême : Paris ne compte que `104` TAB (`5 249,6 €/m²` médian) contre `12 910` en Seine-et-Marne (`246,4 €/m²`), et seulement `7 km²` parisiens réunissent `≥ 5` maisons et `≥ 3` TAB.

### 4.2 Paradoxe d’ablation & Modèle structurel joint `M3` (Phases 1–2)

En validation croisée spatiale par blocs de `5×5 km` (modèles entraînés sur les maisons, testés à l’aveugle sur les `37 138` TAB) :
- **Résiduel (`M1`) vs Builder’s (`M2`)** : `M1_2000_lin` produit `2,9 %` de valeurs foncières négatives (`5,3 %` à `2 400 €/m²`, `10,0 %` sans dépréciation) et un COD TAB de `42,4 %` (MdAPE `24,6 %`, PRB `-0,156`). `M2_free` identifie $c_{2020} = 1\,763 \pm 7$ €/m² ($\gamma = 0,314$, $R^2_{\log} = 0,696$), mais seuls `27,1 %` des maisons concordent à `±15 %` entre `M1` et `M2` (`22,8 %` divergent de `≥ 30 %`). La courbe d’âge bâti est non monotone (`pre_1914 = -17,3 %`, `1945–1960 = -16,0 %`, mais `bâti patrimonial = +12,5 %`, `meulière = +7,5 %`) avec une décote énergétique nette (`DPE F = -14,9 %`, `DPE G = -26,5 %`).
- **Paradoxe d’ablation** (Tableau 1) : BDNB et DPE améliorent continûment le sol nu sur TAB (`COD 55,7 % → 43,7 %`, `Ratio 0,571 → 0,767`), mais l’ajout d’IDFM/Filosofi dégrade la prédiction foncière hors-échantillon (`COD 47,5 %`, `Ratio 0,693`) malgré le gain apparent sur maisons (`R² 0,6504 → 0,6955`).

| Étape d’enrichissement (`M2_anc_2000`) | Maisons $R^2_{\log}$ | Maisons MdAPE | TAB Ratio méd. | TAB MdAPE | TAB COD | TAB PRD | $\gamma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. DVF seul | `0,6321` | `15,1 %` | `0,571` | `46,3 %` | `55,7 %` | `1,405` | `0,359` |
| 2. + Cadastre / PLU | `0,6344` | `15,0 %` | `0,577` | `45,7 %` | `54,0 %` | `1,390` | `0,373` |
| 3. + BDNB bâti | `0,6477` | `14,7 %` | `0,716` | `33,6 %` | `45,5 %` | `1,438` | `0,350` |
| 4. + DPE | `0,6504` | `14,7 %` | **`0,767`** | **`30,0 %`** | **`43,7 %`** | `1,455` | `0,341` |
| 5. + IDFM / Filosofi *(confounder)* | **`0,6955`** | **`13,4 %`** | `0,693` | `35,9 %` | `47,5 %` | `1,444` | `0,335` |

- **Modèle structurel joint `M3`** (sans Filosofi, champ RBF à `80` nœuds macro + `320` nœuds locaux, splines de surface parcellaire `250/500/1000/2500 m²`, effets fixes trimestriels) :
$$P_i^{\mathcal{H}} = \exp(\Phi_{\text{land},i}\alpha + B_{\text{lot}}(S_i)\gamma_H) + c_{2020}\cdot \text{BT01}_i \cdot S_{\text{bâti},i}\exp(X_{\text{bâti},i}\beta), \qquad P_j^{\mathcal{T}} = \exp(\Phi_{\text{land},j}\alpha + B_{\text{lot}}(S_j)\gamma_T + \delta_{\text{TAB}})$$
`M3_joint_strict` atteint sur TAB un ratio médian de `0,979`, un MdAPE de `18,5 %` et un COD de `37,4 %` ($c_{2020} = 1\,709$ €/m², contre `24,1 %` et `0,860` pour `M2_houses_clean`) ; la pondération IPW (`M3_joint_ipw`) réduit le biais vertical (`PRB = -0,090`), tandis que `M3_joint_shift` estime une prime modeste de terrain viabilisé $\delta_{\text{TAB}} = +1,1\,\%$. À l’inverse, `M4_joint_gbdt` détruit l’équité verticale (`PRB = -0,454`). En incertitude conforme de Mondrian (`M3_joint_ipw`), les intervalles atteignent exactement `80,0 %` et `90,0 %` de couverture, avec des facteurs multiplicatifs médians de `×1,58` / `×2,16` (`×2,43` / `×3,55` en Petite Couronne).

### 4.3 Continuité Maisons ↔ Appartements & Validation directe (Phases 2–5)

1. **Extension aux `1 162 272` appartements (Phase 3)** : Calibré par DPE ($\alpha_{\text{hab}} = 0,580$ à Paris, `0,603` en PC, `0,602` en GC) et ancré à `2 400 €/m²` (`1 200 €/m²` en estimation libre), le modèle collectif chiffre le *Land Share* médian parisien à **`77,7 %`** (`21 642 €/m²` de sol nu). Sur **`2 065` mailles mixtes 1×1 km**, la corrélation spatiale entre le sol nu dérivé des maisons (`M3`) et celui dérivé des appartements ($p_{\text{CF}} \times \text{FAR}_{\text{eff}}$) passe de **`r = 0,803`** brut à **`r = 0,920`** après normalisation par la densité réglementaire FAR ($\hat{\eta}_{\text{FAR}} = 0,86$, soit `×1,82` par doublement du FAR ; ratios bruts Appart/Maison de `×1,30` en GC, `×2,60` en PC et `×9,80` dans les `25` mailles mixtes de Paris).
2. **Spatial RDD PLU (Phase 2)** : Aux limites `Zone U` vs `Zones A/N` (FE commune + année + distance linéaire + $\log(\text{surface})$, SE clusterisés par commune), la discontinuité atteint **`+1,264 ± 0,037`** à `±200 m` ($N = 49\,232$, `848` communes, **`×3,54`** ; médianes `257 €` vs `13,0 €/m²`), et `×4,08` à `±300 m` / `×4,83` à `±500 m`.
3. **Transmission monétaire BCE & Ventes Répétées (Phases 2 & 4)** : Sur `46` trimestres, $\Delta_4 \log p_L$ (`M3`) réagit aux taux de crédit (lag 4m) à **`-5,15 % / +1 pp`** (`SE HAC = 1,02 %`, $t = -5,04$, $R^2 = 0,33$), soit **`1,65×`** l’élasticité des maisons (`-3,13 %`, $t = -2,55$), avec un BT01 inerte (`+0,69 %`, $t = 0,95$) et une réponse au DFR BCE de `-2,65 %` ($t = -6,57$). Sur **`38 742` paires de ventes répétées propres** (`36 111` parcelles, écart médian `4,6` ans), les indices concordent ($r = 0,955$ sur maisons, $r = 0,614$ sur foncier implicite) et confirment l’amplification foncière hors biais de composition (**`-7,36 %` ± `1,51 %`** sur le sol implicite contre **`-3,17 %` ± `1,07 %`** sur les maisons).
4. **Validation directe sur `8 397` *teardowns* Sit@del (Phase 5)** : Sur les maisons suivies d’un permis de démolir, la prédiction aveugle `M3` corrèle à **`r = 0,814`** (`538` vs `772 €/m²`, ratio médian **`1,385`** : `1,383` en PC, `1,388` en GC), se dissociant entre **`1,275`** sur `5 830` démolitions individuelles (`r = 0,851`) et **`1,887`** sur `2 567` opérations promoteurs (`r = 0,782`). Sur les `14 685` TAB appariés à un PC Sit@del, les promoteurs représentent `28,2 %` des projets en Petite Couronne (payés `×1,31`) contre `3,0 %` en Grande Couronne (`×1,13`).

### 4.4 Décomposition partielle de la rente : « Infrastructures vs Les Gens » (Phase 5)

Sur les `46 320` mailles de 250 m (`R²_OLS = 83,6 %`, pondéré logements `92,1 %`, GBDT CV `89,1 %`), la décomposition exacte de Shapley-Owen attribue `39,1 %` à **B1. Transports (GTFS)**, `25,0 %` à **B2. PLU/Constructibilité**, `10,4 %` à **B3. Environnement/Bruit** et `25,5 %` à **B4. « Les Gens » (IPS collèges + Filosofi)**. Mais les bornes strictement uniques ne somment qu’à **`14,1 %`** (`9,5 %` B1, `3,2 %` B2, `0,3 %` B3, `1,0 %` B4) : **`69,5` pts (`83,2 %` du $R^2$)** relèvent du tri spatial partagé. En revanche, à échelle intra-couronne, **B4 « Les Gens »** passe de `18,1 %` en Grande Couronne (`R² = 70,5 %`) à `24,8 %` en Petite Couronne (`69,4 %`) et devient **premier** intra-Paris (`31,4 %` sur `60,6 %`, devant B3 `30,4 %`, B1 `29,5 %`, B2 `8,6 %`). En effets fixes commune (`1 261` clusters), `+10 pts` d’IPS public pèsent **`+4,41 %`** (`t = 4,0`, confirmé à `+4,55 %` sur TAB purs) contre `-15,94 %` par `+10 min` GTFS (`t = -9,6`) et `+27,13 %` sur $\log(1+\text{FAR}_{p90})$ (`t = 19,7`).

### 4.5 Faisabilité CAMA sur la Métropole dense & Externalités 50 m (Phases 6–7)

Sur le cœur métropolitain (`75, 92, 93, 94`, `185 504` parcelles uniques enrichies, `890 988` ventes analysées dont `781 453` appartements et `109 535` maisons), l’ajout au modèle physique GBDT d’un **Graphe Parcellaire Anisotrope** (réseau laplacien SPD freiné aux frontières PLU, de bruit $L_{\text{den}}$, de « vide autour » à 50 m et de FAR) calibré par Huber (PRB) puis débruité du bruit transactionnel diracien $\sigma_{\text{tx}}$ donne le bilan IAAO du Tableau 2.

| Segment & Département | Ventes | $\sigma_{\text{tx}}$ diracien | COD lisse (P2/P3) | COD brut (Graphe) | **COD débruité** | MdAPE | PRD | **IAAO PRB** | **2024–26 COD débruité** |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paris (75) — Apparts** | `361 598` | `13,7 %` | `20,0 %` | `18,6 %` | **`13,9 %`** | `11,5 %` | `1,068` | **`-0,039`** | **`13,2 %`** |
| **Hauts-de-Seine (92) — Apparts** | `202 020` | `11,2 %` | `17,8 %` | `15,3 %` | **`11,6 %`** | `10,5 %` | `1,041` | **`-0,040`** | **`9,9 %`** |
| **Seine-Saint-Denis (93) — Apparts** | `88 717` | `11,6 %` | `16,9 %` | `13,1 %` | **`8,5 %`** | `10,1 %` | `1,031` | **`-0,040`** | **`6,7 %`** |
| **Val-de-Marne (94) — Apparts** | `129 118` | `10,9 %` | `17,0 %` | `13,7 %` | **`9,8 %`** | `10,1 %` | `1,033` | **`-0,041`** | **`7,8 %`** |
| **Hauts-de-Seine (92) — Maisons** | `25 691` | `13,3 %` | `29,5 %` | `21,8 %` | **`18,0 %`** | `14,6 %` | `1,085` | `-0,100` | **`17,9 %`** |
| **Seine-Saint-Denis (93) — Maisons** | `44 681` | `12,3 %` | `19,7 %` | `17,1 %` | **`13,3 %`** | `12,0 %` | `1,058` | `-0,118` | **`13,6 %`** |
| **Val-de-Marne (94) — Maisons** | `39 163` | `12,7 %` | `24,4 %` | `18,2 %` | **`14,3 %`** | `12,5 %` | `1,065` | `-0,085` | **`13,2 %`** |
| *Montrouge 92049 — Apparts (Ph. 6)* | `7 604` | `10,7 %` | `17,1 %` | `16,1 %` | **`13,0 %`** | `11,1 %` | `1,043` | `-0,059` | — |
| *TAB Pavillonnaire IDF (Ph. 6)* | `21 497` | `18,0 %`*(ref.)* | *27,4 %* | `23,5 %` | **`16,2 %`** | `10,0 %` | `1,156` | `-0,107` | `29,6 %` |
| *TAB Petite Couronne IDF (Ph. 6)* | `4 742` | `18,0 %`*(ref.)* | *72,1 %* | `66,8 %` | **`63,0 %`** | `23,9 %` | `1,625` | `-0,123` | `99,4 %` |

*(Sur le seul **foncier nu implicite** en collectif, le COD débruité vaut `23,5 %` en 75, `23,2 %` en 92, `22,4 %` en 93 et `24,0 %` en 94.)*

Dans les régressions intra-250 m (SE clusterisées par parcelle), deux résultats contrastés apparaissent :
1. **Paradoxe acoustique haussmannien vs Petite Couronne** : `+10 dB` ($L_{\text{den}}$) pèsent seulement **`-0,23 %`** à Paris (`t=-1,9` ; nul dans Paris 5e à `+0,07 %`, `t=0,1`, où les Quais de Seine à `72 dB` valent `64 167 €/m²` contre `44 238 €/m²` aux Arènes de Lutèce à `50 dB`), mais provoquent une décote franche en Petite Couronne : **`-1,77 %`** (`92`, `t=-6,7`), **`-1,92 %`** (`93`, `t=-4,0`), **`-1,68 %`** (`94`, `t=-3,7`), **`-2,22 %`** à Montrouge (`t=-1,8`) et `-1,04 %` à `-1,27 %` sur maisons.
2. **Régime en U inversé du « vide autour » à 50 m** : Dans l’hyper-densité parisienne, où la courbe par quantiles progresse de `-2,4 %` à `+1,8 %` entre `22 %` et `80–90 %` d’ouverture (Phase 6), `+10 pts` de vide autour rapportent **`+0,53 %`** (`t=8,5`, `+1,85 %` dans Paris 5e) ; dès qu’on bascule en Petite Couronne, la pente devient **négative** (`-0,25 %` en 92, `-0,33 %` en 93, `-0,31 %` en 94 pour le collectif ; `-0,95 %` à Montrouge ; `-0,99 %` pour les maisons du `92` et `-0,69 %` en `93`), le vide à 50 m signalant alors des coupures d’infrastructure ou une moindre densité constructible.

### 4.6 Simulation fiscale LVT sur `5,95 M` de logements & comparaison REI 2025 (Phases 3–4)

Sur `1 536 767` bâtiments-groupes (`5 950 901` logements), le parc résidentiel vaut **`2 275 Md€`**, dont **`1 325 Md€`** de foncier nu (**`58,2 %`**) et `950 Md€` de bâti. Lever `10 Md€/an` requiert une taxe uniforme sur valeur vénale de **`0,44 %`** contre une LVT pure à **`0,75 %`** statique (`0,79 %` post-capitalisation BCE, `0,96 %` en perpétuité `r=3,5 %` ; sensibilité coûts : `1 479 Md€` en scénario bas `1450/2000`, `1 175 Md€` en scénario haut `2000/2800`). Le Tableau 3 résume les transferts par département, déciles Filosofi et face à la TFPB réelle 2025 (REI, `9,31 Md€` sur `1 262` communes, taux LVT résidentiel équivalent `0,70 %`).

| Territoire / Décile | Logements | Foncier nu | Land Share | Transfert LVT vs TF unif. | TFPB 2025 réelle (REI) | Transfert LVT vs TFPB réelle |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Paris (75)** | `1 378 746` | `636 Md€` | `77,7 %` | **`+33,5 %`** (`3 481 €/log`) | `1,84 Md€` (taux `20,5 %`) | **`+142,8 %`** *(biais REI pro)* |
| **Hauts-de-Seine (92)** | `822 078` | `226 Md€` | `65,1 %` | **`+11,7 %`** | `1,28 Md€` (taux `23,9 %`) | `+24,3 %` |
| **Val-de-Marne (94)** | `655 912` | `113 Md€` | `53,5 %` | `-8,1 %` | `1,07 Md€` (taux `37,5 %`) | `-25,4 %` |
| **Yvelines (78)** | `645 897` | `105 Md€` | `46,0 %` | `-21,0 %` | `1,02 Md€` (taux `32,1 %`) | `-27,3 %` |
| **Seine-Saint-Denis (93)** | `724 403` | `79 Md€` | `44,3 %` | **`-23,9 %`** | `1,24 Md€` (taux `40,1 %`) | **`-54,9 %`** *(biais REI pro)* |
| **Val-d’Oise (95) / Essonne (91)** | `1 077 559` | `110 Md€` | `35,4–36,9 %` | `-36,6 %` à `-39,2 %` | `1,85 Md€` (taux `~40 %`) | `-57,1 %` à `-59,1 %` |
| **Seine-et-Marne (77)** | `646 306` | `56 Md€` | `29,8 %` | **`-48,9 %`** | `1,03 Md€` (taux `47,1 %`) | **`-62,0 %`** |
| **Décile D1** *(rev. méd. 19 358 €)* | `1 302 590` | — | `38,6 %` | **`-33,6 %`** (`858 → 569 €`) | — | — |
| **Décile D5** *(rev. méd. 27 527 €)* | `377 056` | — | `47,3 %` | `-18,7 %` (`1 468 → 1 193 €`) | — | — |
| **Décile D10** *(rev. méd. 42 136 €)* | `856 134` | — | `75,4 %` | **`+29,5 %`** (`3 313 → 4 291 €`) | — | — |

---

## 5. Limites méthodologiques, failles d’identification & critiques probables des referees

Un comité de lecture exigeant de *JUE* ou *JPubE* pointera sept faiblesses structurelles :

1. **Non-identifiabilité en zone 100 % bâtie et séparabilité additive (Clapp et al., 2023)** : Sur les appartements, `c_coll = 2 400 €/m²` est un ancrage imposé (`1 200 €/m²` libre) qui fait varier le *Land Share* parisien de `74,0 %` à `81,4 %` (`±12 %` agrégé). Surtout, l’additivité $V = V_L + V_B$ néglige l’irréversibilité du bâti et la valeur d’option de démolition : nos `8 397` *teardowns* Sit@del révèlent que `M3` sous-estime la valeur foncière réelle de `×1,275` en démolition individuelle et `×1,887` chez les promoteurs.
2. **Asymétrie majeure de l’assiette REI 2025** : Le produit TFPB REI (`9,31 Md€`) inclut les locaux professionnels, bureaux et entrepôts (La Défense, QCA Paris, Plaine Saint-Denis/Roissy), alors que notre assiette (`1 325 Md€`) est **strictement résidentielle**. Sans ventilation de la TFPB des ménages, la comparaison interdépartementale (`+142,8 %` Paris vs `-54,9 %` en 93) surestime les transferts apparents.
3. **Hypothèses simplificatrices sur le stock complet (Phase 3)** : L’extrapolation sur `1,54 M` de bâtiments-groupes fixe uniformément `plu_typezone = "U"`, maintient les taux à 2020 tout en appliquant `BT01 = 1,22` (fin 2025), et extrapole $\alpha_{\text{hab}}$ aux immeubles sans DPE. De plus, Filosofi 200 m souffre d’une erreur écologique (confondant locataires HLM, bailleurs et propriétaires occupants) et ne capte ni l’endettement net ni le risque d’illiquidité (*land-rich, cash-poor*).
4. **Vulnérabilité du Spatial RDD aux frontières PLU** : Le saut `×3,54` à `±200 m` est une régression transversale avec contrôle linéaire et effets fixes communaux : il manque les tests de continuité de densité (McCrary), l’équilibre de covariables physiques pré-zonage, l’estimateur polynomial local robuste (CCT), des effets fixes par segment frontalier et la séparation des débordements transfrontaliers (Turner et al., 2014).
5. **Identification monétaire fragile et capitalisation statique** : La régression sur `46` trimestres exploite un épisode macroéconomique unique ; en ventes répétées, l’imputation $\Delta \log V_L$ suppose un *land share* constant à `0,48`. Enfin, transposer une semi-élasticité de crédit conjoncturelle (`-5,0 %` pour `1 %/an` de LVT) à la capitalisation fiscale perpétuelle (`-22,2 %` à `r=3,5 %`) sous-estime l’érosion d’assiette à long terme et ignore l’effet d’offre (densification).
6. **Limites du CAMA pour une assiette légale** : Les TAB de Petite Couronne restent à `63,0 %` de COD débruité (`99,4 %` hors-temps) faute de droits à bâtir PLU numérisés (CES, hauteurs, OAP) pour les `28,2 %` de terrains promoteurs. En collectif, si la valeur *totale* passe les seuils IAAO (`COD débruité 8,5–13,9 %`, `PRB ∈ [-0,041 ; -0,039]`), le COD débruité du **foncier nu implicite** reste à `22,4–24,0 %` (`> 15 %`) et le graphe anisotrope n’apporte qu’un gain marginal minime à Paris par rapport au GBDT micro-spatial (`27,21 % → 27,15 %`). De plus, la mesure $\sigma_{\text{tx}}$ sur reventes courtes ($\le 3$ ans) risque d’être biaisée par les rénovations non déclarées.
7. **Externalités 50 m descriptives et non causales** : Le bruit $L_{\text{den}}$ modélisé en façade (bandes de 5 dB) ignore l’étage et l’orientation sur cour ; la courbe en U inversé du « vide autour » résulte d’une comparaison inter-départementale et d’une inspection par quantiles à Paris sans test quadratique unifié sur les `891k` ventes.

---

## 6. Comment aller plus loin : feuille de route vers la soumission

Six chantiers prioritaires conditionnent l’acceptation dans une revue de premier plan :

1. **Réconcilier la TFPB résidentielle pure et le stock PLU réel *(Priorité JPubE / Économie & Statistique)*** : Extraire des fichiers REI/DGFiP la fraction strictement résidentielle des bases et cotisations communales, et réévaluer les `1,54 M` de bâtiments-groupes avec leurs vrais zonages GPU PLU et des taux d’intérêt 2025 homogènes.
2. **Blinder le Spatial RDD PLU & Tester le tri scolaire aux frontières *(Priorité JUE)*** : Appliquer l’estimateur CCT avec effets fixes de segment frontalier (`500 m`), test de McCrary et covariables topographiques sur le PLU ; puis exploiter les frontières de sectorisation des collèges d’IDF sur le *prix du sol nu `M3`* (à la Fack & Grenet, 2010) pour identifier causalement la capitalisation scolaire.
3. **Chocs monétaires haute fréquence** : Remplacer les régressions trimestrielles agrégées par des projections locales en panel sur surprises monétaires BCE (EA-MPD) interagies avec le *Land Share* local (à la Favara & Imbs, 2015).
4. **Modéliser l’option réelle des *teardowns* et tester l’U inversé du vide** : Estimer un modèle de sélection/redéveloppement (Dye & McMillen, 2007) couplé aux hauteurs max PLU de la Métropole du Grand Paris, et estimer une spline quadratique unifiée `densité × open_space_50m` sur l’ensemble de la zone dense (`75, 92, 93, 94`).
5. **Bouclage en équilibre général stylisé** : Simuler la réponse conjointe de capitalisation fiscale à long terme (Bonnet et al., 2021) et d’offre de logements (Banzhaf & Lavery, 2010), ainsi que le coût budgétaire de dispositifs *circuit-breakers* pour ménages *land-rich, cash-poor* (Dye & England, 2010).
6. **Audit de $\sigma_{\text{tx}}$** : Tester la sensibilité du bruit diracien aux durées de détention (1–2 vs 3–5 vs 5–10 ans) et exclure les parcelles associées à des permis Sit@del entre deux ventes.

---

## 7. Bibliographie complète et vérifiée

- **Ahlfeldt, G. M., Redding, S. J., Sturm, D. M., & Wolf, N. (2015).** The economics of density: Evidence from the Berlin Wall. *Econometrica*, 83(6), 2127–2189.
- **Albouy, D., Ehrlich, G., & Shin, M. (2018).** Metropolitan land values. *The Review of Economics and Statistics*, 100(3), 454–466.
- **Arnott, R. J., & Stiglitz, J. E. (1979).** Aggregate land rents, expenditure on public goods, and optimal city size. *The Quarterly Journal of Economics*, 93(4), 471–500.
- **Banzhaf, H. S., & Lavery, N. (2010).** Can the land tax help curb urban sprawl? Evidence from growth patterns in Pennsylvania. *Journal of Urban Economics*, 67(2), 169–179.
- **Bayer, P., Ferreira, F., & McMillan, R. (2007).** A unified framework for measuring preferences for schools and neighborhoods. *Journal of Political Economy*, 115(4), 588–638.
- **Black, S. E. (1999).** Do better schools matter? Parental valuation of elementary education. *The Quarterly Journal of Economics*, 114(2), 577–599.
- **Boes, S., & Nüesch, S. (2011).** Quasi-experimental evidence on the effect of aircraft noise on apartment rents. *Journal of Urban Economics*, 69(2), 196–204.
- **Bonnet, O., Chapelle, G., Trannoy, A., & Wasmer, É. (2021).** Land is back, it should be taxed, it can be taxed. *European Economic Review*, 134, 103696.
- **Cheshire, P., & Sheppard, S. (2002).** The welfare economics of land use planning. *Journal of Urban Economics*, 52(2), 242–269.
- **Clapp, J. M., Cohen, J. P., & Lindenthal, T. (2023).** Are estimates of rapid growth in urban land values an artifact of the land residual model? *The Journal of Real Estate Finance and Economics*, 66(2), 373–421.
- **Combes, P.-P., Duranton, G., & Gobillon, L. (2019).** The costs of agglomeration: House and land prices in French cities. *The Review of Economic Studies*, 86(4), 1556–1589.
- **Combes, P.-P., Duranton, G., & Gobillon, L. (2021).** The production function for housing: Evidence from France. *Journal of Political Economy*, 129(10), 2766–2816.
- **Davis, M. A., & Heathcote, J. (2007).** The price and quantity of residential land in the United States. *Journal of Monetary Economics*, 54(8), 2595–2620.
- **Davis, M. A., Larson, W. D., Oliner, S. D., & Shui, J. (2021).** The price of residential land for counties, ZIP codes, and census tracts in the United States. *Journal of Monetary Economics*, 118, 413–431.
- **Davis, M. A., & Palumbo, M. G. (2008).** The price of residential land in large U.S. cities. *Journal of Urban Economics*, 63(1), 352–384.
- **Diewert, W. E., de Haan, J., & Hendriks, R. (2015).** Hedonic regressions and the decomposition of a house price index into land and structure components. *Econometric Reviews*, 34(1–2), 106–126.
- **Dye, R. F., & England, R. W. (2010).** *Assessing the theory and practice of land value taxation* (Policy Focus Report PF025). Lincoln Institute of Land Policy.
- **Dye, R. F., & McMillen, D. P. (2007).** Teardowns and land values in the Chicago metropolitan area. *Journal of Urban Economics*, 61(1), 45–63.
- **Epple, D., Gordon, B., & Sieg, H. (2010).** A new approach to estimating the production function for housing. *American Economic Review*, 100(3), 905–924.
- **Fack, G., & Grenet, J. (2010).** When do better schools raise housing prices? Evidence from Paris public and private schools. *Journal of Public Economics*, 94(1–2), 59–77.
- **Favara, G., & Imbs, J. (2015).** Credit supply and the price of housing. *American Economic Review*, 105(3), 958–992.
- **Gibbons, S., Mourato, S., & Resende, G. (2014).** The amenity value of English nature: A hedonic price approach. *Environmental and Resource Economics*, 57(2), 175–196.
- **Glaeser, E. L., & Gyourko, J. (2003).** The impact of building restrictions on housing affordability. *Federal Reserve Bank of New York Economic Policy Review*, 9(2), 21–39.
- **Glaeser, E. L., & Gyourko, J. (2018).** The economic implications of housing supply. *Journal of Economic Perspectives*, 32(1), 3–30.
- **Greenwald, D. L., & Guren, A. (2021 / 2025).** Do credit conditions move house prices? *NBER Working Paper* n° 29391 (2021) ; publié dans *American Economic Review*, 115(10), 3559–3596 (2025).
- **Hilber, C. A. L., & Vermeulen, W. (2016).** The impact of supply constraints on house prices in England. *The Economic Journal*, 126(591), 358–405.
- **Huettner, F., & Sunder, M. (2012).** Axiomatic arguments for decomposing goodness of fit according to Shapley and Owen values. *Electronic Journal of Statistics*, 6, 1239–1250.
- **IAAO — International Association of Assessing Officers (2013).** *Standard on Ratio Studies*. Kansas City, MO: IAAO.
- **Knoll, K., Schularick, M., & Steger, T. (2017).** No price like home: Global house prices, 1870–2012. *American Economic Review*, 107(2), 331–353.
- **Nichols, J. B., Oliner, S. D., & Mulhall, M. R. (2013).** Swings in commercial and residential land prices in the United States. *Journal of Urban Economics*, 73(1), 57–76.
- **Rosenthal, S. S., & Helsley, R. W. (1994).** Redevelopment and the urban land price gradient. *Journal of Urban Economics*, 35(2), 182–200.
- **Shorrocks, A. F. (2013).** Decomposition procedures for distributional analysis: A unified framework based on the Shapley value. *The Journal of Economic Inequality*, 11(1), 99–126.
- **Trannoy, A., & Wasmer, É. (2013).** Comment modérer les prix de l’immobilier ? *Note du Conseil d’analyse économique (CAE)*, n° 2, février 2013.
- **Trannoy, A., & Wasmer, É. (2022).** *Le grand retour de la terre dans les patrimoines : et pourquoi c’est une bonne nouvelle !* Paris : Éditions Odile Jacob (travaux associés LIEPP / Sciences Po).
- **Turner, M. A., Haughwout, A., & van der Klaauw, W. (2014).** Land use regulation and welfare. *Econometrica*, 82(4), 1341–1403.
- **Vurderingsstyrelsen (Agence danoise d’évaluation immobilière).** *Ejendomsvurdering og grundskyld* — Documentation méthodologique du système d’évaluation CAMA danois et réforme de l’imposition foncière (2013–2024).
- **Wilhelmsson, M. (2000).** The impact of traffic noise on the values of single-family houses. *Journal of Environmental Planning and Management*, 43(6), 799–815.

---

### Sources internes du projet auditées
- [phase0_audit_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase0/phase0_audit_report.md)
- [phase1_identification_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase1/phase1_identification_report.md)
- [phase2_joint_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase2/phase2_joint_report.md)
- [phase3_complete_idf_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase3/phase3_complete_idf_report.md)
- [phase4_robustness_and_maps_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase4/phase4_robustness_and_maps_report.md)
- [phase5_land_rent_decomposition_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase5/phase5_land_rent_decomposition_report.md)
- [phase6_cama_graph_paris5_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase6/phase6_cama_graph_paris5_report.md)
- [montrouge_summary.json](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase6/montrouge_summary.json)
- [phase7_metropole_cama_report.md](file:///Users/delville/orca/workspaces/dvf_project/encantado/reports/phase7_metropole/phase7_metropole_cama_report.md)
