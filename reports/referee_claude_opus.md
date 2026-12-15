# Rapport de referee n° 1 — « Séparer la terre de la pierre à l'échelle d'une métropole mondiale : identification du foncier nu, décomposition de la rente urbaine et faisabilité d'une *Land Value Tax* en Île-de-France (2014–2026) » (pré-papier `v2_neon`)

**Referee anonyme n° 1 — rapport destiné aux éditeurs du *Journal of Urban Economics* et du *Journal of Public Economics* (avec avis complémentaire pour *RSUE* et *Économie et Statistique*)**

---

## Résumé du manuscrit

Le manuscrit apparie l'ensemble des mutations DVF franciliennes 2014–2026 S1 au cadastre, à la BDNB, au DPE, au GPU-PLU, à des temps d'accès GTFS, à Sit@del, aux cartes de bruit, à Filosofi, aux IPS de collèges et au REI 2025. Il poursuit quatre objectifs :

1. séparer foncier et bâti au moyen d'un modèle structurel joint maisons + terrains à bâtir (`M3`), avec deux « validations sur-identifiées » ;
2. documenter trois mécanismes de formation de la rente : discontinuité PLU, transmission monétaire et décomposition Shapley « Infrastructures vs Les Gens » ;
3. montrer qu'un CAMA sans variable sociale (GBDT micro-spatial, graphe parcellaire anisotrope et calibration de Huber) satisfait les normes IAAO sur la valeur totale du collectif de la Métropole dense, une fois le COD « débruité » du bruit transactionnel ;
4. simuler l'incidence d'une LVT résidentielle sur un stock de 1 325 Md€ et la confronter à la TFPB 2025.

## Appréciation générale

L'effort de construction de données est considérable et réellement précieux : appariement quasi exhaustif DVF–cadastre (97,6 %), stock de 5,95 M de logements, chaîne entièrement fondée sur des données ouvertes. Le souci d'auditabilité est louable. Les auteurs listent eux-mêmes huit menaces d'identification, ce qui est rare.

Mon évaluation reste néanmoins sévère. J'ai recoupé le texte avec le code (`src/lvt_idf/`). Plusieurs résultats présentés comme des découvertes sont, en tout ou en partie, **mécaniques** : ils découlent de la construction des variables et non des données. C'est le cas de l'amplification monétaire 1,64×, de la confirmation en ventes répétées, de l'élasticité η_FAR et de la corrélation « continuité » 0,920, du R² de 96,6 % du *Land Share* et de la contribution du bloc PLU/FAR dans le Shapley.

Les métriques de faisabilité IAAO reposent par ailleurs sur trois éléments fragiles :

- un σ_tx probablement surestimé, car les « ventes répétées » appariées ne portent pas sur le même bien ;
- une comparaison conceptuellement invalide entre un COD « débruité » et des seuils IAAO calibrés sur des ratios bruts ;
- des protocoles de validation qui fuient : modèle de base ajusté sur l'échantillon de test, troncature sur la variable dépendante, calibration non imbriquée.

Enfin, le document tente de faire tenir au moins deux articles, et plutôt trois, dans un seul texte. Sa forme actuelle (encadré d'audit v1→v2, liens `file://`, tableaux de « stratégie éditoriale ») est celle d'un rapport interne, pas d'un manuscrit.

---

## 1. Décision éditoriale

| Revue | Décision | Justification courte |
| :--- | :--- | :--- |
| ***Journal of Urban Economics*** | **Reject & Resubmit** (rejet de la version actuelle, avec encouragement à soumettre un article recentré) | L'apport proprement urbain (anatomie de la rente, gradients micro-locaux, option de redéveloppement) n'est pas identifié causalement : RDD PLU descriptif, Shapley appliqué à une variable générée par le modèle, contrastes à 50 m sans stratégie d'identification. Les deux « validations sur-identifiées » ne sont pas des tests. L'amplification monétaire est une identité comptable. Un article JUE centré sur les *teardowns* (option de redéveloppement, sélection, PLU numérisé) ou sur un vrai design aux frontières PLU / carte scolaire est envisageable, mais il s'agit d'un autre papier. |
| ***Journal of Public Economics*** | **Reject** | La contribution de finance publique se réduit à une incidence comptable statique, sans modèle de capitalisation ni réponse d'offre. Le contrefactuel (taxe uniforme sur valeur vénale) n'est pas le statu quo (VLC de 1970). La comparaison au REI mélange locaux d'habitation et locaux professionnels. Les déciles reposent sur des revenus de carreau sans distinction propriétaire/locataire. Le volet « faisabilité administrative », qui pourrait être l'originalité JPubE, repose sur des métriques de dispersion dont la validité est compromise (voir §4.7–4.9). |
| ***Regional Science and Urban Economics*** | **Reject & Resubmit** (support le plus naturel du volet CAMA) | Un article méthodologique sur l'évaluation de masse du foncier nu en milieu dense a sa place dans RSUE. Il faut toutefois refaire les validations (CV imbriquée par blocs, σ_tx sur le même lot, pas de troncature), comparer à des références standard (krigeage, GWR, GBDT avec coordonnées) et renoncer à l'argument du graphe anisotrope, que l'ablation des auteurs ne soutient pas. |
| ***Économie et Statistique / Economics and Statistics*** | **Major Revision** | Une version française descriptive (patrimoine foncier résidentiel francilien, gradients de *Land Share*, ordre de grandeur de l'incidence d'une LVT) serait utile au débat public. Trois conditions : réconciliation avec les comptes de patrimoine de l'INSEE, ventilation résidentielle des bases TFPB (Fichiers fonciers / MAJIC), intervalles d'incertitude propagés depuis l'ancrage du coût de construction. |

---

## 2. Audit de la littérature citée

### 2.1 Références vérifiées et correctement citées

Les références bibliographiques sont, dans l'ensemble, matériellement exactes (revue, volume, pages) : Ahlfeldt et al. (2015), Albouy, Ehrlich & Shin (2018), Altavilla et al. (2019), Arnott & Stiglitz (1979), Banzhaf & Lavery (2010), Bayer, Ferreira & McMillan (2007), Black (1999), Boes & Nüesch (2011) (≈ −0,5 %/dB, vérifié), Bonnet et al. (2021), Brueckner (1986), CCT (2014), Clapp, Cohen & Lindenthal (2023) (vérifié : DOI 10.1007/s11146-021-09834-4), Davis & Palumbo (2008), Diewert, de Haan & Hendriks (2015), Dye & McMillen (2007), Epple, Gordon & Sieg (2010), Fack & Grenet (2010), Favara & Imbs (2015), Hilber & Vermeulen (2016), Huettner & Sunder (2012), Jordà (2005), McCrary (2008), Nichols, Oliner & Mulhall (2013), Oates & Schwab (1997), Saiz (2010), Shorrocks (2013), Turner, Haughwout & van der Klaauw (2014).

### 2.2 Références erronées, imprécises ou sur-interprétées

1. **Greenwald & Guren (2025)** : la référence (AER 115(10), 3559–3596) est exacte, mais le chiffre cité (« 32 % à 55 % ») mélange les versions. La version publiée donne **32 % à 53 %**, la version NBER 2021 donnait 34–55 %. Il faut citer la fourchette publiée.
2. **Combes, Duranton & Gobillon (2021)** : l'élasticité du capital « d'environ 0,65–0,80 » mélange la version publiée (**0,65**) et des versions de travail antérieures (≈ 0,80). Par ailleurs, attribuer à ce papier la documentation d'une « colinéarité structurelle capital/foncier » est une **mésinterprétation**. CDG (2021) identifient la fonction de production à partir d'une condition de premier ordre et d'une condition de profit nul ; ils ne traitent pas de la non-identifiabilité d'un *Builder's Model* sur données de transactions.
3. **Combes, Duranton & Gobillon (2019)** : l'élasticité des coûts urbains varie **avec la taille de l'aire urbaine** (≈ 0,03 pour 100 000 habitants, ≈ 0,08 pour une aire de la taille de Paris), et non « selon la distance au centre ». Surtout, ce papier estime déjà des **prix fonciers de terrains à bâtir et leurs gradients pour les villes françaises, Paris compris**. C'est le précurseur direct du présent travail. Il doit être discuté comme tel, ce qui réduit sensiblement la portée des revendications de nouveauté N2 et N5.
4. **Knoll, Schularick & Steger (2017)** : les « ≈ 80 % de la hausse réelle provenant du foncier » concernent la période **post-1950**, pas 1870–2012.
5. **Davis & Heathcote (2007)** : les chiffres « part foncière de 38 % sur 1970–2003 » n'ont pas pu être retrouvés dans les sources accessibles. Les auteurs doivent vérifier la période et le chiffre dans la version publiée au *JME* (le working paper insiste sur une volatilité du foncier environ double, ce point étant correct).
6. **Gloudemans (2011), *Fair & Equitable* 9(8)** : je n'ai pas pu confirmer cette référence. La paternité du PRB doit être sourcée de façon vérifiable : *IAAO Standard on Ratio Studies* (2013), annexes, et Gloudemans & Almy (2011), *Fundamentals of Mass Appraisal*. L'affirmation selon laquelle le PRB « corrige le biais mécanique à la hausse du PRD en présence de bruit de vente » est sur-vendue : McMillen & Singh (2020 ; 2022) montrent que les mesures de régressivité fondées sur une régression restent biaisées vers la régressivité en présence d'erreur de mesure sur le prix de vente.
7. **Seuils IAAO** : le texte écrit « COD ≤ 15 % en résidentiel homogène et ≤ 20 % en hétérogène ou terrains nus ». La norme 2013 (Tableau 1-3) fixe à ma connaissance **5–10 % pour le résidentiel récent/homogène** (qui comprend la copropriété), **5–15 % pour l'ancien/hétérogène**, et des tolérances plus larges pour le foncier nu. Le seuil retenu est donc trop permissif d'un cran. Les auteurs mentionnent une « révision 2025–2026 » : il existe effectivement un *exposure draft* (2025 puis mars 2026) qui remplace intégralement la norme de 2013. Il faut citer précisément la version utilisée et les seuils correspondants.
8. **Vurderingsstyrelsen** : le principe de prudence (abattement de 20 %) et la règle selon laquelle un recours n'aboutit que si l'erreur dépasse ±20 % sont confirmés. En revanche, présenter le cas danois comme validant les marges de sécurité est partial. Le système a été largement critiqué pour sa précision (fiches « træfsikkerhed » du ministère des Impôts), et l'enseignement principal est justement qu'une tolérance individuelle de 20 % était nécessaire. Le manuscrit devrait en tirer une métrique opérationnelle directe : **la part des parcelles avec |ratio − 1| > 20 %**.
9. **Glaeser & Gyourko (2003, 2018)** : leur « taxe de zonage » est un écart **prix − coût marginal de construction** sur le logement. Le saut U vs A/N mesure la **valeur d'une autorisation de bâtir** (conversion agricole → urbain), concept différent. Les références adaptées sont Plantinga, Lubowski & Stavins (2002) et, pour la France, Cavailhès, Hilal & Wavresky (2011).
10. **Bonnet, Bono, Chapelle & Wasmer (2014)** : le document de travail LIEPP n° 25 est d'abord connu sous son titre anglais (*Does housing capital contribute to inequality? A comment on Thomas Piketty's Capital in the 21st Century*). Le titre français proposé doit être vérifié.
11. **« Shapley-Owen »** : avec quatre blocs traités comme joueurs, il s'agit d'une **valeur de Shapley par groupes**. La valeur d'Owen suppose une structure de coalitions avec attribution intra-groupe, absente ici. Il faut aussi citer les limites connues des mesures d'importance relative (Grömping, 2007).

### 2.3 Références incontournables manquantes

**Séparation foncier/bâti et prix du foncier dans les métropoles**

- Bostic, Longhofer & Redfearn (2007, *Real Estate Economics*) et **Bourassa, Hoesli, Scognamiglio & Zhang (2011, *RSUE* 41(2))** sur le *land leverage*. Ce sont exactement l'hypothèse et le test que le manuscrit croit nouveaux en §4.3.4.
- Haughwout, Orr & Bedoll (2008, FRBNY *Current Issues*, foncier de la région de New York) ; Barr, Smith & Kulkarni (2018, *RSUE*, indice foncier de Manhattan 1950–2014) ; Kolbe et al. (carte des valeurs foncières de Berlin par méthodes statistiques) ; Bourassa et al. (2022, *JHE*, « Hedonic, residual and matching methods for residential land valuation »).
- Diewert & Shimizu (Tokyo, *Review of Income and Wealth*) et le *Handbook on Residential Property Price Indices* d'Eurostat (2013) pour les décompositions terrain/structure.
- Albouy & Ehrlich (2018, *JUE*), Kok, Monkkonen & Quigley (2014, *JUE*).

**Fiscalité foncière, LVT, capitalisation**

- **Plummer (2010, *NTJ* 63(1))** : la LVT déplace la charge *hors* du résidentiel individuel vers les autres catégories. C'est essentiel pour un exercice où l'assiette est exclusivement résidentielle.
- England & Zhao (2005, *NTJ*), Bowman & Bell (2008, *NTJ*) sur l'incidence distributive d'un passage à une taxe à deux taux.
- Plassmann & Tideman (2000, *JUE*).
- **Høj, Jørgensen & Schou (2018, *Fiscal Studies* 39(2))** : capitalisation **complète** des variations de *grundskyld* au Danemark. C'est exactement l'élasticité qu'il faut utiliser à la place de la semi-élasticité au taux BCE.
- Yinger et al. (1988), Oates & Fischel (2016, *NTJ*) sur la progressivité de l'impôt foncier.
- Hughes et al. (2020, *Land Use Policy*) sur la mise en œuvre d'une LVT.

**CAMA, équité verticale, évaluation de masse**

- **Avenancio-León & Howard (2022, *QJE* 137(3))** sur l'*assessment gap* ; McMillen & Singh (2020, *JREFE* 60 ; 2022, WP Lincoln) ; Clapp (1990) sur les tests d'inégalité verticale ; Berry (2021) ; McCluskey et al. (2013, *J. Property Research*).
- IAAO *Standard on Mass Appraisal* : méthodes d'**extraction/abstraction** et d'**allocation** du foncier, qui sont précisément celles qu'utilise le manuscrit sans les nommer.
- Pour l'incertitude conforme sous dépendance spatiale : Mao, Martin & Reich (2024, *JASA*). La validité de la prédiction conforme de Mondrian suppose l'échangeabilité, violée ici.
- Pour la validation croisée spatiale : Roberts et al. (2017, *Ecography*).

**Option de redéveloppement et *teardowns***

- Capozza & Helsley (1989/1990) ; Clapp & Salavei (2010, *JUE*) ; Clapp, Bardos & Wong (2012, *RSUE*) ; Munneke (1996, *JUE*).

**Transmission monétaire et logement**

- Jarociński & Karadi (2020, *AEJ: Macro*) pour la décomposition choc d'information / choc de politique monétaire.
- **Aastveit & Anundsen (2022, *AEJ: Macro*)** : effets asymétriques selon l'élasticité locale de l'offre, qui est le bon test d'hétérogénéité.
- Corsetti, Duarte & Mann (2022, *JEEA*) ; Calza, Monacelli & Stracca (2013, *JEEA*) ; Glaeser, Gottlieb & Gyourko (2012) ; Himmelberg, Mayer & Sinai (2005, *JEP*).
- Pour la France, les **contraintes macroprudentielles du HCSF** (35 % de taux d'effort et 25 ans, contraignants depuis janvier 2022) et le **taux d'usure** de 2022–2023 sont des facteurs de confusion de premier ordre, absents du texte.

**Zonage et discontinuités spatiales**

- **Keele & Titiunik (2015, *Political Analysis*)** sur les RDD géographiques ; Dell (2010) pour les effets fixes de segment ; Ihlanfeldt (2007, *JUE*) ; Severen & Plantinga (2018, *JUE*) ; Plantinga, Lubowski & Stavins (2002, *JUE*) pour la valeur d'option de conversion des terres agricoles.
- Pour la France : **Chapelle, Eyméoud & Wolf (2023, WP THEMA 2023-08)**, élasticité moyenne de l'offre ≈ 0,5 et rôle de la régulation locale, instrumentée par la protection des monuments historiques. C'est directement pertinent pour le coefficient ABF (+10,2 %) et pour l'équilibre général de la LVT.
- Bono & Trannoy (2019, *Économie et Statistique*) sur le prix des terrains à bâtir.

**Tri scolaire**

- Gibbons, Machin & Silva (2013, *JUE*) sur les discontinuités de secteur ; Black & Machin (2011, *Handbook of the Economics of Education*) ; Rocher (2016, *Éducation & formations* n° 90) pour la construction de l'IPS. L'IPS mesure la **composition sociale** des élèves, pas la qualité scolaire, ce qui change radicalement l'interprétation de « Les Gens ».

**Transports et Grand Paris Express**

- Gibbons & Machin (2005, *JUE*) et la littérature sur l'anticipation du GPE. Appliquer des temps GTFS 2025 à des ventes 2014–2026 pendant les annonces et ouvertures du GPE (prolongement de la ligne 14 en 2024) pose un problème de calendrier évident.

**Contexte institutionnel français absent**

- **Révision des valeurs locatives des locaux d'habitation (RVLLH)** : d'après la DGFiP, son intégration dans les bases est désormais reportée au **1er janvier 2031** par la loi de finances pour 2026, et un retour à 2028 est discuté.
- Suppression de la taxe d'habitation sur les résidences principales.
- Exonérations de TFPB du logement social.
- Révision des valeurs locatives des locaux professionnels (2017).
- Existence de **Fichiers fonciers / DV3F (Cerema)** et de MAJIC, qui résoudraient plusieurs problèmes du papier (ventilation habitation/professionnel, identification du lot de copropriété).

---

## 3. Nouveauté et contribution scientifique

### 3.1 Résultats nouveaux, potentiellement solides et publiables

1. **L'infrastructure de données** : appariement DVF–cadastre–BDNB–Sit@del à l'échelle d'une région de 12 M d'habitants, en données ouvertes. Elle a une valeur de bien public (article de données ou annexe de réplication).
2. **La validation par *teardowns* Sit@del**, à condition d'être retravaillée (§4.5). C'est l'idée la plus originale du manuscrit : utiliser les ventes de maisons ensuite démolies comme mesure observée, au moins partiellement, de la valeur du sol, et comparer démolitions individuelles et opérations de promoteurs. Bien identifiée (sélection, calendrier, valeur résiduelle du bâti), elle pourrait fonder un article JUE sur la valeur d'option de densification en Petite Couronne.
3. **Le diagnostic segmentaire de faisabilité** : sur les TAB individuels confirmés par Sit@del, COD de 17,5 % en CV 1 km, contre un échec complet sur les TAB de Petite Couronne dominés par les promoteurs. C'est une contribution utile au débat public : elle situe l'information manquante dans les droits à bâtir chiffrés. Attention toutefois : la sélection s'appuie sur une information *ex post* (le permis obtenu après la vente), qui n'est pas disponible pour évaluer une parcelle non vendue.
4. **Les ordres de grandeur du patrimoine foncier résidentiel francilien et de son gradient**, si les incertitudes sont propagées correctement. Ce résultat est utile pour *Économie et Statistique*.

### 3.2 Résultats surestimés, mécaniques ou déjà connus

| Résultat revendiqué | Diagnostic | Élément probant |
| :--- | :--- | :--- |
| **Amplification monétaire 1,64×** (−5,15 % vs −3,13 %) | **Mécanique.** Dans `M3`, les effets fixes trimestriels n'entrent que dans la composante foncière, et le bâti suit BT01. Dès lors, Δlog V_L ≈ (Δlog P − (1−s̄)·Δlog BT01)/s̄. Avec BT01 quasi inerte, le ratio vaut ≈ 1/s̄ : 1,64 correspond à s̄_L ≈ 0,6–0,65. C'est le *land leverage* de Bostic et al. (2007) et Bourassa et al. (2011), obtenu par construction et non testé. De plus, l'indice « maisons » auquel on compare est une **médiane brute du prix au m²**, non hédonique (`ecb_transmission.py:72-73`), alors que l'indice foncier vient d'effets fixes du modèle. | Calcul direct |
| **Confirmation en ventes répétées** (−7,36 % vs −3,17 %) | **Identité arithmétique.** Le code impose Δ₄ V_L = (Δ₄ RS − 0,52·Δ₄ BT01)/0,48 (`phase4_robustness.py:123-130`). On obtient (−3,17 − 0,52 × 0,69)/0,48 = **−7,35**. Ce n'est en rien une confirmation « hors biais de composition » : seul le −3,17 % de l'indice de ventes répétées est un résultat. Par ailleurs, la corrélation de 0,614 entre cet indice foncier imputé et l'indice foncier `M3` est un signal d'alerte, pas de robustesse. | Code |
| **Continuité maisons ↔ appartements, r = 0,920, η̂_FAR = 0,86** | **Non-test.** η est estimé par MCO sur les mêmes 2 065 mailles, puis utilisé pour ajuster p_sol,appart avant de recalculer la corrélation (`phase3_apartments.py:380-393`) : 0,920 est un ajustement intra-échantillon. Le « FAR » est la **densité bâtie effective** (surface bâtie / terrain), pas la densité réglementaire. Et comme p_sol,appart = charge foncière × FAR_eff par construction, η ≈ 1 atténué est attendu mécaniquement. Enfin, la continuité **échoue en niveau** : ratios ajustés de 0,48 (GC), 0,81 (PC) et **4,01 (Paris)**, soit un écart de 1 à 8 que la corrélation masque. | Code et tableau du §4.3.1 |
| **Prédictibilité du *Land Share* collectif (R² = 96,6 %)** | **Largement mécanique.** La cible est la part foncière *issue du modèle de stock* (`phase4_maps_and_landshare.py:53`), soit s_L = 1 − c·BT01·e^{Xβ}/p̂, où p̂ dépend d'un champ spatial lisse. Prédire par (x, y) une fonction de (x, y) produite par le même modèle ne révèle aucun fait stylisé sur le monde. | Code |
| **Shapley : 83,2 % de variance partagée ; PLU/FAR = 25–54 %** | La variable dépendante n'est pas un prix observé mais la **médiane par carreau du foncier prédit par le modèle** (`phase5_experiments.py:141-159`), avec p_sol = V_foncier / surface cadastrale (`phase3_lvt_simulation.py:284`), donc proportionnelle à la densité bâtie. Le bloc B2 (FAR p90 local) l'explique en partie par construction. La part partagée est gonflée par le lissage spatial de la variable générée. Seule la ligne « TAB purs » (prix observés) est interprétable. | Code |
| **« Les Gens » premier déterminant intra-Paris (31,4 %)** | Non significatif : 31,4 % contre 30,4 % (environnement) et 29,5 % (transports) sur 1 207 carreaux, **sans intervalle de confiance**. L'IPS est une mesure de composition sociale ; son effet capte le tri résidentiel (Bayer et al., 2007). La bascule de signe du revenu Filosofi sous effets fixes commune ressemble à un *bad control* ou à de la colinéarité. | Tableau 2 |
| **Paradoxe d'ablation (N1)** | Intéressant mais **sur-interprété**. Une seule famille de modèles (`M2`) et une seule tâche de transfert, des TAB à COD > 43 % dans tous les cas, et une explication alternative non discutée : le **déplacement de covariables** (TAB en périphérie de lotissements, carreaux Filosofi peu peuplés donc imputés ou secrétisés). Le principe normatif « zéro variable sociale » est déjà la pratique (juridique) des administrations d'évaluation. Surtout, **la valeur de marché du sol capitalise le tri** : sous une LVT, l'assiette *doit* inclure cette capitalisation. Exclure les covariables sociales est une contrainte de légitimité, pas une condition de justesse statistique ; le texte confond les deux. | Tableau 1 |
| **RDD PLU ×3,54** | Ordre de grandeur connu (valeur d'une autorisation de bâtir). Le saut **augmente avec la bande** (×3,54 → ×4,08 → ×4,83), signe d'une mauvaise spécification de la tendance ou d'une composition différente, et non d'une discontinuité stable. | §4.3.3 |
| **Paradoxe acoustique haussmannien et inversion du « vide autour »** | Explications alternatives plus simples non discutées (§4.8). Le « laboratoire » Paris 5e / Montrouge relève de l'anecdote : t = 0,11 et t = −1,79, rues sélectionnées *ex post* (la rue Monge à 72 dB vaut plus que les Arènes à 50 dB). | Tableau 4, rapport Phase 6 |
| **Graphe Parcellaire Anisotrope** | L'ablation des auteurs montre que **l'anisotrope fait légèrement moins bien que l'isotrope** à Paris et dans le 5e, dans les quatre colonnes (27,15 % contre 27,07 % ; 29,84 % contre 29,81 %). En Phase 7, la barrière PLU est **désactivée** (`alpha_plu = 0.0`, `phase7_metropole_cama.py:192`), contrairement au texte. Il s'agit d'un lissage laplacien (GMRF/krigeage) standard. | Rapport Phase 6, code |

### 3.3 Un ou deux articles ?

Le pré-papier tente de faire **au moins trois articles**. La scission proposée (JUE / JPubE) est insuffisante, car la frontière passe au mauvais endroit : le « manuscrit JUE » contient encore la transmission monétaire, le Shapley, le RDD, les *teardowns*, les externalités à 50 m et la double validation. Je recommande :

- **Article A (RSUE ou *Journal of Housing Economics*)** : évaluation de masse du foncier nu en milieu dense à partir de données ouvertes, avec métriques IAAO corrigées, CV imbriquée par blocs, frontière de faisabilité par segment, incertitude conforme spatialement valide. Pas de mécanismes causaux.
- **Article B (JUE)** : *teardowns* et valeur d'option de densification en Petite Couronne. Sélection, calendrier, règles PLU numérisées de la MGP, hétérogénéité promoteur vs particulier. C'est là que réside la vraie question d'économie urbaine.
- **Article C (*Économie et Statistique*, puis éventuellement JPubE avec un modèle)** : patrimoine foncier résidentiel et incidence d'une LVT, avec Fichiers fonciers, VLC réelles, capitalisation à la Høj et al. (2018) et distinction propriétaires/locataires.

La transmission monétaire doit être **abandonnée** sous sa forme actuelle ou refaite entièrement (§4.4). Le Shapley doit être réservé aux prix observés ou supprimé.

---

## 4. Critique méthodologique, économétrique et de cohérence interne

### 4.1 Le modèle joint `M3`

1. **Estimand non défini.** Le texte glisse entre trois objets distincts : (a) la valeur résiduelle du sol sous les améliorations existantes (P − B) ; (b) la valeur du terrain « nu et libre » à son meilleur usage sous le PLU en vigueur (ce que mesurent les TAB) ; (c) la valeur d'assiette d'une LVT de type *grundværdi*. Clapp, Cohen & Lindenthal (2023) montrent précisément que (a) et (b) divergent quand le bâti est irréversible. Le papier doit choisir l'estimand de l'assiette fiscale et justifier chaque validation par rapport à lui.
2. **Pooling maisons–TAB.** Le pooling suppose que le champ Φ_land est commun aux deux segments, à γ et δ_TAB près. Or les γ diffèrent sensiblement (γ_H ≈ 0,29–0,30 contre γ_T ≈ 0,36–0,44), et les TAB sont des lots viabilisés de lotissements, un produit différent du sol sous une maison existante. La « prime de viabilisation » δ_TAB = +1,1 % est implausiblement faible et suggère qu'elle est absorbée ailleurs.
3. **IPW spatiale.** Le modèle de propension (variables, support, poids extrêmes, tronquage) n'est pas décrit. `M3_joint_ipw` reste hors bande sur le PRB (−0,090) et le PRD (1,375) : aucune version de `M3` n'est conforme IAAO sur les TAB.
4. **DPE.** La couverture est de 37 %, et la base ADEME des DPE n'est exhaustive que depuis la réforme de juillet 2021. La disponibilité du DPE est donc **corrélée au temps**, donc au cycle de taux. Il faut documenter le traitement des valeurs manquantes et la stabilité temporelle. Le texte ne précise pas si les décotes DPE (−26,5 % en classe G) portent sur la composante bâtie ou sur le prix total.
5. **Inférence.** Aucune erreur-type n'est rapportée pour c₂₀₂₀, γ ou les quantités dérivées (masse foncière, transferts), alors qu'elles sont toutes générées par un modèle non linéaire en deux étapes.

### 4.2 L'ancrage à 2 400 €/m² en collectif

- L'estimation libre **bute sur la borne inférieure** de 1 200 €/m² (`phase3_apartments.py:226`), ajustée sur un sous-échantillon de 180 000 lignes avec `maxiter=160` (`phase3_experiments.py:353`). Il faut exclure une non-convergence avant d'invoquer la non-identification.
- Si c'est bien une non-identification, **tout le niveau parisien est conventionnel**. Paris représente 48 % de la masse foncière (635,8 / 1 324,8 Md€) et porte l'essentiel du transfert LVT (+33,5 %). Le résultat central de l'article C repose donc sur un paramètre non identifié. Les 57 TAB parisiens (bandes conformes ×4,6 à ×6,7) n'apportent aucune discipline.
- **BT01 est un indice de coût des intrants du bâtiment.** Il ne mesure ni le prix de construction neuve (l'ICC serait plus pertinent) ni, surtout, la valeur de remplacement *dépréciée* d'un immeuble de 1880. Un coût uniforme sur toute l'IDF est contestable : les coûts de construction parisiens (contraintes de chantier, ABF) sont supérieurs, ce qui biaise vers le haut le gradient de *Land Share* Paris–banlieue.
- L'envolée de BT01 en 2021–2023 (inflation des matériaux) *réduit mécaniquement* le résidu foncier au moment même du resserrement monétaire. Cet effet doit être isolé.
- Les scénarios de sensibilité (1 175–1 479 Md€) ne constituent pas un intervalle de confiance. Il faut une justification externe de l'ancrage (coûts de réhabilitation lourde, coûts de démolition-reconstruction observés dans Sit@del, comptes de patrimoine INSEE) et une propagation de l'incertitude jusqu'aux transferts.

### 4.3 Le RDD PLU

Le design actuel est une régression transversale avec effets fixes commune, pente linéaire de part et d'autre de la frontière et log(surface). Les faiblesses sont les suivantes :

- (i) le saut croît avec la bande, ce qui est incompatible avec une discontinuité bien spécifiée ;
- (ii) la frontière U / A-N n'est pas exogène : elle est tracée autour de l'urbanisation existante ;
- (iii) les terrains A/N proches de la frontière portent une **option de reclassement** (Plantinga et al., 2002), ce qui rend le contrefactuel non stationnaire en distance ;
- (iv) la composition diffère fortement : en zone A/N, les ventes DVF à 13 €/m² sont des jardins, des terrains de loisirs ou des parcelles d'agrément achetées par des riverains, pas des terres agricoles (≈ 1 €/m² en IDF) ;
- (v) le traitement des zones AU n'est pas indiqué.

Le résultat doit être présenté comme **la valeur d'une autorisation de bâtir**, pas comme une « taxe de zonage » à la Glaeser–Gyourko. Exigences : estimateur CCT, effets fixes de segment frontalier, test de McCrary, équilibre des covariables (pente, altitude, distance au bâti existant, inondabilité), *donut*, exclusion des AU, et Keele & Titiunik (2015) pour la géométrie bidimensionnelle.

### 4.4 La transmission BCE

1. **Mécanique** (voir §3.2) : le ratio 1,64× est une conséquence de la spécification `M3`, pas une mesure.
2. **Inférence** : 42 observations en Δ₄ chevauchantes (≈ 10 observations indépendantes), HAC à 4 retards, un seul cycle, et un retard de 4 mois choisi sans justification. La sensibilité aux retards (0 à 12 mois) doit être montrée.
3. **Facteurs de confusion** : choc d'inflation, normes HCSF contraignantes depuis janvier 2022, taux d'usure (rationnement du crédit en 2022–2023), sortie de la période Covid. Le taux MIR est endogène à la demande de crédit.
4. **Ce qu'il faudrait** : un panel local (communes ou mailles) avec projections locales et surprises EA-MPD décomposées à la Jarociński–Karadi, interagies avec le *Land Share* local **et** avec l'élasticité locale de l'offre (Aastveit & Anundsen, 2022 ; Chapelle et al., 2023). C'est le seul test qui distingue le *land leverage* d'une identité comptable. Il faut aussi comparer un indice hédonique ou de ventes répétées des maisons, et non une médiane brute.

### 4.5 Les *teardowns* Sit@del

1. **Fenêtre temporelle** : de −180 à +1 460 jours autour de la vente (`enrich_phase5.py:983`). Une partie des ventes intervient **après** l'obtention du permis : le prix inclut alors l'autorisation, c'est-à-dire la valeur de densification cristallisée.
2. **Définition** : une démolition partielle (surface démolie ≥ 20 m², ou toute emprise au sol supprimée) suffit à classer la vente en *teardown*. Des extensions et des démolitions d'annexes sont donc incluses : le prix contient encore la valeur du bâti conservé.
3. **Corrélation en niveau** : r = 0,814 sur l'ensemble de l'IDF est dominé par la variance inter-territoriale (de 50 à plus de 2 000 €/m²). N'importe quel prédicteur purement géographique (médiane communale du prix des maisons par m² de terrain, par exemple) atteindrait probablement un ordre de grandeur comparable. **Il faut un étalon naïf** et des corrélations intra-commune.
4. **Interprétation du ratio** : le ratio de 1,275 sur les démolitions *individuelles*, où il n'y a pas de densification, indique d'abord que `M3` **sous-estime le niveau du sol** d'environ 20–25 % sur ce segment, net des coûts de démolition. Cela contredit l'usage de `M3` en niveau pour la masse de 1 325 Md€. Le texte retourne cette évidence en « prime d'option » : cette lecture n'est pas justifiée.
5. **Sélection** : les maisons démolies ont, par construction, le bâti de plus faible valeur relative. Il faut un modèle de sélection (Dye & McMillen, 2007 ; Clapp & Salavei, 2010).

### 4.6 La décomposition de Shapley « Les Gens » vs Transports

Outre la variable dépendante générée (§3.2), plusieurs problèmes se posent :

- (i) aucune incertitude n'est rapportée : il faut un *bootstrap* par blocs spatiaux pour toutes les parts ;
- (ii) les parts dépendent de la composition arbitraire des blocs (l'ABF est-il un bloc « PLU » ou « Environnement » ?) et de la forme fonctionnelle ;
- (iii) les variables sont temporellement incohérentes (GTFS 2025, IPS de quelques années récentes, Filosofi d'une année donnée, prix 2014–2026) ;
- (iv) l'interprétation « Nuance la vision ricardienne » est hors de portée d'une décomposition de variance prédictive.

Pour rester dans le papier, la décomposition doit porter uniquement sur des **prix observés** (TAB, ou ventes de maisons avec contrôles du bâti) et être présentée comme descriptive. Le coefficient IPS en effets fixes commune (+4,41 % pour 10 points) n'a pas d'interprétation causale. Il faut un design de frontière de secteur scolaire sur prix observés (Black, 1999 ; Fack & Grenet, 2010 ; Gibbons et al., 2013).

### 4.7 Le Graphe Parcellaire Anisotrope

- Les hyperparamètres (barrières α, échelles de longueur, λ, γ, écrêtage des résidus à ±1) sont **fixés à la main**, ne sont pas estimés et diffèrent entre les phases 6 et 7. Ce n'est pas un modèle mais un lissage *ad hoc*, et un referee y verra des degrés de liberté du chercheur.
- Le vocabulaire « calcul analogique » et « réseau résistif » n'apporte rien. Le système (D + λL + γI)f = D·r̄ est un GMRF / krigeage intrinsèque standard.
- Les gains revendiqués sur les TAB (39,3 % → 37,2 %) comparent graphe et absence de graphe, **pas anisotrope et isotrope**. Sur les TAB de lotissement, la Parcel-CV est trop permissive : des lots voisins vendus le même jour par le même lotisseur à des prix quasi identiques fuient à travers le graphe. Il faut une CV par bloc ou par opération de lotissement.
- Étalons requis : GBDT avec coordonnées et caractéristiques kNN, krigeage des résidus, GWR, processus gaussien. Si l'anisotropie n'apporte rien (ce que montrent les auteurs), il faut le dire dans le résumé et retirer le graphe des contributions.

### 4.8 Le COD débruité et σ_tx

C'est le point le plus problématique pour la thèse de faisabilité.

1. **σ_tx n'est pas mesuré sur le même bien.** `estimate_repeat_sales_sigma_tx` (`phase6_graph_cama.py:312-341`) apparie des **ventes consécutives sur la même parcelle** dont la surface diffère de moins de 5 %. À Paris, une parcelle correspond à un immeuble de dizaines de lots de tailles proches. Les « paires » comparent donc très souvent **deux appartements différents** (étage, orientation sur rue ou sur cour, état), et non le même lot. σ_tx incorpore ainsi une hétérogénéité intra-immeuble qu'un CAMA *devrait* capturer, ou qui fait partie de l'erreur fondamentale. Le texte (« même parcelle et même surface exacte ») ne décrit pas fidèlement le code. DVF contient les **numéros de lot de copropriété** : il faut apparier sur parcelle + lot. La tendance retirée est la médiane trimestrielle régionale, et non une tendance locale.
2. **Le qualificatif « conservateur » est infondé.** L'argument (σ_obs tronqué > σ_obs MAD) ne porte que sur le dénominateur. Si σ_tx est surestimé (point 1, ou rénovations non déclarées entre deux ventes), le débruitage est **excessif**. Le TAB illustre l'arbitraire : σ_tx observé de 31,8 % sur 498 paires (reventes probablement après division ou viabilisation), remplacé par un « plancher » de 18 % choisi sans justification. Le COD fondamental normal qui en résulte vaut **0,0 %** sur les TAB pavillonnaires et de Grande Couronne, ce qui est absurde.
3. **Comparer un COD débruité aux seuils IAAO est conceptuellement invalide.** Les seuils IAAO sont définis et calibrés sur des ratios **bruts** : leur borne supérieure intègre déjà le bruit des prix de vente. Retrancher ce bruit puis comparer au même seuil compte deux fois la tolérance. Sur les métriques brutes, **aucun segment de la Métropole dense ne respecte simultanément COD et PRD** : COD brut de 13,1 % à 18,6 % en collectif (au-dessus de 10 % pour le résidentiel homogène), PRD de 1,031 à 1,085 dans tous les segments, donc **hors de [0,98 ; 1,03] partout**. Le résumé doit le dire.
4. **σ_tx foncier = σ_tx total / s_L** (`phase7_metropole_cama.py:270`). Cela revient à supposer le bâti déterministe. Les métriques « foncier nu implicite » sont alors une transformation des métriques de valeur totale, et non une évidence indépendante. La « vérité terrain » foncière (P − B̂) est elle-même produite par le modèle.
5. **L'unité d'évaluation est mal choisie.** Une LVT taxe la *parcelle*, pas le lot de copropriété. Une étude de ratios sur des ventes d'appartements mêle bruit propre au lot (étage, vue) et valeur foncière de la parcelle.

### 4.9 Le PRB IAAO et les protocoles de validation

1. **Calibration non imbriquée.** Le calibrateur de Huber du pli *k* est ajusté sur les prédictions hors-pli des lignes d'entraînement, lesquelles proviennent de modèles **entraînés avec le pli *k*** (`phase7_metropole_cama.py:221-234`). Il faut une CV imbriquée.
2. **Le PRB proche de −0,04 est fabriqué.** La calibration est conçue pour neutraliser la compression verticale. L'uniformité suspecte du PRB entre départements (−0,039 / −0,040 / −0,040 / −0,041) le confirme. Par ailleurs, la « compression de retransformation de Jensen » porte sur le niveau, pas sur la pente : la justification est confuse.
3. **Fuite du modèle de base.** `m_appts` (champ RBF et effets fixes trimestriels) est ajusté sur **tous** les appartements, toutes années confondues (`phase3_experiments.py:350`), puis sert de base `cf` dans la Parcel-CV et dans le test « hors-temps 2024–2026 » de la phase 7 (`phase7_metropole_cama.py:124-126`). Les effets fixes des trimestres 2024–2026 sont donc estimés sur les ventes de test. Le symptôme est visible : **le COD hors-temps est systématiquement *meilleur* que le COD en CV** (93 : 6,7 % contre 8,5 % ; 94 : 7,8 % contre 9,8 % ; 92 : 9,9 % contre 11,6 % ; Paris 2024–2026 en phase 6 : 12,9 % contre 13,3 %), ce qui est l'inverse de ce qu'on attend d'un vrai test hors-temps. La colonne « COD lisse (Base) » est intra-échantillon.
4. **Troncature sur la variable dépendante.** La phase 7 exclut les ventes dont le foncier implicite est inférieur à 500 €/m² (`phase7_metropole_cama.py:130`) et tronque le prix à [1 500 ; 45 000] €/m² (`:757`). Cela contredit l'affirmation « sans aucune troncature sur le prix au m² » de la phase 0. Ce filtre retire mécaniquement la queue basse (surtout en Seine-Saint-Denis, où le *Land Share* est faible), réduit COD et PRB, et biaise les régressions à 50 m. L'écart entre « ~920 000 » et 890 988 ventes n'est **pas un arrondi**, contrairement à ce qu'affirme l'encadré d'audit (point 4).
5. **Reproductibilité.** Les plis sont définis par `hash(str(p)) % 5` (`phase7_metropole_cama.py:62`). Le hachage des chaînes en Python est aléatoire d'un processus à l'autre si `PYTHONHASHSEED` n'est pas fixé : les plis ne sont pas reproductibles.
6. **Mondrian.** Une couverture marginale « exactement 80,0 % / 90,0 % » est garantie par construction en conformal *split* sous échangeabilité. Ce n'est pas un résultat. Ce qui compte, c'est la couverture **conditionnelle** par segment et sa validité sous dépendance spatiale.

### 4.10 Les externalités à 50 m (bruit et « vide autour »)

- **Erreur de mesure différentielle.** La carte L_den est une valeur de façade attribuée à la parcelle. Les appartements sur cour d'un îlot haussmannien profond reçoivent la valeur de la rue. Cette erreur, plus forte à Paris (parcelles profondes, nombreux lots sur cour) qu'en Petite Couronne, **atténue mécaniquement** le coefficient parisien. C'est une explication plus parcimonieuse que le « paradoxe acoustique ».
- **Variable omise.** Grands boulevards et quais sont aussi des adresses prestigieuses (largeur, lumière, vues, étages élevés).
- **Hétérogénéité de construction.** Le « vide autour » mesure des parcs, la Seine et des boulevards à Paris, mais des emprises routières ou ferroviaires, des parkings et des espaces de grands ensembles en banlieue. L'« inversion de signe » reflète une différence de construit, pas un gradient non stationnaire.
- **Inférence.** Le *clustering* par parcelle est insuffisant quand la variable d'intérêt varie au niveau du tronçon de rue : il faut des erreurs de type Conley ou un *clustering* par tronçon ou IRIS. Un t de 8,5 est surévalué.
- La variable dépendante (log du foncier implicite tronqué) amplifie l'effet sur le prix par 1/s_L, et le filtre ≥ 500 €/m² induit une sélection.

### 4.11 La simulation LVT et la comparaison au REI 2025

1. **Contrefactuel** : une taxe uniforme sur la valeur vénale n'est pas le statu quo. La comparaison pertinente est la LVT face à la TFPB **assise sur les VLC de 1970**, connue au niveau du local grâce aux Fichiers fonciers / MAJIC. C'est faisable et cela rendrait l'exercice publiable.
2. **Biais REI** : l'affirmation selon laquelle l'inclusion des locaux professionnels « surestime mécaniquement » les transferts est **inexacte dans le cas général**. Si l'on lève sur le seul résidentiel le produit total (9,31 Md€, professionnel compris), *tous* les résidentiels sont surtaxés d'un facteur 9,31 / TFPB_habitation. Le biais par département dépend de la part professionnelle locale (QCA, La Défense, Plaine Commune, Roissy) et **son signe est ambigu**. Par ailleurs, le revenu cible de 10 Md€ ne correspond pas au produit observé de 9,31 Md€. Plummer (2010) montre que le passage à une LVT déplace précisément la charge vers les catégories non résidentielles : une LVT résidentielle seule n'est pas une LVT.
3. **Capitalisation** : utiliser une semi-élasticité conjoncturelle au taux hypothécaire (−5 % pour 1 point, horizon de 4 mois) comme élasticité de capitalisation d'un impôt permanent est injustifiable. Høj et al. (2018) trouvent une capitalisation complète au Danemark : la borne pertinente est la perpétuité (0,96 %). Sous capitalisation complète, l'incidence tombe sur les **propriétaires au moment de l'annonce**. Une analyse par décile de revenu des *occupants* est alors le mauvais cadre.
4. **Déciles** : les effectifs ne sont pas égaux (D1 = 1,30 M logements, D5 = 0,38 M), ce ne sont donc pas des déciles de logements ni de ménages. Le revenu affecté est celui du carreau de 200 m (erreur écologique), sans distinction propriétaire/locataire ni HLM. Or le logement social est massif en Seine-Saint-Denis et souvent exonéré de TFPB. La TFPB est acquittée par les propriétaires depuis la suppression de la TH ; l'incidence sur les locataires passe par les loyers.
5. **Extrapolation au stock** : zonage fixé à « U », taux 2020 et BT01 de fin 2025, α_hab constant. Il faut réconcilier les 5,95 M de logements avec le RP de l'INSEE et les 1 325 Md€ avec les comptes de patrimoine (terrains bâtis).
6. Aucune réponse d'offre, aucune réallocation et aucun problème de liquidité (*land-rich, cash-poor*) ne sont modélisés. Pour JPubE, c'est rédhibitoire.

---

## 5. Points flous ou incompréhensibles pour un lecteur externe

1. Le **« bruit transactionnel diracien »** : le terme est inconnu de la littérature. Parle-t-on de bruit idiosyncratique de négociation, d'un bruit i.i.d., d'une distribution concentrée ? Il faut le remplacer par une définition statistique explicite.
2. **Unités de prix foncier** : €/m² habitable (« charge foncière ») ou €/m² de terrain (« sol »). Les deux coexistent (21 642 €/m², 20 807 €/m², 64 167 €/m² sol) sans que la conversion par le FAR effectif soit expliquée. Le terme « charge foncière » a un sens précis en promotion immobilière (prix du terrain par m² de surface de plancher constructible), qui diffère de l'usage ici.
3. Le statut de **« Ratio »** : prédit / observé, ou l'inverse ? La médiane de 0,767 signifie-t-elle une sous-évaluation ?
4. **Les protocoles de validation changent d'un résultat à l'autre** (CV 5 km, CV 1 km, CV « réaliste », Parcel-CV, hors-temps, CV aléatoire) et ne sont jamais présentés ensemble. Les chiffres phares (17,5 %, 16,2 %, 13,9 %) proviennent de protocoles différents. Un tableau unique « segment × protocole » est indispensable.
5. Ce que mesurent les **« bandes multiplicatives ×1,58 / ×2,16 »** : largeur totale, demi-largeur, ratio borne haute / borne basse ?
6. La formule de `M3` : où entrent les effets fixes trimestriels ? Pourquoi le bâti suit-il BT01 sans dépréciation explicite ? Comment les TAB sont-ils prédits lorsque des variables de bâti (DPE, âge) sont dans le modèle ?
7. La définition de **« TAB pavillonnaire »**, de « TAB individuels confirmés Sit@del » et de « promoteurs (≥ 4 logements) », ainsi que leurs recouvrements (13 910 contre 14 685 contre 21 497).
8. **Shapley** : l'expression « 83,2 % des 83,6 % » est incompréhensible au premier abord ; il faut distinguer la part de R² et les points de R². Quelles variables composent chaque bloc ? Quelle est la variable dépendante (prix observé ou foncier prédit) ?
9. Les **déciles** : de quoi (carreaux, logements, ménages) ? Pourquoi D1 contient-il 1,3 M de logements ?
10. Le **COD fondamental normal** : pourquoi utiliser √(2/π)·σ (moyenne de |X| pour une gaussienne) et le comparer à un COD défini autour de la médiane ? Pourquoi les deux métriques divergent-elles autant (63,0 % contre 24,8 % sur les TAB de Petite Couronne) ?
11. La **calibration de Huber** : sur quel échantillon, avec quelle contrainte de pente (le code impose [0,85 ; 1,25]), et pourquoi est-elle présentée comme correctrice de Jensen ?
12. Le **graphe** : quels nœuds (parcelles non vendues incluses ?), quel poids temporel, quels hyperparamètres, et pourquoi diffèrent-ils entre les phases 6 et 7 ? Pourquoi la barrière PLU est-elle décrite mais désactivée ?
13. Le choix du **retard de 4 mois** et du taux MIR contre le DFR. Que signifie « taux neutralisé 2020 » dans l'assiette ?
14. La **ventilation des 8 397 teardowns** entre permis de démolir et permis de construire avec démolition, et la part des ventes postérieures au permis.
15. L'**IPS** : quelle année, collège public de secteur ou plus proche, quel traitement du privé (crucial à Paris, cf. Fack & Grenet) ?
16. Plus généralement, l'**encadré d'audit v1→v2**, les tableaux de « stratégie éditoriale » et les liens `file://` n'ont pas leur place dans un manuscrit. Le lecteur ne sait pas ce qui relève de l'article et ce qui relève du carnet de laboratoire.

---

## 6. Demandes de corrections hiérarchisées

### 6.1 Commentaires majeurs (bloquants)

**M1. Recentrer.** Scinder en articles distincts selon le §3.3. Chaque article doit avoir une question, un estimand, une stratégie d'identification ou de validation, et au plus trois résultats principaux. Supprimer le matériel d'audit interne.

**M2. Définir l'estimand foncier** (résiduel sous usage actuel, nu et libre au meilleur usage, ou assiette légale) et aligner chaque validation sur cet estimand. Relier la méthode aux techniques IAAO d'extraction et d'allocation.

**M3. Retirer ou refaire les résultats mécaniques :**

- (a) transmission monétaire : supprimer le ratio 1,64× et la « confirmation » −7,36 %, ou les remplacer par un panel local avec projections locales, surprises EA-MPD, interactions *Land Share* × élasticité locale de l'offre, contrôles HCSF et usure, et un indice maisons hédonique ;
- (b) continuité maisons ↔ appartements : estimer η hors échantillon (validation croisée par mailles), rapporter l'écart en **niveau** par couronne, et renommer le « FAR réglementaire » en densité bâtie ou utiliser le FAR réglementaire réel ;
- (c) prédictibilité du *Land Share* : supprimer, ou la reformuler comme propriété du modèle ;
- (d) Shapley : restreindre aux prix observés, avec *bootstrap* spatial par blocs.

**M4. Refaire l'estimation de σ_tx** sur des ventes répétées du **même lot** (parcelle + numéro de lot DVF ; DV3F si possible), en excluant les biens ayant fait l'objet d'une autorisation Sit@del entre les ventes, avec une tendance locale. Rapporter σ_tx par horizon (0,5–1, 1–2, 2–3 ans) et la sensibilité du COD débruité.

**M5. Abandonner la comparaison « COD débruité vs seuils IAAO ».** Présenter les métriques IAAO **brutes**, avec intervalles de confiance *bootstrap*, face aux seuils exacts de la norme 2013 et de l'*exposure draft* 2026 (5–10 % pour le résidentiel homogène). Le débruitage peut figurer comme décomposition diagnostique, pas comme critère de conformité. Ajouter la part des parcelles avec |ratio − 1| > 10 % et > 20 % (repère danois), et les tests d'équité verticale de McMillen & Singh ou de Clapp (1990) à côté du PRB.

**M6. Éliminer toutes les fuites :**

- ré-estimer le modèle de base (`m_appts`, `M3`) **à l'intérieur** de chaque pli et, pour le hors-temps, sur les seules années ≤ 2023 (effets fixes trimestriels extrapolés ou indice de marché estimé sans les données test) ;
- calibration de Huber imbriquée ;
- CV par blocs spatiaux pour toutes les métriques phares, et par opération de lotissement pour les TAB ;
- plis reproductibles (hachage déterministe) ;
- supprimer le filtre sur la variable dépendante (≥ 500 €/m²) et documenter tous les filtres. Si les résultats changent, le dire.

**M7. Ancrage du coût de construction** : vérifier la convergence de l'estimation libre (autres points de départ, échantillon complet), justifier 2 400 €/m² par des sources externes, discuter BT01 contre ICC et la dépréciation, autoriser un coût différencié Paris / Petite Couronne / Grande Couronne, et **propager l'incertitude** jusqu'aux masses foncières et aux transferts (intervalles, pas des scénarios).

**M8. *Teardowns*** : restreindre aux démolitions totales avec permis *postérieur* à la vente, comparer à un étalon naïf, calculer des corrélations intra-commune, modéliser la sélection, et réinterpréter le ratio de 1,275 sur les démolitions individuelles comme un biais de niveau possible de `M3` (avec ses conséquences pour la masse de 1 325 Md€).

**M9. RDD PLU** : CCT, effets fixes de segment, McCrary, équilibre des covariables, *donut*, exclusion des AU, stabilité en fonction de la bande. Réinterpréter le saut comme valeur d'une autorisation de bâtir avec option de conversion.

**M10. Simulation fiscale (articles C, JPubE et E&S)** :

- comparer la LVT à la TFPB réelle **au niveau du local** (VLC Fichiers fonciers), en isolant l'habitation ;
- caler le revenu sur le produit TFPB habitation réel ;
- capitalisation de long terme calibrée sur Høj et al. (2018), incidence sur les propriétaires à l'annonce ;
- distinguer propriétaires occupants, bailleurs, locataires et HLM ;
- discuter le foncier non résidentiel (Plummer, 2010) ;
- réconcilier avec le RP et les comptes de patrimoine de l'INSEE ;
- situer la proposition par rapport à la RVLLH reportée à 2031.

**M11. Externalités à 50 m** : si elles sont conservées, ajouter étage et orientation (DPE, BDNB), erreurs de type Conley ou par tronçon, modèle unifié sur les 891 000 ventes avec interactions de régime, et contrôles des adresses de prestige. Retirer le langage de « paradoxe ».

**M12. Corriger les citations** listées au §2.2 et intégrer les références manquantes du §2.3, en priorité : Bourassa et al. (2011) / Bostic et al. (2007) ; CDG (2019) comme précurseur ; Plummer (2010) ; Høj et al. (2018) ; Avenancio-León & Howard (2022) ; McMillen & Singh ; Chapelle, Eyméoud & Wolf (2023) ; Keele & Titiunik (2015) ; Clapp & Salavei (2010).

### 6.2 Commentaires mineurs et éditoriaux

1. Harmoniser les tailles d'échantillon par phase dans un tableau unique de flux (5 561 004 → 2 169 346 → 462 357 / 37 138 / 1 162 272 → 890 988), en indiquant chaque filtre.
2. Corriger « 32 % à 55 % » en « 32 % à 53 % » (Greenwald & Guren, 2025) ; « 0,65–0,80 » en « 0,65 » (CDG, 2021) ; « selon la distance au centre » en « selon la taille de l'aire urbaine » (CDG, 2019) ; « 1870–2012 » en « depuis 1950 » pour les 80 % de Knoll et al.
3. Vérifier la référence Gloudemans (2011) ou la remplacer par une source vérifiable.
4. Remplacer « Shapley-Owen » par « valeur de Shapley par blocs », sauf attribution intra-bloc effective.
5. Remplacer « diracien », « calcul analogique », « réseau résistif » et « paradoxe » par une terminologie standard.
6. Rapporter systématiquement les erreurs-types et intervalles de confiance (Shapley, COD, PRB, masses foncières, transferts).
7. Rapporter le PRD à côté du PRB dans le résumé ; il est hors bande partout.
8. Préciser l'année et la version de chaque source (GTFS, IPS, Filosofi, carte de bruit, PLU) et discuter l'incohérence temporelle avec des ventes 2014–2026, notamment l'anticipation du Grand Paris Express.
9. Préciser le traitement des valeurs manquantes (DPE à 37 %, Filosofi secrétisé dans les carreaux de moins de 11 ménages) et l'ampleur des imputations (`fill_null` de valeurs par défaut dans le code : 35 min, 2 000 m, FAR 1,5–1,8).
10. Distinguer dans les tableaux les résultats intra-échantillon (« COD lisse Base ») des résultats hors échantillon.
11. Fournir un dépôt de réplication avec graines et environnement figés (`PYTHONHASHSEED`, versions).
12. Le Tableau 5 mélange niveaux, parts et transferts sur des bases différentes : le scinder.
13. Éviter les superlatifs (« démontre », « quasi déterministe », « remarquablement homogène », « première ») lorsque le résultat est descriptif ou mécanique.
14. Traduire et normaliser la bibliographie (titres anglais des documents de travail, éditions et pages).
15. Le titre est trop long et promet une « identification » que le papier ne livre pas pour le niveau du foncier parisien.

---

### Sources consultées pour la vérification bibliographique

- [Greenwald & Guren (2025), AER — RePEc](https://econpapers.repec.org/RePEc:aea:aecrev:v:115:y:2025:i:10:p:3559-96) ; [NBER w29391](https://nber.org/papers/w29391)
- [Clapp, Cohen & Lindenthal — Springer DOI 10.1007/s11146-021-09834-4](https://link.springer.com/article/10.1007/s11146-021-09834-4) ; [EconBiz](https://www.econbiz.de/Record/are-estimates-of-rapid-growth-in-urban-land-values-an-artifact-of-the-land-residual-model/10013542229)
- [IAAO 2025 Ratio Studies Exposure Draft](https://www.iaao.org/wp-content/uploads/2025_Ratio_Studies_Exposure_Draft.pdf) ; [IAAO Exposure Draft mars 2026](https://www.iaao.org/wp-content/uploads/StandardonRatioStudies_Exposure-Mar2026.pdf) ; [Résumé des changements](https://www.iaao.org/wp-content/uploads/Ratio_Studies_ExDraft_Changes_Summary.pdf) ; [Standard on Ratio Studies (copie GA)](https://www.audits2.ga.gov/wp-content/uploads/2024/08/Standard_on_Ratio_Studies.pdf)
- [Bolius — règle des 20 % (vurderinger)](https://www.bolius.dk/nye-ejendomsvurderinger-saa-forkert-maa-vurderingen-vaere-foer-den-kan-aendres-48032) ; [Ældre Sagen — forsigtighedsprincip](https://www.aeldresagen.dk/viden-og-raadgivning/vaerd-at-vide/s/skat/ejendomsskat/ejendomsvurdering) ; [BDO — ejendomsvurderinger](https://www.bdo.dk/da-dk/faglig-info/depechen/depechen-artikler-2026/det-nemme-er-gjort-svaert-om-ejendomsvurderinger) ; [Skatteministeriet — træfsikkerhed](https://www.skm.dk/media/Skatteministeriet/Tilgængelighed_(pdf'er_der_er_gjort_tilgængelige)/faktaark-traefsikkerhed-forbedret-for-nye-ejendomsvurderinger-t.pdf)
- [Bourassa et al. (2011), RSUE — RePEc](https://econpapers.repec.org/RePEc:eee:regeco:v:41:y:2011:i:2:p:134-144) ; [Bostic, Longhofer & Redfearn, WP USC Lusk](https://lusk.usc.edu/sites/default/files/working_papers/wp_2006-1013.pdf) ; [Hedonic, residual, and matching methods (JHE 2022)](https://ideas.repec.org/a/eee/jhouse/v58y2022ipas1051137722000420.html)
- [Avenancio-León & Howard (2022), QJE — RePEc](https://econpapers.repec.org/RePEc:oup:qjecon:v:137:y:2022:i:3:p:1383-1434.)
- [McMillen & Singh, JREFE 2020 — IDEAS](https://ideas.repec.org/a/kap/jrefec/v60y2020i1d10.1007_s11146-019-09715-x.html) ; [Measures of Vertical Inequality in Assessments (Lincoln)](https://www.lincolninst.edu/publications/working-papers/measures-vertical-inequality-in-assessments) ; [Lincoln vertical equity app](https://www.lincolninst.edu/app/uploads/2024/04/lincoln_institute_vertical_equity_app.pdf)
- [Høj, Jørgensen & Schou (2018), Fiscal Studies — IDEAS](https://ideas.repec.org/a/wly/fistud/v39y2018i2p365-380.html)
- [Chapelle, Eyméoud & Wolf (2023) — IDEAS](https://ideas.repec.org/p/ema/worpap/2023-08.html) ; [PDF GATE](https://www.gate.cnrs.fr/wp-content/uploads/2023/12/chapelle_CEW_Supply_Elastiticy.pdf)
- [Combes, Duranton & Gobillon (2021), HAL](https://halshs.archives-ouvertes.fr/halshs-03342578) ; [Wharton WP](https://realestate.wharton.upenn.edu/working-papers/the-production-function-for-housing-evidence-from-france/) ; [CDG (2019), RES — RePEc](https://econpapers.repec.org/RePEc:oup:restud:v:86:y:2019:i:4:p:1556-1589.)
- [Plummer (2010), NTJ — RePEc](https://econpapers.repec.org/RePEc:ntj:journl:v:63:y:2010:i:1:p:63-92) ; [Lincoln WP](https://www.lincolninst.edu/publications/working-papers/evidence-distributional-effects-administrative-feasibility-land-value/)
- [Davis & Heathcote — Federal Reserve](https://www.federalreserve.gov/econres/feds/the-price-and-quantity-of-residential-land-in-the-united-states.htm)
- [Boes & Nüesch (2011), JUE — PDF](https://www.unifr.ch/tim/en/assets/public/uploads/Publication%20list/2011/JUE_Boes_Nüesch_2011.pdf) ; [RePEc](https://econpapers.repec.org/RePEc:eee:juecon:v:69:y:2011:i:2:p:196-204)
- [Réforme des valeurs locatives — collectivites-locales.gouv.fr](https://www.collectivites-locales.gouv.fr/index.php/gerer-les-finances-publiques-locales/fiscalite-locale/fiscalite-directe-locale/reforme-des-valeurs-locatives) ; [Actu-Juridique — nouveau calendrier](https://www.actu-juridique.fr/fiscalite/fiscal-finances/nouveau-calendrier-pour-la-reforme-de-la-taxe-fonciere/)
