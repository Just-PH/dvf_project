# Audit Claude de la Phase 8 (relecture code + robustesses), 2026-12-15

Vérifications : `ruff` propre, 17/17 tests. Robustesses GPE : `scripts/audit_phase8_gpe_robustness.py`,
résultats dans `reports/phase8_longitudinal/gpe_robustness_audit.json`.

## Ce qui tient
- Hors-temps 2024–26 réellement étanche côté test (base, GBDT, graphe ajustés sur ≤ 2023, niveau gelé à 2023Q4).
- Plis SHA-256 déterministes, calibration Huber imbriquée, aucune troncature sur Y dans le CAMA (seulement VF > 10 k€, 9–400 m²).
- σ_tx sur le même lot DVF (`lot1_numero`) : 10,2 %, correction M4 effectuée.
- Teardowns : M3 réentraîné sans les parcelles concernées, permis postérieurs à la vente, étalon naïf + r intra-commune.

## Problèmes à corriger avant la v3

### Phase 8A
1. **L'IRL n'est pas un loyer de marché.** C'est l'indice légal de révision fondé sur l'IPC hors tabac/loyers, plafonné à 3,5 % de 2022T3 à 2024T1. Ses +8,6 % sont de l'inflation, et en termes réels le loyer est ~plat. Il faut remplacer « loyers réels / valeur d'usage réelle monte » par « loyers nominaux indexés ~ inflation, prix en baisse → compression P/L ». Garder l'ANIL (+8,1 %) comme seul loyer de marché, en précisant qu'il s'agit de loyers d'annonce modélisés.
2. **GPE : l'effet n'est pas robuste à une tendance différentielle.**

| Spécification | Antic. | Post | t (maille 250 m) | t (station) | p wild bootstrap (station) |
|---|---:|---:|---:|---:|---:|
| A. Reproduction Phase 8A | +2,49 % | +5,23 % | 6,23 | 2,92 | 0,008 |
| B. A + tendance linéaire traités × cohorte | +0,66 % | +2,45 % | 1,89 | 0,95 | 0,373 |
| C. Stations corrigées¹ | +3,18 % | +7,11 % | 7,99 | 3,57 | 0,002 |
| D. C sans Saint-Denis Pleyel (JOP 2024) | +2,95 % | +6,94 % | 7,66 | 3,38 | 0,007 |
| E. D + tendance linéaire | +0,96 % | +2,29 % | 1,59 | 0,95 | 0,386 |
| F. C appartements seuls | +3,07 % | +7,21 % | 7,72 | 3,38 | 0,004 |

¹ Villejuif–Gustave Roussy ouverte en 06/2024 (et non 2025.05) ; ajout de Porte de Clichy (2020) et Maison Blanche (2024). Ces deux stations sont situées dans Paris mais touchent Clichy et Le Kremlin-Bicêtre/Gentilly, où les ventes servaient à tort de témoins.

- Le *clustering* par maille de 250 m surestime le t d'un facteur ~2. Avec 16–18 stations, il faut un *clustering* par station et un wild bootstrap.
- Les coefficients pré-traitement montent de façon monotone (k = −6 : −1,5 % → k = −1 : +2,5 %). Ce que l'on appelle « anticipation » est indiscernable d'une tendance de gentrification préexistante.
- La tendance linéaire estimée sur toute la fenêtre absorbe une partie d'un effet dynamique, donc la spécification B/E est conservatrice. À faire : tendance estimée sur le pré-traitement seul, puis *honest DiD* (Rambachan & Roth 2023) et estimateur de Borusyak–Jaravel–Spiess.
- M4 Sud : post +0,8 % (p = 0,74). Par cohorte, seule M11 Est est significative au seuil de 5 % en wild bootstrap (2 à 6 clusters par cohorte).
- La colonne « prix nominal brut 2021–22 → 2024–26 » n'est pas un contrefactuel : il faut retirer le cadrage « illusion nominale ».
- Conclusion : il faut parler d'une capitalisation de +5–7 % en niveau, robuste au choix des stations, mais non distinguable d'une tendance différentielle au seuil conventionnel.
3. La « LVT immunisée » via φ = log P − γₜ revient à une répartition d'un produit voté (*levy-based rate*, pratique standard aux États-Unis). Le choc de −16,2 % d'une LVT à taux fixe est un homme de paille. Il faut citer la pratique existante.

### Phase 8B
4. **Le prior de c₂₀₂₀ détermine l'essentiel de l'estimation** : dĉ/dprior ≈ (1906 − 1498)/600 ≈ 0,68. Les données ne « tirent » pas le prior : c₂₀₂₀ est faiblement identifié, et la masse foncière hérite du prior. Il faut le dire, et propager l'incertitude.
5. **L'ancrage collectif à 2 400 €/m² n'est pas traité** (`anchor_c_coll_2020=2400`, `maxiter=250`, 180 k lignes dans `phase8_clean_cama.py:279`). La demande M7 du referee reste ouverte pour Paris, qui pèse 48 % de la masse.
6. **Seuil IAAO.** La figure et le texte utilisent 15 %. Or la norme 2013 fixe 5–10 % pour le résidentiel homogène (copropriétés incluses) et 5–15 % pour l'ancien hétérogène. « 92/94 passent sous le seuil » n'est défendable que sous la classe « ancien/hétérogène », à justifier explicitement. Le PRD est hors de [0,98 ; 1,03] partout (1,031–1,071), et 22–30 % des ventes s'écartent de plus de ±20 % (repère danois). La conclusion doit être : « proche de la conformité COD, non conforme en équité verticale ».
7. Le bras « CV imbriquée » utilise un **autre modèle** (GBDT autonome sur log prix) que le bras hors-temps (base + GBDT résiduel + graphe), et les plis sont par parcelle, pas par blocs spatiaux. Il faut le libeller comme tel, ou ajouter une CV par blocs.
8. **Teardowns « démolition totale »** : le critère retient tout permis de démolir (PD) ou ≥ 50 m² démolis, ce qui inclut des démolitions partielles et d'annexes. Le ratio ×1,29 sur les démolitions individuelles est toujours présenté comme une « prime d'option », alors que M8 demande de le discuter comme un biais de niveau possible de M3 (−22 %), avec ses conséquences sur la masse foncière.
9. Détendance de σ_tx : la docstring annonce « commune-quarter », mais le code utilise une médiane département × paire d'années.

## Statut des corrections (même jour)
| Point | Statut | Où |
|---|---|---|
| 1. IRL lu comme loyer réel | Corrigé : IPC INSEE ajouté, IRL déflaté −1,3 %, ANIL réel +1,1 % (IDF) / +3,2 % (Paris) | Phase 8A §1 |
| 2. GPE : stations, inférence, pré-tendance | Corrigé : 18 stations ; CR1 + wild bootstrap par station ; extrapolation de pré-tendance → écart post − tendance ≈ +0,2 % (t = 0,03) | Phase 8A §2, `did_inference.py` |
| 3. Homme de paille LVT | Reformulé (taux ajustés au produit) | Phase 8A §3 |
| 4. Prior c₂₀₂₀ | Reformulé : ∂ĉ/∂prior ≈ 0,68 | Phase 8B §1 |
| 5. Ancrage collectif | Profil estimé : RMSE 27,35–28,61 % entre 1 200 et 3 600 €/m², minimum vers des coûts implausibles (libre : 932 €/m²) ; part foncière Paris 73–87 % | Phase 8B §2, `collective_anchor_profile.json` |
| 6. Seuils IAAO | Corrigé : 10 % / 15 % par classe, PRD hors norme partout | Phase 8B §4, figure |
| 7. Deux protocoles CAMA | Libellés comme deux modèles ; CV par blocs toujours à faire | Phase 8B §4 |
| 8. Démolitions | Critère décrit comme incluant des démolitions partielles ; ×1,29 discuté comme biais de niveau possible | Phase 8B §5 |
| 9. Docstring σ_tx | Corrigée | `phase8_clean_cama.py` |
