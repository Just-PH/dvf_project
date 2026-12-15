# Phase 8C — Test en coupe du *land leverage* sur ventes répétées observées

Modèle : $\Delta \log P_{c,t} \approx \Delta \log B_t + s_c(\Delta \log L_t - \Delta \log B_t)$. Régression de ventes répétées (Bailey–Muth–Nourse) avec effets annuels communs (ou par département) et interactions part foncière communale × année. Le chemin $\theta_t$ estime l'indice log (sol − bâti), base 2014, **sans le modèle `M3`**. La part foncière $s_c$ est mesurée sur les ventes 2014–2019 (méthode résiduelle à coût unitaire fixe), hors paires. Erreurs-types groupées par commune.

Si le *land leverage* est vrai, $\theta_t$ doit suivre l'indice observé des TAB (moins BT01) et la capacité d'emprunt, et baisser entre 2021–22 et 2024–25.

| Segment | Coût (€/m²) | Effets annuels | Paires | Communes | $\bar s$ | Δθ boom 2015–16 → 2020–21 | **Δθ choc 2021–22 → 2024–25** | corr(θ, TAB − BT01) | corr(θ, capacité) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| maisons_IDF | 1400 | communs | 45,863 | 1161 | 0.56 | +0.259 (0.025) | **-0.115** (0.027) | -0.09 | 0.32 |
| maisons_IDF | 1400 | par dép. | 45,863 | 1161 | 0.56 | +0.252 (0.030) | **-0.092** (0.034) | -0.10 | 0.30 |
| maisons_IDF | 1710 | communs | 45,863 | 1161 | 0.46 | +0.222 (0.022) | **-0.098** (0.023) | -0.10 | 0.30 |
| maisons_IDF | 1710 | par dép. | 45,863 | 1161 | 0.46 | +0.218 (0.026) | **-0.079** (0.029) | -0.12 | 0.28 |
| maisons_IDF | 2000 | communs | 45,863 | 1161 | 0.37 | +0.212 (0.020) | **-0.092** (0.021) | -0.13 | 0.28 |
| maisons_IDF | 2000 | par dép. | 45,863 | 1161 | 0.37 | +0.212 (0.025) | **-0.076** (0.027) | -0.15 | 0.26 |
| appartements_75_92_93_94 | 1200 | communs | 112,820 | 142 | 0.80 | +0.481 (0.038) | **-0.023** (0.052) | -0.07 | 0.37 |
| appartements_75_92_93_94 | 1200 | par dép. | 112,820 | 142 | 0.80 | +0.625 (0.056) | **-0.056** (0.073) | -0.23 | 0.21 |
| appartements_75_92_93_94 | 2400 | communs | 112,820 | 142 | 0.60 | +0.245 (0.019) | **-0.011** (0.026) | -0.08 | 0.37 |
| appartements_75_92_93_94 | 2400 | par dép. | 112,820 | 142 | 0.60 | +0.325 (0.029) | **-0.028** (0.038) | -0.24 | 0.20 |
| appartements_75_92_93_94 | 3600 | communs | 112,820 | 142 | 0.42 | +0.194 (0.020) | **+0.004** (0.026) | -0.09 | 0.35 |
| appartements_75_92_93_94 | 3600 | par dép. | 112,820 | 142 | 0.42 | +0.239 (0.032) | **+0.003** (0.041) | -0.27 | 0.17 |

Séries de référence (log, variation 2021–22 → 2024–25) : TAB − BT01 = -0.212 ; capacité d'emprunt = -0.176.

Lecture : θ est exprimé en log-points par unité de part foncière. Une commune dont la part foncière est supérieure de 0,1 a vu son prix varier de 0,1 × Δθ de plus que la moyenne. L'échelle de θ dépend du coût retenu (qui contracte ou dilate les parts) ; son profil temporel n'en dépend pas.

## Figure
- [01_land_leverage_theta.png](01_land_leverage_theta.png)

## Lecture (résultats du 15/12/2026)

- **Maisons IDF : land leverage confirmé sur prix observés.** Les communes à forte part foncière sur-performent pendant la hausse de la capacité d'emprunt (θ : +0,32 par unité de part foncière entre 2014 et 2021), puis sous-performent pendant le choc de taux (Δθ 2021–22 → 2024–25 = −0,10, t ≈ 4 ; −0,08 avec effets annuels par département, t ≈ 2,7). Résultat stable pour un coût unitaire de 1 400 à 2 000 €/m². Ordre de grandeur : une commune dont la part foncière dépasse la moyenne de 0,1 a baissé d'environ 1 point de plus. L'effet est à peu près deux fois plus faible que la baisse de l'indice TAB − BT01 (−0,22), ce qui est compatible avec une erreur de mesure sur la part foncière (atténuation).
- **θ ne suit qu'en partie le cycle.** θ porte aussi une divergence séculaire : les communes chères surperforment sur toute la période, et θ ne revient pas à zéro. Les corrélations des variations annuelles avec la capacité d'emprunt (0,26–0,38) et avec TAB − BT01 (0,40–0,51) restent modérées, sur seulement 12 observations annuelles.
- **Appartements 75/92/93/94 : pas de land leverage identifiable pendant le choc de taux.** La sous-performance relative des zones à forte part foncière (Paris central) commence en 2020, avant la hausse des taux, ce qui correspond à la réallocation de la demande liée au Covid. Pendant 2022–2025, Δθ ≈ 0. Le choc de taux et le choc Covid ne peuvent pas être séparés sur ce segment.
- **Limites.** Il n'y a qu'un cycle et pas de variation exogène des taux. La part foncière est mesurée par résidu à coût fixe : elle n'est pas observée. Les normes HCSF (taux d'effort de 35 %), qui contraignent davantage les acheteurs modestes des communes moins chères, joueraient plutôt **contre** le résultat obtenu sur les maisons.
