# Estimation de la valeur du foncier nu et faisabilité d'une Land Value Tax (LVT) en Île-de-France

Ce repository contient la chaîne reproductible de données, d'économétrie spatiale et de diagnostics quantitatifs visant à **isoler la valeur du foncier nu** (en neutralisant la contribution du bâti) sur l'ensemble de l'**Île-de-France** (`75, 77, 78, 91, 92, 93, 94, 95`) sur la période **2014–2026 S1**, afin d'évaluer la faisabilité économique et fiscale d'une *Land Value Tax* (LVT) en France.

## Architecture du projet

```text
.
├── configs/
│   └── idf.yaml                  # Paramètres IDF, sources DVF 2014–2026 S1, Cadastre, CRS EPSG:2154
├── src/lvt_idf/
│   ├── config.py                 # Chargement de la configuration
│   ├── data/
│   │   ├── download_dvf.py       # Ingestion streaming DGFiP DVF (2014–2026 S1) -> Parquet IDF
│   │   ├── download_cadastre.py  # Ingestion Etalab Cadastre IDF -> géométries Lambert-93
│   │   └── clean_dvf.py          # Déduplication rigoureuse par mutation, taxonomie économique & jointure Cadastre
│   └── analysis/
│       └── phase0_audit.py       # Audit descriptif quantitatif & figures diagnostiques (Phase 0)
├── scripts/
│   └── run_phase0.py             # Point d'entrée CLI reproductible pour la Phase 0
├── tests/
│   └── test_clean_dvf.py         # Tests unitaires (id_parcelle, déduplication DVF, taxonomie)
├── data/                         # Données locales (gitignorées : raw/, interim/, processed/)
└── reports/phase0/               # Rapport et graphiques générés par l'audit Phase 0
```

## Installation & Exécution

Le projet utilise [`uv`](https://docs.astral.sh/uv/) (Python 3.12) :

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/run_phase0.py
```

## Feuille de route méthodologique

- **Phase 0 (en cours)** : Socle DVF 2014–2026 S1 + Cadastre Lambert-93 (`EPSG:2154`), déduplication rigoureuse, séparation stricte des segments (`appartement_simple`, `maison_simple`, `tab_explicite`, `terrain_nu_urbain`, `terrain_agricole_naturel`), audit du biais de sélection des TAB et des zones mixtes.
- **Phase 1** : Enrichissement par la **BDNB** (âge, matériaux, emprise, hauteur, DPE), le **GPU** (zonage PLU `U`/`AU`/`A`/`N`), les aménités propres (IDFM transports, Filosofi 200 m, BPE) et les indices de coûts de construction (**INSEE BT01 / ICC**) ; baselines **M1 (Résiduel)** et **M2 (*Builder's Model* additif)**.
- **Phase 2** : Champ spatial calibré conjointement (**M3 Joint Bâti+TAB+Coût** vs **M1, M2, M4**), quantification des incertitudes (CV spatiale par blocs, bootstrap, intervalles conformes), test de discontinuité PLU (`U` vs `A/N`).
- **Phase 3** : Extension aux **copropriétés / appartements** (Paris & petite couronne) via la BDNB + test de continuité sur-identifié maisons ↔ appartements en zones mixtes.
- **Phase 4** : Audit fiscal LVT (métriques IAAO COD/PRD/PRB, simulation redistributive à recettes constantes) + test léger d'état inobservé du bâti (VLM sur échantillon Panoramax + règles PLU).
