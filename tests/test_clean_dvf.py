"""Unit tests for DVF id_parcelle construction, deduplication, and economic taxonomy."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from lvt_idf.data.clean_dvf import aggregate_and_classify_mutations
from lvt_idf.data.download_dvf import build_id_parcelle, parse_dgfip_lines_to_idf_df


def test_build_id_parcelle_paris_and_suburb():
    # Paris 2e, section AB, plan 80 -> 75102000AB0080
    id_p, id_s, com = build_id_parcelle("75", "102", "", "AB", "80")
    assert id_p == "75102000AB0080"
    assert id_s == "75102000AB"
    assert com == "75102"

    # Single-letter section and non-empty prefix
    id_p2, id_s2, com2 = build_id_parcelle("77", "53", "12", "a", "7")
    assert id_p2 == "770530120A0007"
    assert id_s2 == "770530120A"
    assert com2 == "77053"


def test_deduplication_house_with_dependance_and_two_land_subdivisions():
    """Verify neither land nor built area is double-counted across multi-row DVF mutations."""
    df_raw = pl.DataFrame(
        {
            "vintage": ["2024"] * 6,
            "id_mutation": ["m_house", "m_house", "m_house", "m_app", "m_tab", "m_vefa"],
            "no_disposition": ["000001"] * 6,
            "date_mutation": [date(2024, 5, 10)] * 6,
            "nature_mutation": ["Vente", "Vente", "Vente", "Vente", "Vente", "Vente en l'état futur d'achèvement"],
            "valeur_fonciere": [450000.0, 450000.0, 450000.0, 320000.0, 180000.0, 500000.0],
            "code_departement": ["78", "78", "78", "75", "77", "92"],
            "code_commune": ["78646", "78646", "78646", "75102", "77288", "92050"],
            "commune": ["VERSAILLES", "VERSAILLES", "VERSAILLES", "PARIS 02", "MEAUX", "NANTERRE"],
            "code_postal": ["78000", "78000", "78000", "75002", "77100", "92000"],
            "id_parcelle": [
                "78646000AB0001",
                "78646000AB0001",
                "78646000AB0001",
                "75102000AB0080",
                "77288000CD0012",
                "92050000EF0099",
            ],
            "id_section": [
                "78646000AB",
                "78646000AB",
                "78646000AB",
                "75102000AB",
                "77288000CD",
                "92050000EF",
            ],
            "no_volume": [None] * 6,
            "lot1_numero": [None, None, None, "12", None, "5"],
            "lot1_surface_carrez": [None, None, None, 42.5, None, None],
            "lot2_numero": [None] * 6,
            "lot2_surface_carrez": [None] * 6,
            "lot3_numero": [None] * 6,
            "lot3_surface_carrez": [None] * 6,
            "lot4_numero": [None] * 6,
            "lot4_surface_carrez": [None] * 6,
            "lot5_numero": [None] * 6,
            "lot5_surface_carrez": [None] * 6,
            "nombre_lots": [0, 0, 0, 1, 0, 1],
            # House appears on S (300m²) AND J (200m²) subdivisions, plus Dépendance repeats S (300m²)
            "code_type_local": ["1", "1", "3", "2", None, "2"],
            "type_local": ["Maison", "Maison", "Dépendance", "Appartement", None, "Appartement"],
            "surface_reelle_bati": [110.0, 110.0, 0.0, 44.0, None, 65.0],
            "nombre_pieces_principales": [5, 5, 0, 2, None, 3],
            "nature_culture": ["S", "J", "S", None, "AB", None],
            "nature_culture_speciale": [None] * 6,
            "surface_terrain": [300.0, 200.0, 300.0, None, 600.0, None],
        }
    )

    mut, wf = aggregate_and_classify_mutations(df_raw)
    # VEFA must be excluded
    assert mut.height == 3
    assert wf["mutations_by_nature"]["Vente en l'état futur d'achèvement"] == 1

    house = mut.filter(pl.col("id_mutation") == "m_house").to_dicts()[0]
    assert house["segment"] == "maison_simple"
    # House area must NOT be doubled (110, not 220!)
    assert house["surface_bati_maison"] == pytest.approx(110.0)
    assert house["nb_pieces"] == 5
    # Land area must be 300 (S) + 200 (J) = 500, NOT 800 (S repeated on Dépendance)!
    assert house["surface_terrain_dvf"] == pytest.approx(500.0)
    assert house["has_dependance"] is True

    app = mut.filter(pl.col("id_mutation") == "m_app").to_dicts()[0]
    assert app["segment"] == "appartement_simple"
    assert app["prix_m2_bati"] == pytest.approx(320000.0 / 44.0)
    assert app["prix_m2_terrain"] is None

    tab = mut.filter(pl.col("id_mutation") == "m_tab").to_dicts()[0]
    assert tab["segment"] == "tab_explicite"
    assert tab["prix_m2_terrain"] == pytest.approx(180000.0 / 600.0)
    assert tab["prix_m2_bati"] is None


def test_parse_dgfip_contiguous_mutations_and_idf_filter():
    header = (
        "Code service CH|Reference document|1 Articles CGI|2 Articles CGI|3 Articles CGI|"
        "4 Articles CGI|5 Articles CGI|No disposition|Date mutation|Nature mutation|"
        "Valeur fonciere|No voie|B/T/Q|Type de voie|Code voie|Voie|Code postal|Commune|"
        "Code departement|Code commune|Prefixe de section|Section|No plan|No Volume|"
        "1er lot|Surface Carrez du 1er lot|2eme lot|Surface Carrez du 2eme lot|"
        "3eme lot|Surface Carrez du 3eme lot|4eme lot|Surface Carrez du 4eme lot|"
        "5eme lot|Surface Carrez du 5eme lot|Nombre de lots|Code type local|Type local|"
        "Identifiant local|Surface reelle bati|Nombre pieces principales|Nature culture|"
        "Nature culture speciale|Surface terrain"
    )
    row_ain = "|||||||000001|09/01/2014|Vente|251500,00|532||RTE|0006|DE MEZERIAT|1310|POLLIAT|01|301||AH|260||||||||||||0|1|Maison||147|5|S||1501"
    row_p1 = "|||||||000001|10/01/2014|Vente|500000,00|10||RUE|0001|DE LA PAIX|75002|PARIS 02|75|102||AB|80||12|45,50|||||||||1|2|Appartement||45|2|||"
    row_p2 = "|||||||000001|10/01/2014|Vente|500000,00|10||RUE|0001|DE LA PAIX|75002|PARIS 02|75|102||AB|80||15||||||||||1|3|Dépendance||0|0|||"

    df, total_fr = parse_dgfip_lines_to_idf_df([header, row_ain, row_p1, row_p2], "2014", {"75"})
    assert total_fr == 3
    assert df.height == 2
    assert df["id_mutation"].n_unique() == 1
    assert df["id_parcelle"][0] == "75102000AB0080"
    assert df["lot1_surface_carrez"][0] == pytest.approx(45.5)
