from embedding_onnx import (
    GLOSSARY,
    expand_query,
    english_concepts,
)


def test_no_corrupted_glossary_keys():
    assert all("?" not in key for key in GLOSSARY)


def test_ocean_concept():
    assert "ocean" in english_concepts(
        "\u0b95\u0b9f\u0bb2\u0bcd"
    )


def test_surface_stem():
    assert "surface" in english_concepts(
        "\u0bae\u0bc7\u0bb1\u0bcd\u0baa\u0bb0\u0baa\u0bcd\u0baa\u0bbf\u0bb2\u0bcd"
    )


def test_gravity_concept():
    assert "gravity" in english_concepts(
        "\u0b88\u0bb0\u0bcd\u0baa\u0bcd\u0baa\u0bc1"
    )


def test_english_query_preserved():
    query = "What is the gravity of the Moon?"
    assert expand_query(query) == query


def test_empty_query():
    assert english_concepts("") == ""


def test_duplicate_concepts_removed():
    query = "\u0b95\u0b9f\u0bb2\u0bcd"
    assert english_concepts(query).split().count("ocean") == 1
