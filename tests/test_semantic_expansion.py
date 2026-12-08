from embedding_onnx import expand_query, english_concepts


def test_mars_tamil_inflection():
    question = "\u0b9a\u0bc6\u0bb5\u0bcd\u0bb5\u0bbe\u0baf\u0bbf\u0ba9\u0bcd"
    assert "Mars" in english_concepts(question)


def test_natural_satellites():
    assert "moons" in expand_query(
        "Name the natural satellites of Mars."
    )


def test_red_planet():
    assert "Mars" in expand_query(
        "Which moons orbit the red planet?"
    )


def test_martian_alias():
    assert "Mars" in expand_query(
        "What are the Martian moons called?"
    )


def test_lunar_alias():
    assert "Moon" in expand_query(
        "What is lunar gravity?"
    )


def test_etymology_alias():
    assert "name origin" in expand_query(
        "What is the etymology of Earth?"
    )
