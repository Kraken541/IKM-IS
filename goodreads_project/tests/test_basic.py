"""Функциональные тесты инференса, валидации ввода и запуска Gradio-интерфейса."""

from __future__ import annotations

import math
from urllib.request import urlopen

import pytest

from app import build_app, predict_ui
from bookscore.predict import predict_details, predict_rating


def test_prediction_works() -> None:
    """Проверяет, что прогноз для известной книги попадает в шкалу [1, 5]."""
    rating = predict_rating("The Hobbit", "J.R.R. Tolkien", 310, 2002, "eng", "HarperCollins")
    assert 1 <= rating <= 5


def test_prediction_is_finite_float() -> None:
    """Проверяет, что прогноз для нового автора — конечное число типа float."""
    value = predict_rating("A New Journey", "Unknown Author", 250, 2026)
    assert isinstance(value, float) and math.isfinite(value)


def test_web_app_really_starts() -> None:
    """Проверяет реальный запуск Gradio-сервера и ответ HTTP 200."""
    app = build_app()
    try:
        _, url, _ = app.launch(
            server_name="127.0.0.1",
            server_port=7868,
            prevent_thread_lock=True,
            quiet=True,
        )
        with urlopen(url, timeout=20) as response:
            assert response.status == 200
            assert b"gradio" in response.read().lower()
    finally:
        app.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_pages", -1),
        ("num_pages", float("nan")),
        ("num_pages", float("inf")),
        ("num_pages", 3.5),
        ("publication_year", 100),
        ("title", " "),
        ("authors", ""),
        ("language_code", ""),
        ("title", "a" * 501),
    ],
)
def test_invalid_inputs_rejected(field: str, value: object) -> None:
    """Проверяет отклонение некорректных значений с исключением ValueError."""
    record = {
        "title": "Example",
        "authors": "Author",
        "num_pages": 300,
        "publication_year": 2000,
        "language_code": "eng",
        "publisher": "",
    }
    record[field] = value
    with pytest.raises(ValueError):
        predict_rating(**record)


def test_missing_optional_fields_supported() -> None:
    """Проверяет работу с пустыми необязательными полями и генерацию предупреждений."""
    result = predict_details("New Book", "Never Seen Author", None, None, "eng", "")
    assert 1 <= result["rating"] <= 5
    assert len(result["warnings"]) >= 3
    assert not result["known_author"]


def test_boundary_year_warns() -> None:
    """Проверяет предупреждения на граничных значениях года и неизвестного языка."""
    result = predict_details("New Book", "Never Seen Author", 1, 2100, "zzz", "")
    assert result["warnings"] and 1 <= result["rating"] <= 5
    assert result["range_low"] <= result["rating"] <= result["range_high"]


def test_ui_returns_readable_validation_error() -> None:
    """Проверяет, что UI возвращает читаемое сообщение об ошибке при плохом вводе."""
    result_card, _ = predict_ui("", "Author", -1, 2000, "eng", "")
    assert "Проверьте" in result_card and "Название" in result_card
