"""Единый слой инференса и валидации входных данных для Python API и Gradio.

Гарантирует, что любой ввод (из тестов, Python-кода или веб-формы) проходит
одинаковые проверки корректности, преобразуется в ``DataFrame`` с нужными
колонками и сопровождается понятными предупреждениями о границах применимости
модели (новый автор, пропуски, выход года за диапазон обучения).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data import INPUT_FIELDS, primary_author

ROOT: Path = Path(__file__).resolve().parents[1]
MODEL_PATH: Path = ROOT / "models" / "bookscore.joblib"

# Границы допустимых значений при валидации пользовательского ввода
MAX_TEXT_LENGTH: int = 500
MIN_PAGES: int = 1
MAX_PAGES: int = 10_000
MIN_PUBLICATION_YEAR: int = 1400
MAX_PUBLICATION_YEAR: int = 2100
MIN_RATING: float = 1.0
MAX_RATING: float = 5.0


@lru_cache(maxsize=2)
def load_bundle(model_path: str | Path = MODEL_PATH) -> dict[str, Any]:
    """Загружает и кэширует сохранённый пакет модели (``pipeline`` + ``metadata``).

    Кэширование (``lru_cache``) позволяет не читать joblib-файл с диска при
    каждом клике пользователя в веб-интерфейсе.

    Args:
        model_path: Путь к файлу ``bookscore.joblib``.

    Returns:
        Словарь с ключами ``"pipeline"`` и ``"metadata"``.

    Raises:
        FileNotFoundError: Если файл модели отсутствует.
    """
    resolved_path = Path(model_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(
            "Модель не найдена. Выполните python train.py из папки проекта."
        )
    # Загружать следует только доверенные joblib-файлы из комплекта проекта.
    return joblib.load(resolved_path)


def _text(value: Any, label: str, required: bool = False) -> str:
    """Валидирует и очищает текстовое поле формы.

    Args:
        value: Исходное значение поля.
        label: Название поля на русском языке для текста ошибки.
        required: Если True, пустая строка считается ошибкой.

    Returns:
        Очищенная от крайних пробелов строка.

    Raises:
        ValueError: При пустом обязательном поле или превышении лимита длины.
    """
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise ValueError(f"Заполните поле «{label}».")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"Поле «{label}» не должно превышать {MAX_TEXT_LENGTH} символов.")
    return text


def _integer(
    value: Any,
    label: str,
    lower: int,
    upper: int,
    optional: bool = False,
) -> float:
    """Валидирует целое число в заданном диапазоне (с поддержкой пустых значений).

    Возвращает ``float`` (или ``np.nan`` при пропуске), так как scikit-learn
    и pandas корректно обрабатывают пропуски в числовых колонках через ``NaN``.

    Args:
        value: Входное значение.
        label: Название поля для сообщения об ошибке.
        lower: Нижняя допустимая граница (включительно).
        upper: Верхняя допустимая граница (включительно).
        optional: Если True, ``None`` и пустая строка превращаются в ``np.nan``.

    Returns:
        Проверенное число в виде ``float`` либо ``np.nan``.

    Raises:
        ValueError: Если значение не является конечным целым числом в ``[lower, upper]``.
    """
    if optional and (value is None or value == ""):
        return np.nan

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Поле «{label}» должно быть числом.") from None

    if not math.isfinite(number) or not number.is_integer() or not lower <= number <= upper:
        raise ValueError(f"Поле «{label}»: введите целое число от {lower} до {upper}.")

    return number


def validate_book(
    title: Any,
    authors: Any,
    num_pages: Any,
    publication_year: Any,
    language_code: Any = "eng",
    publisher: Any = "",
) -> dict[str, Any]:
    """Проверяет и нормализует все 6 входных полей описания книги.

    Args:
        title: Название книги (обязательное).
        authors: Автор или авторы через ``/`` (обязательное).
        num_pages: Количество страниц от 1 до 10 000 (опционально).
        publication_year: Год издания от 1400 до 2100 (опционально).
        language_code: Код языка, например ``"eng"`` (обязательное).
        publisher: Издательство (опционально).

    Returns:
        Словарь с проверенными значениями, ключи соответствуют ``INPUT_FIELDS``.
    """
    return {
        "title": _text(title, "Название", required=True),
        "authors": _text(authors, "Автор", required=True),
        "num_pages": _integer(num_pages, "Страницы", MIN_PAGES, MAX_PAGES, optional=True),
        "publication_year": _integer(
            publication_year,
            "Год издания",
            MIN_PUBLICATION_YEAR,
            MAX_PUBLICATION_YEAR,
            optional=True,
        ),
        "language_code": _text(language_code, "Язык", required=True).lower(),
        "publisher": _text(publisher, "Издательство", required=False),
    }


def _collect_prediction_warnings(
    record: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Формирует список предупреждений, если запрос выходит за границы обучения.

    Args:
        record: Проверенный словарь полей книги.
        metadata: Метаданные обученной модели из ``bookscore.joblib``.

    Returns:
        Кортеж ``(известен_ли_автор, список_текстов_предупреждений)``.
    """
    warnings: list[str] = []

    known_author = primary_author(record["authors"]) in metadata["known_authors"]
    if not known_author:
        warnings.append(
            "Автор отсутствовал в обучающей выборке. Прогноз для нового автора менее надёжен."
        )

    year_low, year_high = metadata["training_year_range"]
    if np.isnan(record["publication_year"]):
        warnings.append("Год не указан: модель использует обученное заполнение пропуска.")
    elif not year_low <= record["publication_year"] <= year_high:
        warnings.append(
            f"Год вне диапазона обучения {int(year_low)}–{int(year_high)}. Это экстраполяция."
        )

    if np.isnan(record["num_pages"]):
        warnings.append("Число страниц не указано: модель использует обученное заполнение пропуска.")

    if record["language_code"] not in metadata["known_languages"]:
        warnings.append("Язык отсутствовал в обучении.")

    return known_author, warnings


def predict_details(
    title: Any,
    authors: Any,
    num_pages: Any,
    publication_year: Any,
    language_code: Any = "eng",
    publisher: Any = "",
    model_path: str | Path = MODEL_PATH,
) -> dict[str, Any]:
    """Выполняет прогноз рейтинга книги с доверительным ориентиром и предупреждениями.

    Args:
        title: Название книги.
        authors: Автор(ы) через ``/``.
        num_pages: Количество страниц (или ``None``).
        publication_year: Год издания (или ``None``).
        language_code: Код языка (по умолчанию ``"eng"``).
        publisher: Издательство (по умолчанию пустая строка).
        model_path: Путь к joblib-файлу обученной модели.

    Returns:
        Словарь с полями ``rating``, ``range_low``, ``range_high``,
        ``warnings``, ``known_author`` и ``model``.
    """
    record = validate_book(
        title,
        authors,
        num_pages,
        publication_year,
        language_code,
        publisher,
    )
    bundle = load_bundle(model_path)
    metadata = bundle["metadata"]

    input_frame = pd.DataFrame([record], columns=INPUT_FIELDS)
    raw_prediction = float(bundle["pipeline"].predict(input_frame)[0])
    # Ограничиваем итоговый прогноз физической шкалой рейтинга Goodreads [1, 5]
    predicted_rating = float(np.clip(raw_prediction, MIN_RATING, MAX_RATING))

    # Радиус разброса равен 80-му перцентилю абсолютных ошибок на OOF кросс-валидации
    error_radius = float(metadata["oof_error_q80"])
    known_author, warnings = _collect_prediction_warnings(record, metadata)

    return {
        "rating": predicted_rating,
        "range_low": max(MIN_RATING, predicted_rating - error_radius),
        "range_high": min(MAX_RATING, predicted_rating + error_radius),
        "warnings": warnings,
        "known_author": known_author,
        "model": metadata["best_model"],
    }


def predict_rating(
    title: Any,
    authors: Any,
    num_pages: Any,
    publication_year: Any,
    language_code: Any = "eng",
    publisher: Any = "",
    model_path: str | Path = MODEL_PATH,
) -> float:
    """Упрощённая обёртка над :func:`predict_details`, возвращающая только число рейтинга."""
    details = predict_details(
        title=title,
        authors=authors,
        num_pages=num_pages,
        publication_year=publication_year,
        language_code=language_code,
        publisher=publisher,
        model_path=model_path,
    )
    return details["rating"]
