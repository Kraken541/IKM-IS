"""Загрузка, починка и очистка исходного CSV-датасета Goodreads.

Модуль гарантирует воспроизводимое чтение ``data/books.csv`` без молчаливого
пропуска битых строк, удаляет записи с некорректной целевой переменной и
объединяет разные издания одной и той же книги в общую группу (``group``),
чтобы избежать утечки данных при разбиении на train/test и кросс-валидации.
"""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Признаки, доступные ДО публикации книги и передаваемые на вход модели.
# Счётчики оценок/отзывов (ratings_count, text_reviews_count), ID и ISBN
# намеренно исключены, чтобы не допускать утечку информации из будущего.
INPUT_FIELDS: list[str] = [
    "title",
    "authors",
    "num_pages",
    "publication_year",
    "language_code",
    "publisher",
]

# Числовые и строковые столбцы, проходящие первичную очистку при загрузке.
NUMERIC_RAW_COLUMNS: tuple[str, ...] = (
    "average_rating",
    "num_pages",
    "ratings_count",
    "text_reviews_count",
)
TEXT_RAW_COLUMNS: tuple[str, ...] = ("title", "authors", "language_code", "publisher")

# В оригинальном CSV последние 9 столбцов после authors имеют фиксированную схему.
TAIL_COLUMN_COUNT: int = 9
MIN_VALID_RATING: float = 1.0
MAX_VALID_RATING: float = 5.0


def normalize(value: Any) -> str:
    """Приводит строку к каноническому виду для устойчивого сравнения.

    Выполняет Unicode-нормализацию NFKC, перевод в нижний регистр и замену
    любых небуквенно-цифровых последовательностей на одиночный пробел.

    Args:
        value: Произвольное значение (строка, число и т. д.).

    Returns:
        Очищенная строка в нижнем регистре.
    """
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE).strip()


def primary_author(value: Any) -> str:
    """Извлекает и нормализует первого (основного) автора из строки.

    В датасете Goodreads соавторы разделяются символом ``/``
    (например, ``"J.R.R. Tolkien/Alan Lee"``).

    Args:
        value: Строка со списком авторов.

    Returns:
        Нормализованное имя первого автора или ``"unknown"``, если строка пуста.
    """
    first_author = str(value).split("/")[0]
    return normalize(first_author) or "unknown"


def work_key(title: Any, author: Any) -> str:
    """Формирует эвристический ключ произведения для группировки переизданий.

    В исходном CSV нет идентификатора произведения (``work_id``), поэтому
    разные издания одной книги (например, ``"The Hobbit"`` и
    ``"The Hobbit (Illustrated)"``) объединяются по паре
    ``<основной_автор>::<название_без_скобок>``. Это не даёт переизданиям
    одной книги попасть одновременно в обучение и в тест.

    Args:
        title: Название книги.
        author: Строка с автором (или списком авторов через ``/``).

    Returns:
        Строковый ключ группы вида ``"author::clean title"``.
    """
    title_without_brackets = re.sub(r"\([^)]*\)", "", str(title))
    return f"{primary_author(author)}::{normalize(title_without_brackets)}"


def _repair_csv_row(row: list[str], line_number: int) -> tuple[list[str], dict[str, Any]]:
    """Восстанавливает строку CSV с неэкранированной запятой внутри поля ``authors``.

    В оригинальном файле Goodreads есть 4 строки, где запятая в имени автора
    не взята в кавычки, из-за чего ``csv.reader`` разбивает строку на большее
    число столбцов. Поскольку первые 2 столбца (``bookID``, ``title``) и
    последние 9 столбцов имеют стабильный формат, фрагменты между ними
    склеиваются обратно в ``authors``.

    Args:
        row: Список значений текущей строки CSV.
        line_number: Номер строки в файле (для диагностики ошибок).

    Returns:
        Кортеж ``(восстановленная_строка, запись_для_аудита)``.

    Raises:
        ValueError: Если после склейки ключевые числовые поля не парсятся.
    """
    repaired_authors = ",".join(row[2:-TAIL_COLUMN_COUNT])
    repaired_row = row[:2] + [repaired_authors] + row[-TAIL_COLUMN_COUNT:]

    # Проверяем, что столбцы попали на свои места:
    # индекс 3 — average_rating (float), 7 — num_pages (int), 8 — ratings_count (int).
    try:
        float(repaired_row[3])
        int(repaired_row[7])
        int(repaired_row[8])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Невозможно восстановить CSV, строка {line_number}") from exc

    repair_info = {
        "line": line_number,
        "bookID": row[0],
        "authors": repaired_row[2],
    }
    return repaired_row, repair_info


def _read_raw_csv(path: Path) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]]]:
    """Читает исходный CSV построчно с контролем схемы и починкой битых строк.

    Args:
        path: Путь к файлу ``books.csv``.

    Returns:
        Кортеж ``(сырой DataFrame, список столбцов, список починенных строк)``.

    Raises:
        ValueError: Если обнаружена строка с неожиданным числом столбцов.
    """
    records: list[dict[str, str]] = []
    repairs: list[dict[str, Any]] = []

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = [column.strip() for column in next(reader)]

        for line_number, row in enumerate(reader, start=2):
            if len(row) > len(columns):
                row, repair_info = _repair_csv_row(row, line_number)
                repairs.append(repair_info)

            if len(row) != len(columns):
                raise ValueError(f"Неверное число столбцов в строке {line_number}")

            records.append(dict(zip(columns, row)))

    return pd.DataFrame(records), columns, repairs


def load_books(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Загружает, очищает и аудирует датасет Goodreads.

    Выполняемые шаги:
    1. Построчное чтение CSV с восстановлением 4 битых строк.
    2. Приведение числовых столбцов к ``float``/``int``.
    3. Отсев записей без оценок (``ratings_count <= 0``) или с рейтингом вне [1, 5].
    4. Удаление дубликатов по ``bookID``.
    5. Извлечение года издания (``publication_year``) из ``publication_date``.
    6. Замена ``num_pages <= 0`` на ``NaN`` (0 страниц = неизвестный объём, а не пустая книга).
    7. Построение группового ключа ``group`` по названию и основному автору.

    Args:
        path: Путь к исходному CSV-файлу.

    Returns:
        Кортеж ``(очищенный DataFrame, словарь аудита данных)``.
    """
    csv_path = Path(path)
    df, columns, repairs = _read_raw_csv(csv_path)
    raw_rows = len(df)

    # 1. Приведение числовых колонок (некорректные значения станут NaN)
    for col in NUMERIC_RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. Фильтрация по валидной целевой переменной: рейтинг в [1, 5] и хотя бы 1 оценка
    is_valid_target = (
        df["average_rating"].between(MIN_VALID_RATING, MAX_VALID_RATING)
        & df["ratings_count"].gt(0)
    )
    dropped_invalid_target = int((~is_valid_target).sum())
    df = df.loc[is_valid_target].copy()

    # 3. Удаление дубликатов идентификаторов книг
    rows_before_dedup = len(df)
    df = df.drop_duplicates("bookID").copy()
    duplicate_ids_removed = rows_before_dedup - len(df)

    # 4. Извлечение года публикации и обработка нулевого числа страниц как пропуска
    parsed_dates = pd.to_datetime(df["publication_date"], format="%m/%d/%Y", errors="coerce")
    df["publication_year"] = parsed_dates.dt.year
    df.loc[df["num_pages"].le(0), "num_pages"] = np.nan

    # 5. Очистка текстовых полей от лишних пробелов и NaN
    for col in TEXT_RAW_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # 6. Группировка разных изданий одного произведения для честного GroupKFold/GroupShuffleSplit
    df["group"] = [work_key(title, author) for title, author in zip(df["title"], df["authors"])]
    df = df.reset_index(drop=True)

    # 7. Сбор сводного аудита данных (включая SHA-256 файла для воспроизводимости)
    audit: dict[str, Any] = {
        "source_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "raw_rows": raw_rows,
        "raw_columns": len(columns),
        "repaired_rows": repairs,
        "dropped_invalid_target": dropped_invalid_target,
        "duplicate_ids_removed": duplicate_ids_removed,
        "usable_rows": len(df),
        "groups": int(df["group"].nunique()),
        "missing_pages": int(df["num_pages"].isna().sum()),
        "missing_year": int(df["publication_year"].isna().sum()),
        "year_min": float(df["publication_year"].min()),
        "year_max": float(df["publication_year"].max()),
        "rating_mean": float(df["average_rating"].mean()),
        "rating_std": float(df["average_rating"].std()),
    }
    return df, audit
