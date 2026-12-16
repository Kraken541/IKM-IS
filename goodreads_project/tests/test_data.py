"""Модульные тесты загрузки CSV, группировки изданий, защиты от утечки и AuthorMeanRegressor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bookscore.data import INPUT_FIELDS, load_books, work_key
from bookscore.modeling import AuthorMeanRegressor
from bookscore.predict import ROOT


def test_source_is_fully_parsed_and_repaired() -> None:
    """Проверяет, что все 11 127 строк CSV разобраны и 4 битые строки восстановлены."""
    df, audit = load_books(ROOT / "data/books.csv")
    assert audit["raw_rows"] == 11127
    assert len(audit["repaired_rows"]) == 4
    assert len(df) + audit["dropped_invalid_target"] + audit["duplicate_ids_removed"] == 11127
    assert df["average_rating"].between(1, 5).all()


def test_similar_editions_share_group() -> None:
    """Проверяет, что разные издания одной книги получают одинаковый групповой ключ."""
    key_illustrated = work_key("The Hobbit (Illustrated)", "J.R.R. Tolkien/Artist")
    key_standard = work_key("The Hobbit", "J.R.R. Tolkien")
    assert key_illustrated == key_standard


def test_no_target_or_post_publication_features() -> None:
    """Проверяет отсутствие целевой переменной, ID и пост-публикационных счётчиков в X."""
    forbidden = {"average_rating", "ratings_count", "text_reviews_count", "isbn", "bookID"}
    assert not (set(INPUT_FIELDS) & forbidden)


def test_saved_split_has_no_group_overlap() -> None:
    """Проверяет по сохранённому манифесту, что группы train и test не пересекаются."""
    split = pd.read_csv(ROOT / "results/split_manifest.csv")
    train_groups = set(split[split["split"].eq("train")]["group"])
    test_groups = set(split[split["split"].eq("test")]["group"])
    assert train_groups.isdisjoint(test_groups)


def test_author_rule_learns_only_fit_data_and_falls_back() -> None:
    """Проверяет формулу байесовского сглаживания и fallback для нового автора."""
    train_authors = pd.DataFrame({"authors": ["A", "A", "B"]})
    train_ratings = np.array([5.0, 3.0, 1.0])  # общее среднее = 3.0
    model = AuthorMeanRegressor(strength=2).fit(train_authors, train_ratings)

    result = model.predict(pd.DataFrame({"authors": ["A", "UNSEEN"]}))
    # Для A: (5 + 3 + 2 * 3.0) / (2 + 2) = 14 / 4 = 3.5; для UNSEEN: 3.0
    assert np.isclose(result[0], 3.5)
    assert np.isclose(result[1], 3.0)
