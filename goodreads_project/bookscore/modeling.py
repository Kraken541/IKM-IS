"""Генерация признаков, предобработка и модели-кандидаты внутри sklearn Pipeline.

Все обучаемые преобразования (заполнение пропусков, стандартизация,
One-Hot кодирование, TF-IDF векторизация) инкапсулированы в ``Pipeline`` и
``ColumnTransformer``, благодаря чему параметры всегда оцениваются строго на
тренировочном фолде и не допускают утечки данных (data leakage).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import primary_author

# Приведение диалектных кодов английского языка к единому коду "eng"
ENGLISH_LANGUAGE_ALIASES: dict[str, str] = {
    "en-us": "eng",
    "en-gb": "eng",
    "en-ca": "eng",
}

NUMERIC_FEATURES: list[str] = ["log_pages", "publication_year", "author_count"]
CATEGORICAL_FEATURES: list[str] = ["primary_author", "publisher", "language_code"]
TEXT_FEATURE: str = "title"

RIDGE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0)
RANDOM_STATE: int = 42


class BookFeatures(TransformerMixin, BaseEstimator):
    """Трансформер инженерии признаков (Feature Engineering) для записей о книгах.

    Не содержит обучаемых параметров (``fit`` ничего не запоминает), поэтому
    безопасно работает в начале ``Pipeline`` и одинаково преобразует как
    обучающую выборку, так и одиночный запрос из веб-интерфейса.

    Создаваемые и очищаемые признаки:
    - ``primary_author`` — нормализованный первый автор книги;
    - ``language_code`` — унифицированный код языка (``en-us/en-gb/en-ca -> eng``);
    - ``publisher`` — нормализованное издательство (пустое -> ``"unknown"``);
    - ``title`` — очищенное название книги (пустое -> ``"unknown"``);
    - ``log_pages`` — ``log(1 + num_pages)`` для сглаживания длинного хвоста страниц;
    - ``author_count`` — число авторов (по количеству разделителей ``/``).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> BookFeatures:
        """Не требует обучения, возвращает ``self`` по контракту scikit-learn."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Вычисляет производные признаки из сырых полей книги.

        Args:
            X: DataFrame с колонками ``INPUT_FIELDS``.

        Returns:
            Копия DataFrame с добавленными и нормализованными признаками.
        """
        result = X.copy()
        result["primary_author"] = result["authors"].map(primary_author)
        result["language_code"] = (
            result["language_code"].str.lower().replace(ENGLISH_LANGUAGE_ALIASES)
        )
        result["publisher"] = (
            result["publisher"].str.lower().str.strip().replace("", "unknown")
        )
        result["title"] = result["title"].fillna("").replace("", "unknown")
        # Логарифмирование сглаживает сильную правую асимметрию числа страниц
        result["log_pages"] = np.log1p(pd.to_numeric(result["num_pages"], errors="coerce"))
        result["author_count"] = result["authors"].str.count("/") + 1
        return result


class AuthorMeanRegressor(RegressorMixin, BaseEstimator):
    """Собственная эвристическая модель: сглаженный средний рейтинг автора.

    Реализует байесовское сглаживание (empirical Bayes / target smoothing):

        y_hat(author) = (sum_ratings + strength * global_mean) / (count + strength)

    Если у автора много книг в обучении, прогноз близок к его собственному
    среднему рейтингу. Если книг мало или автор новый, прогноз плавно
    притягивается к общему среднему рейтингу ``global_mean_``, защищая модель
    от переобучения на редких авторах.

    Args:
        strength: Сила притяжения к общему среднему (эквивалент числа
            «виртуальных» книг со средним рейтингом).
    """

    def __init__(self, strength: float = 5.0) -> None:
        self.strength = strength

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> AuthorMeanRegressor:
        """Вычисляет общий средний рейтинг и сглаженные средние по авторам.

        Args:
            X: DataFrame с колонкой ``authors``.
            y: Вектор истинных рейтингов книг.

        Returns:
            Обученный экземпляр ``self``.
        """
        frame = pd.DataFrame(
            {
                "author": X["authors"].map(primary_author).to_numpy(),
                "y": np.asarray(y, dtype=float),
            }
        )
        self.global_mean_: float = float(frame["y"].mean())
        author_stats = frame.groupby("author")["y"].agg(["sum", "count"])
        smoothed = (
            (author_stats["sum"] + self.strength * self.global_mean_)
            / (author_stats["count"] + self.strength)
        )
        self.author_means_: dict[str, float] = smoothed.to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Возвращает сглаженный рейтинг автора (или общее среднее для нового автора).

        Args:
            X: DataFrame с колонкой ``authors``.

        Returns:
            Одномерный numpy-массив предсказанных рейтингов.
        """
        return (
            X["authors"]
            .map(primary_author)
            .map(self.author_means_)
            .fillna(self.global_mean_)
            .to_numpy()
        )


def preprocessor(include_text: bool = True) -> ColumnTransformer:
    """Создаёт ``ColumnTransformer`` для раздельной обработки разных типов признаков.

    Схема предобработки:
    1. Числовые признаки (``log_pages``, ``publication_year``, ``author_count``):
       заполнение пропусков медианой + бинарный индикатор факта пропуска
       (``add_indicator=True``) + стандартизация ``StandardScaler``.
    2. Категориальные признаки (``primary_author``, ``publisher``, ``language_code``):
       ``OneHotEncoder`` с игнорированием неизвестных категорий и объединением
       редких категорий (встречающихся реже 3 раз) в одну группу.
    3. Текстовый признак (``title``, опционально):
       ``TfidfVectorizer`` по 1–2-граммам (до 4000 термов, ``sublinear_tf=True``).

    Args:
        include_text: Включать ли ветку TF-IDF по названию книги. Для линейных
            моделей (Ridge) текст полезен, а для деревьев (ExtraTrees) тысячи
            разреженных TF-IDF столбцов резко замедляют обучение и ухудшают качество.

    Returns:
        Настроенный объект ``ColumnTransformer``.
    """
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )

    transformers: list[tuple[str, Any, Any]] = [
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        (
            "category",
            OneHotEncoder(handle_unknown="ignore", min_frequency=3),
            CATEGORICAL_FEATURES,
        ),
    ]

    if include_text:
        title_vectorizer = TfidfVectorizer(
            max_features=4000,
            min_df=3,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        transformers.append(("title", title_vectorizer, TEXT_FEATURE))

    return ColumnTransformer(transformers, sparse_threshold=1.0)


def candidates() -> dict[str, BaseEstimator]:
    """Возвращает словарь всех моделей-кандидатов для честного сравнения на CV.

    Набор кандидатов выстроен от простого к сложному:
    - ``Mean baseline`` — константный прогноз среднего рейтинга (нижняя планка);
    - ``Author mean`` — эвристика сглаженного среднего по автору;
    - ``Ridge alpha=1 / 10 / 100`` — линейная регрессия с L2-регуляризацией
      на числовых, категориальных и текстовых (TF-IDF) признаках;
    - ``ExtraTrees`` — нелинейный ансамбль рандомизированных деревьев решений.

    Returns:
        Словарь ``{название_модели: необученный_оценщик_или_Pipeline}``.
    """
    models: dict[str, BaseEstimator] = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Author mean": AuthorMeanRegressor(),
    }

    for alpha in RIDGE_ALPHAS:
        models[f"Ridge alpha={alpha:g}"] = Pipeline(
            [
                ("features", BookFeatures()),
                ("prepare", preprocessor(include_text=True)),
                # solver="lsqr" эффективно работает с большими разреженными матрицами
                ("model", Ridge(alpha=alpha, solver="lsqr")),
            ]
        )

    models["ExtraTrees"] = Pipeline(
        [
            ("features", BookFeatures()),
            ("prepare", preprocessor(include_text=False)),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=160,
                    min_samples_leaf=3,
                    max_features=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
            ),
        ]
    )

    return models
