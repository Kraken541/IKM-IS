"""Воспроизводимый пайплайн обучения, кросс-валидации и оценки модели BookScore.

Запуск:
    python train.py
    python train.py --data data/books.csv --output .

Ключевые методологические гарантии:
1. Разделение train/test выполняется по группам произведений (``GroupShuffleSplit``),
   чтобы переиздания одной книги не попали одновременно в обучение и в тест.
2. Сравнение 6 моделей-кандидатов проходит на 5-блочной групповой
   кросс-валидации (``GroupKFold``) строго внутри ``train``.
3. Отложенная тестовая выборка (``test``) открывается ровно один раз — уже
   после окончательного выбора победителя — для честной итоговой оценки.
4. Важность признаков (``permutation_importance``) оценивается на первом
   валидационном фолде ``train``, а доверительный интервал MAE на тесте
   вычисляется групповым бутстрэпом.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from bookscore.data import INPUT_FIELDS, load_books, primary_author
from bookscore.modeling import candidates

ROOT: Path = Path(__file__).resolve().parent

# Константы эксперимента (зафиксированы для полной воспроизводимости)
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
BOOTSTRAP_ITERATIONS: int = 2000
MIN_RATING: float = 1.0
MAX_RATING: float = 5.0
RATING_BINS: list[float] = [0.99, 3.0, 3.5, 4.0, 4.5, 5.0]
RATING_BAND_LABELS: list[str] = ["1–3", "3–3.5", "3.5–4", "4–4.5", "4.5–5"]
SOURCE_URL: str = "https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks"

# Единая цветовая палитра для всех диагностических графиков
COLOR_PRIMARY: str = "#38745e"
COLOR_ACCENT: str = "#bd8154"
COLOR_BG: str = "#faf8f2"
COLOR_TEXT: str = "#24352e"


def metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Вычисляет основные метрики качества регрессии: MAE, MSE, RMSE и R².

    Args:
        y_true: Истинные значения рейтингов.
        y_pred: Предсказанные значения рейтингов.

    Returns:
        Словарь ``{"mae", "mse", "rmse", "r2"}``.
    """
    mse_val = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse_val,
        "rmse": float(np.sqrt(mse_val)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Сохраняет словарь в отформатированный UTF-8 JSON (запрещая NaN)."""
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(content, encoding="utf-8")


def setup_style() -> None:
    """Применяет единую визуальную тему matplotlib для всех графиков отчёта."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": COLOR_BG,
            "axes.facecolor": COLOR_BG,
            "axes.labelcolor": COLOR_TEXT,
            "text.color": COLOR_TEXT,
            "savefig.facecolor": COLOR_BG,
        }
    )


def save_plot(path: Path) -> None:
    """Сохраняет текущий график matplotlib в PNG и освобождает память фигуры."""
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def build_figures(
    train: pd.DataFrame,
    predictions: pd.DataFrame,
    cv_table: pd.DataFrame,
    rating_bins: pd.DataFrame,
    importance: pd.DataFrame,
    target_dir: Path,
) -> None:
    """Строит и сохраняет 6 диагностических графиков проекта.

    Создаваемые изображения:
    1. ``rating_distribution.png`` — гистограмма целевого рейтинга на train.
    2. ``feature_relationships.png`` — связь числа страниц и года издания с рейтингом.
    3. ``cv_comparison.png`` — сравнение моделей-кандидатов по MAE на 5-fold CV.
    4. ``test_diagnostics.png`` — «факт vs прогноз» и график остатков на test.
    5. ``error_by_rating.png`` — средняя ошибка MAE в разных диапазонах рейтинга.
    6. ``feature_importance.png`` — важность признаков методом перемешивания (permutation).

    Args:
        train: Обучающая выборка.
        predictions: Таблица предсказаний и ошибок на тестовой выборке.
        cv_table: Сводная таблица метрик кросс-валидации.
        rating_bins: Ошибки по диапазонам фактического рейтинга.
        importance: Таблица permutation importance.
        target_dir: Папка для сохранения PNG-файлов.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    # 1. Распределение целевой переменной в обучении
    plt.figure(figsize=(8, 4))
    plt.hist(train["average_rating"], bins=35, color=COLOR_PRIMARY, edgecolor=COLOR_BG)
    plt.title("Распределение рейтинга в обучающей выборке")
    plt.xlabel("Средний рейтинг")
    plt.ylabel("Число записей")
    save_plot(target_dir / "rating_distribution.png")

    # 2. Зависимость рейтинга от числа страниц (в лог-шкале) и года издания
    _, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column, label in zip(
        axes,
        ["num_pages", "publication_year"],
        ["Страницы", "Год издания"],
    ):
        ax.scatter(train[column], train["average_rating"], s=7, alpha=0.18, color=COLOR_PRIMARY)
        ax.set(xlabel=label, ylabel="Рейтинг")
    axes[0].set_xscale("log")
    save_plot(target_dir / "feature_relationships.png")

    # 3. Сравнение моделей по среднему MAE и разбросу (±std) на кросс-валидации
    plt.figure(figsize=(9, 4))
    ordered = cv_table.sort_values("mae_mean", ascending=False)
    plt.barh(
        ordered["model"],
        ordered["mae_mean"],
        xerr=ordered["mae_std"],
        color=COLOR_PRIMARY,
        capsize=4,
    )
    plt.xlabel("MAE, меньше лучше")
    plt.title("Сравнение моделей на пяти блоках CV")
    save_plot(target_dir / "cv_comparison.png")

    # 4. Диагностика на отложенном тесте: факт vs прогноз + график остатков
    _, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(
        predictions["actual"],
        predictions["predicted"],
        s=13,
        alpha=0.4,
        color=COLOR_PRIMARY,
    )
    axes[0].plot([MIN_RATING, MAX_RATING], [MIN_RATING, MAX_RATING], color=COLOR_ACCENT, linestyle="--")
    axes[0].set(
        xlabel="Фактический рейтинг",
        ylabel="Прогноз",
        title="Отложенный тест",
        xlim=(MIN_RATING, MAX_RATING),
        ylim=(MIN_RATING, MAX_RATING),
    )
    residuals = predictions["predicted"] - predictions["actual"]
    axes[1].scatter(predictions["predicted"], residuals, s=13, alpha=0.35, color=COLOR_PRIMARY)
    axes[1].axhline(0, color=COLOR_ACCENT, linestyle="--")
    axes[1].set(xlabel="Прогноз", ylabel="Прогноз минус факт", title="Остатки модели")
    save_plot(target_dir / "test_diagnostics.png")

    # 5. Ошибка по диапазонам рейтинга (показывает, где модели сложнее всего)
    plt.figure(figsize=(8, 4))
    plt.bar(rating_bins["rating_band"].astype(str), rating_bins["mae"], color=COLOR_ACCENT)
    plt.ylabel("MAE")
    plt.xlabel("Фактический рейтинг")
    plt.title("Ошибка на книгах с разным рейтингом")
    save_plot(target_dir / "error_by_rating.png")

    # 6. Важность признаков (на сколько растёт MAE при случайном перемешивании столбца)
    plt.figure(figsize=(8, 4))
    sorted_imp = importance.sort_values("importance")
    plt.barh(
        sorted_imp["feature"],
        sorted_imp["importance"],
        xerr=sorted_imp["std"],
        color=COLOR_PRIMARY,
        capsize=3,
    )
    plt.axvline(0, color=COLOR_ACCENT, linewidth=1)
    plt.xlabel("Увеличение MAE при перемешивании признака")
    plt.title("Важность признаков на обучающем OOF-блоке")
    save_plot(target_dir / "feature_importance.png")


def split_train_test_by_group(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Делит датасет на train (80%) и test (20%) без пересечения групп произведений.

    Args:
        df: Очищенный DataFrame с колонкой ``group``.

    Returns:
        Кортеж ``(train_df, test_df, индексы_тестовых_строк_в_df)``.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df["group"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Строгая проверка: ни одна группа произведений не попала в обе выборки сразу
    assert set(train_df["group"]).isdisjoint(test_df["group"])
    return train_df, test_df, test_idx


def evaluate_candidates_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: pd.Series,
    model_pool: dict[str, BaseEstimator],
) -> tuple[
    pd.DataFrame,
    list[dict[str, Any]],
    dict[str, np.ndarray],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Оценивает всех кандидатов на 5-блочной групповой кросс-валидации.

    Для каждой модели собирает пофолдовые метрики и Out-of-Fold (OOF)
    предсказания — прогнозы для каждого объекта, полученные моделью, которая
    не видела этот объект (и все его переиздания) при обучении.

    Args:
        X_train: Признаки обучающей выборки.
        y_train: Целевые рейтинги обучающей выборки.
        groups: Группы произведений для ``GroupKFold``.
        model_pool: Словарь моделей-кандидатов.

    Returns:
        Кортеж ``(таблица_сравнения, метрики_по_фолдам, словарь_oof, список_фолдов)``.
    """
    cv_splitter = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_folds = list(cv_splitter.split(X_train, y_train, groups))

    # Проверяем отсутствие пересечения групп внутри каждого фолда
    for fit_idx, val_idx in cv_folds:
        assert set(groups.iloc[fit_idx]).isdisjoint(groups.iloc[val_idx])

    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    oof_predictions: dict[str, np.ndarray] = {}

    for name, prototype in model_pool.items():
        print(f"CV: {name}", flush=True)
        fold_scores: list[dict[str, float]] = []
        oof = np.empty(len(X_train), dtype=float)

        for fold_num, (fit_idx, val_idx) in enumerate(cv_folds, start=1):
            fitted_model = clone(prototype).fit(X_train.iloc[fit_idx], y_train[fit_idx])
            val_pred = np.clip(fitted_model.predict(X_train.iloc[val_idx]), MIN_RATING, MAX_RATING)
            oof[val_idx] = val_pred

            score = metrics(y_train[val_idx], val_pred)
            fold_scores.append(score)
            fold_rows.append({"model": name, "fold": fold_num, **score})

        mae_values = [s["mae"] for s in fold_scores]
        summary_rows.append(
            {
                "model": name,
                "mae_mean": float(np.mean(mae_values)),
                "mae_std": float(np.std(mae_values, ddof=1)),
                "rmse_mean": float(np.mean([s["rmse"] for s in fold_scores])),
                "r2_mean": float(np.mean([s["r2"] for s in fold_scores])),
            }
        )
        oof_predictions[name] = oof
        print(
            f"  MAE={summary_rows[-1]['mae_mean']:.4f} +/- {summary_rows[-1]['mae_std']:.4f}",
            flush=True,
        )

    comparison = (
        pd.DataFrame(summary_rows)
        .sort_values(["mae_mean", "mae_std"])
        .reset_index(drop=True)
    )
    return comparison, fold_rows, oof_predictions, cv_folds


def compute_group_bootstrap_ci(
    predictions: pd.DataFrame,
    n_iterations: int = BOOTSTRAP_ITERATIONS,
    random_state: int = RANDOM_STATE,
) -> list[float]:
    """Оценивает 95% доверительный интервал MAE на тесте методом группового бутстрэпа.

    В отличие от обычного бутстрэпа по строкам, групповой бутстрэп случайно
    выбирает с возвращением целые произведения (``group``), не считая разные
    переиздания одной книги статистически независимыми.

    Args:
        predictions: Таблица предсказаний с колонками ``group`` и ``absolute_error``.
        n_iterations: Число бутстрэп-повторов.
        random_state: Зерно генератора случайных чисел.

    Returns:
        Список ``[нижняя_граница_2.5%, верхняя_граница_97.5%]``.
    """
    rng = np.random.default_rng(random_state)
    grouped_errors = predictions.groupby("group")["absolute_error"].agg(["sum", "count"])
    n_groups = len(grouped_errors)

    bootstrap_maes: list[float] = []
    for _ in range(n_iterations):
        sampled_indices = rng.integers(0, n_groups, size=n_groups)
        sampled = grouped_errors.iloc[sampled_indices]
        bootstrap_maes.append(float(sampled["sum"].sum() / sampled["count"].sum()))

    return [float(bound) for bound in np.quantile(bootstrap_maes, [0.025, 0.975])]


def build_demo_example(predictions: pd.DataFrame) -> dict[str, Any]:
    """Выбирает типичную книгу из теста для предзаполнения формы веб-интерфейса.

    Берётся книга на 25-м перцентиле по абсолютной ошибке, чтобы пользователь
    при открытии Gradio сразу видел реалистичный пример прогноза.
    """
    typical_row = predictions.sort_values("absolute_error").iloc[len(predictions) // 4]
    demo: dict[str, Any] = {}
    for field in INPUT_FIELDS:
        value = typical_row[field]
        if pd.isna(value):
            demo[field] = None
        elif field in ("num_pages", "publication_year"):
            demo[field] = int(value)
        else:
            demo[field] = str(value)

    demo["actual"] = float(typical_row["actual"])
    demo["predicted"] = float(typical_row["predicted"])
    return demo


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки для ``train.py``."""
    parser = argparse.ArgumentParser(description="Обучение и оценка модели BookScore.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/books.csv",
        help="Путь к исходному CSV-файлу Goodreads.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT,
        help="Корневая директория для сохранения models/ и results/.",
    )
    return parser.parse_args()


def main() -> None:
    """Выполняет полный цикл обучения, валидации, финального теста и сохранения артефактов."""
    args = parse_args()
    output_root = args.output.resolve()
    results_dir = output_root / "results"
    models_dir = output_root / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()

    # 1. Загрузка и аудит исходных данных
    df, audit = load_books(args.data)

    # 2. Честное групповое разбиение на train (80%) и отложенный test (20%).
    # Счётчики оценок/отзывов, ID и ISBN не используются — в X только поля до публикации.
    train, test, test_indices = split_train_test_by_group(df)
    X_train = train[INPUT_FIELDS]
    y_train = train["average_rating"].to_numpy()

    # 3. Кросс-валидация всех 6 моделей-кандидатов строго внутри train
    model_pool = candidates()
    comparison, fold_rows, oof_map, cv_folds = evaluate_candidates_cv(
        X_train=X_train,
        y_train=y_train,
        groups=train["group"],
        model_pool=model_pool,
    )
    best_model_name = str(comparison.iloc[0]["model"])

    # 4. Оценка важности признаков (permutation importance) на первом CV-фолде
    # Выполняется ДО обращения к test, чтобы не использовать тест для анализа признаков.
    first_fit_idx, first_val_idx = cv_folds[0]
    probe_model = clone(model_pool[best_model_name]).fit(
        X_train.iloc[first_fit_idx],
        y_train[first_fit_idx],
    )
    perm = permutation_importance(
        probe_model,
        X_train.iloc[first_val_idx],
        y_train[first_val_idx],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=2,
    )
    importance = pd.DataFrame(
        {
            "feature": INPUT_FIELDS,
            "importance": perm.importances_mean,
            "std": perm.importances_std,
        }
    )

    # 5. Финальное обучение победившей модели на всём train и расчёт радиуса разброса (80% OOF)
    final_model = clone(model_pool[best_model_name]).fit(X_train, y_train)
    oof_abs_errors = np.abs(y_train - oof_map[best_model_name])
    error_radius_q80 = float(np.quantile(oof_abs_errors, 0.8))

    # 6. Единственная итоговая проверка на отложенном test + сравнение с простым средним
    test_pred = np.clip(final_model.predict(test[INPUT_FIELDS]), MIN_RATING, MAX_RATING)
    test_metrics = metrics(test["average_rating"], test_pred)

    baseline_pred = np.repeat(float(y_train.mean()), len(test))
    baseline_metrics = metrics(test["average_rating"], baseline_pred)

    # 7. Детальный анализ ошибок: по диапазонам рейтинга и по известности автора
    predictions = test[["bookID", "group"] + INPUT_FIELDS].copy()
    predictions["actual"] = test["average_rating"]
    predictions["predicted"] = test_pred
    predictions["absolute_error"] = np.abs(test_pred - test["average_rating"])

    known_authors = sorted(set(train["authors"].map(primary_author)))
    predictions["known_author"] = test["authors"].map(primary_author).isin(known_authors)
    predictions["rating_band"] = pd.cut(
        predictions["actual"],
        bins=RATING_BINS,
        labels=RATING_BAND_LABELS,
        include_lowest=True,
    )

    rating_bins = (
        predictions.groupby("rating_band", observed=True)
        .agg(count=("actual", "size"), mae=("absolute_error", "mean"))
        .reset_index()
    )
    error_by_author = (
        predictions.groupby("known_author")
        .agg(count=("actual", "size"), mae=("absolute_error", "mean"))
        .reset_index()
    )
    bootstrap_ci = compute_group_bootstrap_ci(predictions)
    demo_example = build_demo_example(predictions)

    # 8. Сборка метаданных, сохранение модели, таблиц и диагностических графиков
    test_abs_errors = np.abs(test_pred - test["average_rating"].to_numpy())
    mae_improvement_pct = float(
        100.0 * (baseline_metrics["mae"] - test_metrics["mae"]) / baseline_metrics["mae"]
    )

    metadata: dict[str, Any] = {
        "best_model": best_model_name,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_metrics,
        "mae_improvement_percent": mae_improvement_pct,
        "mae_group_bootstrap_95": bootstrap_ci,
        "oof_error_q80": error_radius_q80,
        "test_range_coverage": float(np.mean(test_abs_errors <= error_radius_q80)),
        "within_half_point": float(np.mean(test_abs_errors <= 0.5)),
        "known_authors": known_authors,
        "known_languages": sorted(set(train["language_code"])),
        "training_year_range": [
            float(train["publication_year"].min()),
            float(train["publication_year"].max()),
        ],
        "train_rows": len(train),
        "test_rows": len(test),
        "train_groups": int(train["group"].nunique()),
        "test_groups": int(test["group"].nunique()),
        "group_overlap": 0,
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "features": INPUT_FIELDS,
        "target": "average_rating",
        "demo": demo_example,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "data_audit": audit,
        "cv_results": comparison.to_dict(orient="records"),
        "error_by_rating": json.loads(rating_bins.to_json(orient="records")),
        "error_by_known_author": json.loads(error_by_author.to_json(orient="records")),
        "runtime_seconds": round(time.time() - started_at, 2),
        "source": SOURCE_URL,
    }

    bundle = {"pipeline": final_model, "metadata": metadata}
    joblib.dump(bundle, models_dir / "bookscore.joblib", compress=3)

    save_json(results_dir / "metrics.json", metadata)
    save_json(results_dir / "data_audit.json", audit)
    pd.DataFrame(fold_rows).to_csv(results_dir / "cv_folds.csv", index=False)
    comparison.to_csv(results_dir / "cv_comparison.csv", index=False)
    predictions.to_csv(results_dir / "test_predictions.csv", index=False)
    predictions.nlargest(20, "absolute_error").to_csv(
        results_dir / "largest_errors.csv", index=False
    )
    importance.to_csv(results_dir / "feature_importance.csv", index=False)
    rating_bins.to_csv(results_dir / "errors_by_rating.csv", index=False)

    # Манифест разбиения позволяет воспроизвести и проверить отсутствие утечки групп
    split_manifest = df[["bookID", "group"]].copy()
    split_manifest["split"] = "train"
    split_manifest.loc[test_indices, "split"] = "test"
    split_manifest.to_csv(results_dir / "split_manifest.csv", index=False)

    build_figures(
        train=train,
        predictions=predictions,
        cv_table=comparison,
        rating_bins=rating_bins,
        importance=importance,
        target_dir=results_dir / "figures",
    )

    summary = (
        f"Лучшая модель: {best_model_name}\n"
        f"Test MAE: {test_metrics['mae']:.4f}; "
        f"RMSE: {test_metrics['rmse']:.4f}; "
        f"R2: {test_metrics['r2']:.4f}\n"
        f"MAE среднего: {baseline_metrics['mae']:.4f}\n"
        f"Самые сложные диапазоны:\n"
        f"{rating_bins.sort_values('mae', ascending=False).to_string(index=False)}"
    )
    (results_dir / "training_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    print(
        f"Модель и результаты: {output_root}\nВремя: {time.time() - started_at:.1f} с",
        flush=True,
    )


if __name__ == "__main__":
    main()
