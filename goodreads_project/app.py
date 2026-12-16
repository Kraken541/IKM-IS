"""Локальный веб-интерфейс BookScore на базе Gradio.

Запуск:
    python app.py
    python app.py --host 127.0.0.1 --port 7860

Приложение работает полностью локально с предсохранённой моделью
``models/bookscore.joblib`` и не отправляет введённые данные во внешние сервисы.
"""

from __future__ import annotations

import argparse
import html
import os
from typing import Any

# Отключаем встроенную телеметрию Gradio для локальной работы без сети
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr

from bookscore.predict import ROOT, load_bundle, predict_details

LANGUAGE_CHOICES: list[str] = [
    "eng",
    "en-US",
    "en-GB",
    "spa",
    "fre",
    "ger",
    "rus",
    "jpn",
    "mul",
]

CSS = """
.gradio-container {
    max-width: 1180px !important;
    background: #faf8f2 !important;
    color: #223c31 !important;
}
body {
    background: #faf8f2 !important;
}
.hero {
    padding: 24px 4px 12px;
}
.eyebrow {
    font-size: 12px;
    letter-spacing: 0.16em;
    color: #557663;
    font-weight: 700;
}
.hero h1 {
    font-family: Georgia, serif;
    font-size: 48px;
    line-height: 1.08;
    margin: 10px 0 12px;
    color: #233e31;
}
.hero p {
    font-size: 16px;
    max-width: 760px;
    color: #5d6b61;
    line-height: 1.55;
}
.rating-box {
    background: #e9efe7;
    border: 1px solid #cbd9cc;
    border-radius: 16px;
    padding: 28px;
    min-height: 260px;
}
.rating-box .big {
    font-family: Georgia, serif;
    font-size: 76px;
    line-height: 1.15;
    color: #244a36;
    margin: 10px 0;
}
.rating-box .muted {
    font-size: 14px;
    color: #536959;
    line-height: 1.6;
}
.rating-box h3 {
    font-size: 16px !important;
    margin: 0 !important;
    color: #244a36;
}
.rating-box .range {
    margin-top: 18px;
    padding-top: 15px;
    border-top: 1px solid #bdcdbf;
    font-size: 15px;
    color: #344f3e;
}
.primary {
    background: #2e6249 !important;
    border-color: #2e6249 !important;
    color: white !important;
}
footer {
    display: none !important;
}
.footnote {
    font-size: 12px;
    color: #68776c;
    margin: 20px 4px;
}
@media (max-width: 640px) {
    .hero h1 { font-size: 36px; }
    .rating-box .big { font-size: 60px; }
}
"""

HERO_HTML = """
<div class="hero">
  <div class="eyebrow">BOOKSCORE / ИНТЕЛЛЕКТУАЛЬНЫЕ СИСТЕМЫ</div>
  <h1>Как читатели оценят книгу?</h1>
  <p>Прогноз среднего рейтинга Goodreads по сведениям об издании.
  Введите характеристики книги и получите оценку с ориентиром разброса.</p>
</div>
"""

INITIAL_RESULT_HTML = """
<div class="rating-box">
  <h3>Прогноз среднего рейтинга</h3>
  <div class="big">—<span style="font-size:26px"> / 5</span></div>
  <div class="muted">Нажмите «Рассчитать рейтинг»,<br>чтобы получить результат.</div>
</div>
"""

FOOTNOTE_HTML = (
    '<div class="footnote">BookScore · Учебная модель · Прогноз приблизительный · '
    "Данные формы не отправляются в Goodreads</div>"
)

ABOUT_PROJECT_MD = """### Задача и ограничения
Учебный прототип регрессии для дисциплины «Интеллектуальные системы», практики 7–11.

**Вход:** название, автор, число страниц, год издания, язык, издательство. **Выход:** число от 1 до 5.

Прототип оценивает средний рейтинг из исторического снимка Goodreads. Он не прогнозирует изменение рейтинга по времени и не оценивает литературную ценность. Для неизвестного автора выводится предупреждение.

В датасете нет надёжных жанров и аннотаций. Счётчики голосов и отзывов исключены из признаков. ISBN и ID также не используются.

Источник: [Goodreads-books, Soumik / jealousleopard](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks). Данные включены в проект для воспроизведения эксперимента.

После установки зависимостей приложение работает локально с сохранённой моделью. Повторное обучение для каждого прогноза не требуется.
"""


def result_html(details: dict[str, Any]) -> str:
    """Формирует HTML-карточку с прогнозируемым рейтингом и ориентиром разброса.

    Args:
        details: Словарь, возвращаемый функцией ``bookscore.predict.predict_details``.

    Returns:
        Готовый HTML-фрагмент для блока вывода Gradio.
    """
    return f"""
<div class="rating-box">
  <h3>Прогноз среднего рейтинга</h3>
  <div class="big">
    {details['rating']:.2f}<span style="font-size:26px;color:#637c69"> / 5</span>
  </div>
  <div class="muted">
    Оценка модели по характеристикам книги.<br>
    Фактический рейтинг читателей может отличаться.
  </div>
  <div class="range">
    Ориентир разброса: <b>{details['range_low']:.2f}–{details['range_high']:.2f}</b>
  </div>
  <div class="muted">
    Такой радиус покрывает 80% ошибок на обучающей кросс-валидации.
    Это не гарантия для отдельной книги.
  </div>
</div>
"""


def predict_ui(
    title: Any,
    authors: Any,
    pages: Any,
    year: Any,
    language: Any,
    publisher: Any,
) -> tuple[str, str]:
    """Обработчик нажатия кнопки «Рассчитать рейтинг» в интерфейсе Gradio.

    Выполняет валидацию и инференс через единый модуль ``bookscore.predict``,
    безопасно экранирует текст ошибки валидации и собирает предупреждения.

    Returns:
        Кортеж ``(html_карточка_результата, markdown_предупреждений)``.
    """
    try:
        result = predict_details(title, authors, pages, year, language, publisher)
    except ValueError as exc:
        error_card = (
            '<div class="rating-box">'
            "<h3>Проверьте введённые данные</h3>"
            f"<p>{html.escape(str(exc))}</p>"
            "</div>"
        )
        return error_card, "Исправьте поле и повторите прогноз."

    warnings_text = "\n\n".join(f"⚠ {message}" for message in result["warnings"])
    default_note = (
        "Автор и год находятся в области, представленной в обучении. "
        "Это всё равно приблизительная оценка."
    )
    return result_html(result), warnings_text or default_note


def _format_quality_summary(metadata: dict[str, Any]) -> str:
    """Формирует Markdown-описание метрик модели для вкладки «Качество модели»."""
    test_m = metadata["test_metrics"]
    baseline_mae = metadata["baseline_test_metrics"]["mae"]
    return (
        f"### Результат на {metadata['test_rows']:,} отложенных записях\n"
        f"Модель: **{metadata['best_model']}**. "
        f"MAE **{test_m['mae']:.3f}** балла, "
        f"RMSE **{test_m['rmse']:.3f}**, "
        f"R² **{test_m['r2']:.3f}**.\n\n"
        f"MAE простого среднего: **{baseline_mae:.3f}**. "
        f"Улучшение: **{metadata['mae_improvement_percent']:.1f}%**.\n\n"
        "Выбор модели: 5 блоков GroupKFold внутри train. Отложенный test не "
        "участвует в настройке. Похожие издания объединены эвристикой "
        "названия и первого автора."
    )


def build_app() -> gr.Blocks:
    """Собирает три вкладки Gradio-приложения: «Прогноз», «Качество модели», «О проекте»."""
    metadata = load_bundle()["metadata"]
    demo = metadata["demo"]

    examples = [
        [demo[feature] for feature in metadata["features"]],
        ["A New Journey", "New Author", 240, 2026, "eng", "Independent Press"],
    ]

    theme = gr.themes.Soft(primary_hue="green", neutral_hue="stone")
    with gr.Blocks(title="BookScore · Goodreads", theme=theme, css=CSS) as app:
        gr.HTML(HERO_HTML)

        # Вкладка 1: интерактивная форма оценки книги
        with gr.Tab("Прогноз"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=6):
                    title_input = gr.Textbox(
                        label="Название книги",
                        value=demo["title"],
                        max_lines=2,
                    )
                    author_input = gr.Textbox(
                        label="Автор",
                        value=demo["authors"],
                        info="Нескольких авторов разделяйте символом /",
                    )
                    with gr.Row():
                        pages_input = gr.Number(
                            label="Количество страниц",
                            value=demo["num_pages"],
                            precision=0,
                        )
                        year_input = gr.Number(
                            label="Год этого издания",
                            value=demo["publication_year"],
                            precision=0,
                        )
                    with gr.Row():
                        language_input = gr.Dropdown(
                            choices=LANGUAGE_CHOICES,
                            value=demo["language_code"],
                            allow_custom_value=True,
                            label="Код языка",
                        )
                        publisher_input = gr.Textbox(
                            label="Издательство",
                            value=demo["publisher"],
                        )
                    predict_button = gr.Button("Рассчитать рейтинг", variant="primary")
                    gr.Markdown(
                        "Страницы, год и издательство можно оставить пустыми. "
                        "Название, автор и язык обязательны."
                    )

                with gr.Column(scale=5):
                    output_html = gr.HTML(INITIAL_RESULT_HTML)
                    warning_md = gr.Markdown("")

            form_inputs = [
                title_input,
                author_input,
                pages_input,
                year_input,
                language_input,
                publisher_input,
            ]
            predict_button.click(
                predict_ui,
                inputs=form_inputs,
                outputs=[output_html, warning_md],
                api_name="predict",
            )
            gr.Examples(
                examples=examples,
                inputs=form_inputs,
                label="Примеры: обычное издание и новый автор",
            )

        # Вкладка 2: сводка метрик и диагностические графики
        with gr.Tab("Качество модели"):
            gr.Markdown(_format_quality_summary(metadata))
            with gr.Row():
                gr.Image(
                    value=str(ROOT / "results/figures/cv_comparison.png"),
                    label="Сравнение на CV",
                    interactive=False,
                )
                gr.Image(
                    value=str(ROOT / "results/figures/test_diagnostics.png"),
                    label="Диагностика на test",
                    interactive=False,
                )
            gr.Markdown(
                "Рейтинг большинства книг близок к четырём баллам. Низкие и "
                "очень высокие рейтинги прогнозировать сложнее. Снимок данных "
                "исторический, поэтому качество для новых книг и авторов может отличаться."
            )

        # Вкладка 3: описание постановки задачи и ограничений
        with gr.Tab("О проекте"):
            gr.Markdown(ABOUT_PROJECT_MD)

        gr.HTML(FOOTNOTE_HTML)

    return app


def parse_args() -> argparse.Namespace:
    """Разбирает параметры запуска локального веб-сервера."""
    parser = argparse.ArgumentParser(description="Локальный веб-интерфейс BookScore (Gradio).")
    parser.add_argument("--host", default="127.0.0.1", help="Хост сервера (по умолчанию 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Порт сервера (по умолчанию 7860).")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    build_app().launch(
        server_name=cli_args.host,
        server_port=cli_args.port,
        share=False,
        inbrowser=False,
    )
