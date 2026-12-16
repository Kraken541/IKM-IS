# Соответствие практикам 7–11

| Требование | Реализация / доказательство |
|---|---|
| 7: тема и данные | README.md, data/books.csv, data/SOURCE.md |
| 7: Python 3.10 | results/metrics.json: versions, results/clean_environment.txt |
| 7: структура и Git | папки проекта, локальная история Git |
| 7: README с целью и источником | README.md |
| 8: train.py и комментарии X/y | train.py |
| 8: категории в числа | OneHotEncoder внутри ColumnTransformer |
| 8: масштабирование | SimpleImputer + StandardScaler внутри Pipeline |
| 8: обучающая и отложенная части | GroupShuffleSplit, results/split_manifest.csv |
| 8: два разных подхода | собственная AuthorMeanRegressor, Ridge, ExtraTrees, baseline |
| 8: кросс-валидация | GroupKFold(5), results/cv_folds.csv |
| 8: ошибки и метрики | MAE, MSE, RMSE, R², results/metrics.json |
| 8: графики паттернов ошибок | results/figures/test_diagnostics.png, error_by_rating.png |
| 8: финальный отбор | минимальный средний CV MAE, при равенстве меньший std |
| 8: сохранение модели | models/bookscore.joblib, включая весь конвейер |
| 8: понятный итоговый вывод | results/training_summary.txt, results/training.log |
| 9: работающий веб-интерфейс | app.py, три вкладки Gradio |
| 9: неверный ввод | bookscore/predict.py, параметризованные тесты, UI-ошибка |
| 10: зависимости | requirements.txt, requirements-lock.txt |
| 10: три обязательных теста | tests/test_basic.py: первые три функции |
| 10: запуск с нуля | results/clean_environment.txt |
| 11: отчёт с обязательными разделами | docs/Goodreads_Report.docx, .pdf |
| 11: презентация, семь слайдов | docs/Goodreads_Presentation.pptx, .pdf |
| 11: два примера | обычный и пограничный пример в интерфейсе и DEFENSE.md |
| 11: выступление и ответы | docs/DEFENSE.md, заметки докладчика в презентации |

Блоки ЭС 1–4 и МО 1–6 являются отдельными контрольными точками и не подменяются данным проектом.
Дерево решений в отчёте описывает логику обработки запроса. Победившая ML-модель — Ridge,
поэтому она не представлена как дерево классификации. База знаний раскрыта как схема данных,
конвейер признаков и обученные параметры, с явным отличием от продукционных правил ЭС.
