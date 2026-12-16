# Источник данных

- Автор публикации: Soumik, профиль `jealousleopard` на Kaggle.
- Название: Goodreads-books.
- Страница: https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks
- Загрузка: https://www.kaggle.com/api/v1/datasets/download/jealousleopard/goodreadsbooks
- Получено: 12 ноября 2026 года.
- Оригинальный файл: `books.csv`, 11 127 записей и 12 столбцов.
- SHA-256: `38608249125de795a50a352c8cba7ccb4ee79d6a379628f6d100921faa6de14e`.
- Указанная лицензия набора: CC0 Public Domain. Каталог: https://openbigdata.org/resource/goodreads-books/

Файл сохранён без изменений. Столбец `  num_pages` имеет ведущие пробелы.
Четыре повреждённые записи восстанавливаются только при чтении в `bookscore/data.py`.
Подробности — `results/data_audit.json`. 81 строка без действительной цели исключается.
Обработанные данные содержат 11 046 записей. Год относится к изданию в записи,
не обязательно к первой публикации произведения. Дата загрузки не означает актуальность рейтингов.
Данные не обновляются в реальном времени и не получены через действующий API Goodreads.
