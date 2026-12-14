# Ассистент по настольным играм · КТ3

## Проверка готового прогона

Из папки `project/` можно пересчитать метрики по предварительным оценкам на 100 вопросах без вызовов API.

```bash
uv run python -m app.main report evaluation/runs/baseline.json --ratings evaluation/runs/baseline-ai-ratings.json
```

Для ручной проверки убери `--ratings` и путь к оценкам. Заполни поля M01 и M05 в созданном рядом с прогоном файле `baseline-ratings.json`. Укажи 1 за верный результат или 0 за ошибку. Повторный запуск прочитает сохранённые оценки и выведет метрики.

## Как повторить

Команды выполняются из `project/`. Установи зависимости через `uv sync --frozen` с Python 3.11+. Для чтения фото нужен Swift с Apple Vision на macOS или Tesseract с языками `rus` и `eng`. В сохранённом прогоне использовали Apple Vision. С другим OCR результаты могут отличаться.

```bash
# Без API. Полный baseline, затем те же пять вопросов, что у агента
uv run python -m app.main traces --system baseline
uv run python -m app.main traces --system baseline --ids 002 003 026 053 055

uv run pytest -q
```

Команда `traces` сохраняет JSON в `.local/runs/`. В нём есть версия набора и базы (SHA-256), ID примеров, шаги, ответы, длительность и расходы. Время вопроса считаем от вызова `ask` до возврата результата. P50 и P95 — значения на позициях 50 и 95 в упорядоченном списке из 100 замеров. В общее время прогона входит запись JSON. Загрузку индекса в замер не включаем.

## Проверка качества

В `evaluation/runs/baseline-judge-pilot.json` сохранены пять оценок GPT-5.4 до правки промпта. Для M02 код проверяет наличие всех эталонных страниц каждого документа. Если в CSV приведены и печатная, и PDF-нумерация, берём PDF.

Для оценки M01 запускаем судью по сохранённому JSON. Эталон, вопрос, историю, фото и текст правил передаём отдельно от проверяемого ответа. При неверном действии M01 уже равна нулю. На baseline из 100 примеров осталось 66 запросов к судье. Отказы проверяем отдельно по M05.

```bash
# Проверить входы и вывести автоматические метрики без ключа и запросов в сеть
uv run python -m evaluation.judge evaluation/runs/baseline.json
uv run python -m evaluation.judge evaluation/runs/dune.json

# Подготовить JSON для ручной калибровки
uv run python -m evaluation.calibrate evaluation/runs/baseline.json
```

С `--execute` судья обращается к платному API Polza, выводит метрики в терминал и сохраняет их вместе с оценками в JSON. Для полного baseline это `evaluation/runs/baseline-judge-all.json`. Пока есть непроверенные примеры, вместо итогового процента выводится их количество. При повторном запуске готовые оценки пропускаются. Если промпт изменился, задай другое имя JSON через `--output`.

Для калибровки выставь M01 на 50 примерах в `evaluation/runs/baseline-calibration-ratings.json`. Сначала сравниваем оценки на `tune`, после фиксации промпта — на `check`.

```bash
# Платный прогон 30 примеров для настройки
uv run python -m evaluation.judge evaluation/runs/baseline.json --split tune --execute

# Сравнить оценки локально
uv run python -m evaluation.calibrate evaluation/runs/baseline.json --human evaluation/runs/baseline-calibration-ratings.json --judge evaluation/runs/baseline-judge-tune.json --split tune
```

Для проверки на 20 примерах замени `tune` на `check` в обеих командах и имени файла. Для полного прогона убери `--split tune`. Для отдельной выборки вместо него укажи `--ids` и номера вопросов.

## Агент для «Дюны»

Для вызовов Polza нужен `POLZA_API_KEY` в `.env` по образцу `.env.example`. Индексация и запросы к моделям оплачиваются отдельно. [Сохранённые ответы](evaluation/runs/dune.json) можно посмотреть без ключа.

```bash
# Локально, без ключа
uv run python -m app.main symbols 'скрещённые мечи' --edition uprising
uv run python -m app.main search 'стоимость ячейки' --edition uprising --base-only

# Через Polza, с оплатой по тарифу API
uv run python -m app.main index
uv run python -m app.main ask 'Как работает кольцо с печаткой?' --edition imperium
uv run python -m app.main ask 'Что даёт эта карта при отправке агента?' --edition uprising --photo ../photo/query_1.jpeg
uv run python -m app.main traces --system agent
```

Индекс Qdrant хранится в `.local/qdrant/`. Повторный запуск пропускает готовые фрагменты. Поиск правил объединяет BM25 и векторы, справочник символов ищет по названию и описанию. Флаг `--lexical` у `ask` и `traces` отключает векторный поиск. Модель всё равно вызывается.

`--base-only` исключает дополнения. Для явного выбора повторяй `--expansion` со значениями `bloodlines`, `rise_of_ix` или `immortality`. Без этих флагов состав дополнений неизвестен. Число игроков задаётся через `--players`.

Открытые вопросы перечислены в [dune_traces.json](evaluation/dune_traces.json). Для одного сценария используй `traces --ids 053`. В `.local/runs/` сохраняются ответы, источники, шаги, промпты, версии данных, время и расходы по ответам API. Если стоимость вызова неизвестна, итог равен `null`. Прогон не выставляет оценки за смысл ответа.

На вопрос отводится 30 секунд, до 8 вызовов модели с учётом чтения фото и до 12 попыток вызова инструментов. Тайм-аут инструмента — 6 секунд, при временном сбое допускается один повтор. Редакцию и историю для прогона передаёт сценарий. Сессии между запусками CLI не сохраняются.
