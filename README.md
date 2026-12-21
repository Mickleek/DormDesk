# DormDesk — распределение заявок общежития

[![DormDesk CI](https://github.com/Mickleek/DormDesk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mickleek/DormDesk/actions/workflows/ci.yml)

Диспетчер получает короткое сообщение на русском и выбирает электрика, сантехника, сетевого администратора или мастера по мебели, окнам и дверям. Сервис предлагает одну службу и показывает оценку класса. Назначение подтверждает диспетчер. Вариант В, локальная ML-модель на CPU.

[Паспорт](project_passport.md) · [Сценарий защиты](defense.md) · [Правила разметки](eval/README.md) · [Код DAG](dags/dormdesk.py)

**Посмотреть за минуту.** Откройте `demo.html` из распакованного архива в браузере. Введите заявку или выберите «Две темы». Обе модели считают прогноз по экспортированным весам на устройстве. Страница работает без интернета, Python и API. Ввод не записывается. Для проверки сервисных логов используйте FastAPI отдельно.

## Что удалось проверить

| Версия | Признаки и регуляризация | Верно | Accuracy | Macro-F1 | Решение |
|---|---|---:|---:|---:|---|
| [0.1.0, baseline](artifacts/baseline/report.json) | Слова, C = 1 | 8/16 | 50% | 0,4929 | Блокировка |
| [1.0.0, previous](artifacts/previous/report.json) | Символы 2–4, C = 4 | 13/16 | 81,25% | 0,8161 | Резерв |
| [1.1.0, candidate](artifacts/candidate/report.json) | Символы 3–5, C = 8 | 13/16 | 81,25% | 0,8161 | Выпуск |

У всех версий 4 отказа из 4 невалидных входов. Их не включаем в accuracy. До обучения в коммите `566f340` зафиксированы [порог выпуска](eval/policy_v1.json) и разделение наборов. На 16 валидных заявках допускаем максимум три ошибки, recall каждой службы должен быть не ниже 50%. Выбор 1.1.0 при равенстве с 1.0.0 объясняется чуть меньшим локальным файлом. Превосходство над резервом по точности не установлено.

Локально проверены обучение, блокировка, MLflow, Airflow через `dag.test()`, HTTP, откат и [22 теста](artifacts/pytest.txt). В [журнале](artifacts/requests.jsonl) 54 запроса. [Проверка Docker](artifacts/docker.json) прошла для всех трёх запусков, включая откат.

В [первом запуске GitHub Actions](https://github.com/Mickleek/DormDesk/actions/runs/50859325906) на Ubuntu прошли 22 теста. Проверка заблокировала baseline с кодом 2, допустила обе рабочие версии и подтвердила откат в Docker. [Протокол CI](artifacts/github-actions.json) содержит результаты шагов и ответы контейнера.

## 1. Получение кода и установка

Для клонирования [приватного репозитория](https://github.com/Mickleek/DormDesk) нужен доступ с вашего аккаунта GitHub.

```powershell
git clone https://github.com/Mickleek/DormDesk.git
cd DormDesk
python -m scripts.proof check
```

Для автономной проверки в архиве есть готовый каталог `DormDesk` и файл `DormDesk.bundle` с историей Git. Можно работать сразу в каталоге. Для чистого клонирования из папки с bundle выполните

```powershell
git clone DormDesk.bundle DormDesk-clean
cd DormDesk-clean
git log -1 --oneline
python -m scripts.proof check
```

Последняя команда проверяет сохранённые результаты без установки пакетов. Она сверяет контрольные суммы, пороги, ID запусков, целостность отчётов, связь логов с версиями и состояния DAG. При отсутствии `artifacts/docker.json` она явно сообщает об этом. Свежий прогон создаёт новые идентификаторы.

Для обучения нужны 64-разрядный Python 3.13, один CPU и интернет при первой установке. Рекомендуются 4 ГБ ОЗУ и 3 ГБ свободного места для двух Python-окружений. Для контейнера нужно дополнительное место под Docker Desktop и образ. Компоненты можно запускать по очереди. Подписка, GPU и ключи не нужны. Веса обучаются из [72 учебных фраз](data/train_v1.csv). Скачивать модель не требуется.

**Windows.** Для быстрого запуска из Проводника есть `start_demo.cmd`. Скрипт создаёт `.venv`, устанавливает базовые пакеты, выполняет тесты и сравнение, затем открывает сервис на `127.0.0.1:8000`. Откройте [Swagger UI](http://127.0.0.1:8000/docs) в браузере. Остановка по Ctrl+C. Для экспериментов с отслеживанием используйте команды ниже.

В PowerShell из корня проекта выполните

```powershell
python --version
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m pytest -q
& $py -m pipeline all
```

В новом окне PowerShell определите `$py` заново. Для Linux из корня проекта можно использовать

```bash
python3.13 -m venv .venv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r requirements.txt
python -m pytest -q
python -m pipeline all
```

В остальных примерах для Linux замените `& $py` на `python` в активном окружении и задавайте настройки через `export ИМЯ=значение`. Закреплённые версии находятся в `requirements*.txt`, снимки установленных пакетов — в [окружении ML](artifacts/windows-ml-versions.txt) и [окружении Airflow](artifacts/windows-airflow-versions.txt). Это два раздельных окружения.

## 2. Модель и четыре шага pipeline

[Нормализация](app/domain.py) проверяет тип, длину и символы, приводит буквы к нижнему регистру, заменяет «ё» на «е» и объединяет пробелы. [TF-IDF и логистическая регрессия](pipeline/model.py) обучаются только на train. Символьные фрагменты строятся внутри слов с учётом их границ. Seed равен 42. Версия признаков и гиперпараметры входят в отчёт. Единица проверки — одна заявка с одной меткой.

| Шаг | Что делает | Выход внутри `.runtime/jobs/<job>` |
|---|---|---|
| prepare | Проверяет поля, классы, ID, дубликаты и пересечения, фиксирует версии | `input.json` |
| evaluate | Обучает модель, рассчитывает прогнозы, macro-F1, accuracy, recall и матрицу | `model.joblib`, `report.json` |
| validate | Сверяет хеши, пересчитывает метрики и применяет три правила | `gate.json`, код 0 или 2 |
| publish | Снова проверяет выпуск, сохраняет копию и атомарно заменяет указатель | `published.json` и `.runtime/releases/<variant>.json` |

`python -m pipeline all` запускает все варианты. Ожидаемая блокировка baseline здесь обрабатывается специально. Для проверки кодов возврата по отдельности выполните

```powershell
& $py -m pipeline run --variant baseline
$LASTEXITCODE
& $py -m pipeline run --variant candidate
$LASTEXITCODE
```

Ожидаются 2 и 0. Для запуска по шагам в одном окне используйте

```powershell
$id = [guid]::NewGuid().ToString("N")
& $py -m pipeline prepare --variant candidate --job $id
& $py -m pipeline evaluate --variant candidate --job $id
& $py -m pipeline validate --variant candidate --job $id
if ($LASTEXITCODE -eq 0) { & $py -m pipeline publish --variant candidate --job $id }
```

Новые запуски получают отдельные каталоги. Ошибка проверки не переключает указатель. Обучение без `--track` создаёт автономный выпуск с пустым `mlflow_run_id`. Чтобы привязать текущий сервис к новым runs, перед его стартом выполните раздел 3. Демонстрацию в браузере можно заново создать после `all` командой `python -m scripts.export_demo`. Файл появится в `.runtime/demo.html`.

## 3. MLflow и Registry

```powershell
& $py -m pip install -r requirements-mlflow.txt
& $py -m pipeline all --track
& $py -m mlflow ui --backend-store-uri sqlite:///.runtime/mlflow.db --host 127.0.0.1 --port 5000
```

В [MLflow](http://127.0.0.1:5000) откройте эксперимент `DormDesk-routing-v1`. В каждом run есть параметры, метрики, теги с хешами, `evaluation/report.json`, исходный файл `native/model.joblib` и модель sklearn. Две прошедшие версии опубликованы в `DormDesk-router` под алиасами `previous` и `candidate`. Сценарий перечитывает модели из Registry и сравнивает предсказания на 16 заявках. Статус `FINISHED` у baseline означает, что измерение завершилось. Результат допуска смотрите в теге `gate=BLOCK`.

История хранится в SQLite и `.runtime/mlartifacts` на текущей машине. Снимки исходных запусков приложены в `artifacts`. Чистое окружение создаст свою историю. При повторе в той же базе увеличатся номера Registry. ID и номера конкретного опубликованного выпуска доступны в `GET /version`. Для экономии ресурсов остановите UI по Ctrl+C перед запуском Airflow.

## 4. Airflow

[Один DAG](dags/dormdesk.py) с ручным запуском использует те же шаги через отдельный Python-процесс. Передаётся только ID задания через XCom. Скрипт `scripts.airflow_demo` запускает [реальный DAG в режиме dag.test()](https://airflow.apache.org/docs/apache-airflow/2.10.5/core-concepts/debug.html) и проверяет состояния задач. Scheduler и webserver для этого режима не требуются. Метаданные и результаты создаются отдельно в `.runtime/airflow-demo`.

Нужен **второй Python 3.12** с [версиями зависимостей Airflow 2.10.5](https://airflow.apache.org/docs/apache-airflow/2.10.5/start.html). Поддерживаемый путь — Linux или WSL2. Создайте оба окружения в одной системе. В Linux после раздела 1 из корня проекта выполните

```bash
python3.12 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install "apache-airflow==2.10.5" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt"
export DORM_PYTHON="$PWD/.venv/bin/python"
.venv-airflow/bin/python -m scripts.airflow_demo
```

На проверочном компьютере три запуска выполнены непосредственно в Windows с Python 3.12.14. Airflow предупреждает об ограничениях Windows и может вывести предупреждение о создании символьной ссылки для логов. Нативный режим Windows официально не поддерживается. Если установлен Python 3.12, последовательность для PowerShell такая

```powershell
py -3.12 -m venv .venv-airflow
$af = (Resolve-Path .\.venv-airflow\Scripts\python.exe).Path
& $af -m pip install "apache-airflow==2.10.5" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt"
$env:DORM_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $af -m scripts.airflow_demo
```

Средний запуск специально завершается ошибкой `validate`. В конце скрипт должен вернуть 0, а [отчёт](artifacts/airflow.json) показать `success → failed → success` и `repeat_verified=true`. Поле `active_job` во втором запуске сохраняет ID первого. Повтор создаёт новый ID с тем же SHA-256 модели.

## 5. FastAPI и проверка HTTP

После `pipeline all` или `all --track` запустите в одном окне

```powershell
$env:MODEL_VARIANT = "candidate"
$env:DORM_LOG = ".runtime/requests.jsonl"
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Во втором окне из корня можно пользоваться обычным Python для smoke-теста

```powershell
python -m scripts.smoke
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/version
$body = [Text.Encoding]::UTF8.GetBytes('{"text":"Капает кран на кухне"}')
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -Body $body -ContentType "application/json"
```

`GET /health` показывает доступность и версию загруженной модели. `GET /version` возвращает версию, признаки, SHA-256, commit, job и идентификаторы MLflow. `POST /predict` принимает ровно одно поле `text` и возвращает класс, максимальную оценку, версию и ID. Реальный пример ответа из [протокола](artifacts/service.json)

```json
{"category":"plumbing","score":0.776645,"version":"1.1.0","request_id":"373917b1b5b7489b8388a1ea26902eac"}
```

Коды `network`, `plumbing`, `power`, `repair` расшифрованы в [рубрике](eval/README.md). Оценка класса не калибрована. Ошибка схемы, пустая строка, разметка, управляющие символы или больше 300 символов дают 422. Размер тела свыше 4096 байт даёт 413 до разбора JSON. Внутренний сбой даёт 500 без текста исключения. Все ответы имеют `X-Request-ID`. Схема доступна в [Swagger UI](http://127.0.0.1:8000/docs).

## 6. Мониторинг и откат

```powershell
& $py -m scripts.demo
& $py -m scripts.monitor --log artifacts/requests.jsonl --feedback artifacts/shift.jsonl
& $py -m scripts.explain
```

Демонстрация использует реальные HTTP-запросы к трём последовательно запущенным экземплярам Uvicorn на свободных локальных портах. Она проверяет 1.1.0 → 1.0.0 → 1.1.0. Путь к логам печатается в консоли. `scripts.explain` раскладывает разность оценок до softmax на вклады признаков и пишет `.runtime/errors.json`.

По умолчанию безопасные события идут в stdout. Если задан `DORM_LOG`, смотрите их через `Get-Content .runtime/requests.jsonl -Tail 5 -Wait`. В журнале только UTC, ID, маршрут из белого списка, код HTTP, версия, job, run, объём входа, две длительности и метка. Не записываются исходный текст, IP, заголовки и тело ошибки. Не вводите персональные данные. Пример настроек — [`.env.example`](.env.example). Файл `.env` исключён из Git и автоматически не загружается. Для запуска задайте переменные в терминале.

Диспетчер передаёт финальную службу после закрытия обращения в отдельном JSONL с полями `request_id` и `label`. Для одной версии соединяем последние 20 размеченных запросов с логом. Ниже 80% проверяем примеры и сравниваем с резервом на том же потоке. Если резерв лучше и проходит порог, выполняем откат. Если оба ошибаются одинаково, оставляем ручную проверку и готовим новые обучающие данные. При доле ответов 5xx от 5% за последние 20 запросов или p95 выше 100 мс в двух окнах подряд проверяем сервис и ресурсы. Это эксплуатационные ориентиры, которые можно пересмотреть после сбора реальной статистики.

**Ручной откат.** Остановите Uvicorn по Ctrl+C. Задайте `$env:MODEL_VARIANT = "previous"` и снова выполните команду запуска сервера. Во втором окне выполните `python -m scripts.smoke --variant previous` и проверьте `1.0.0`. Для возврата выберите `candidate` и повторите smoke. Способ меняет указатель, читаемый при старте, без переобучения. Команда `scripts.demo` выполняет эту проверку автоматически.

**Сбор нового протокола.** После `pipeline all --track`, `scripts.airflow_demo` и `scripts.demo` в том же каталоге выполните `& $py -m scripts.proof collect`. Скрипт прикрепит обезличенный пример события к двум MLflow runs и соберёт отчёты в `.runtime/proof`. Сохранённые в Git материалы останутся прежними.

## 7. Контейнер и CI

При работающем Docker Engine в режиме Linux выполните `python -m scripts.docker_check` или откройте `check_docker.cmd`. Скрипт собирает образ, запускает его три раза на свободных портах loopback, проверяет основной маршрут, здоровье, версию, невалидный ввод и откат. Завершив проверку, он удаляет только свои контейнеры и обновляет `artifacts/docker.json`. Образ остаётся во вкладке Images. Для ручного запуска из Git выполните

```powershell
docker build --build-arg "CODE_REVISION=$(git rev-parse HEAD)" -t dormdesk:1.1.0 .
docker run --rm --cpus=1 --memory=512m -p 127.0.0.1:8000:8000 -e MODEL_VARIANT=candidate dormdesk:1.1.0
```

Проверьте `python -m scripts.smoke` во втором окне. Для отката остановите контейнер, повторите `docker run` с `MODEL_VARIANT=previous` и выполните `python -m scripts.smoke --variant previous`. При сборке обе версии заново обучаются с тем же набором и проходят проверку. SQLite, MLflow и учебные логи внутрь образа не копируются. Docker-образ получает самостоятельные версии выпусков без ID локальной базы.

[Workflow](.github/workflows/ci.yml) запускается при push, pull request и вручную со страницы [Actions → DormDesk CI](https://github.com/Mickleek/DormDesk/actions/workflows/ci.yml) по кнопке Run workflow. Сначала проверяются сохранённые отчёты, затем запускаются pytest, проверка кода 2 для baseline, обе проходящие версии, HTTP-демонстрация и сборка Docker с откатом. Скачайте `docker-verification` в разделе Artifacts нужного запуска, чтобы увидеть его собственный протокол контейнера. Секреты и внешняя модель не нужны.

## Диагностика и ограничения

| Симптом | Действие |
|---|---|
| Нет файла выпуска | Запустите `pipeline all` из корня и проверьте `DORM_HOME`. |
| Пустой MLflow UI | Используйте ту же папку, базу SQLite и `--track`. Переезд базы может нарушить абсолютные URI артефактов. В таком случае создайте новые runs. |
| Airflow не видит sklearn | Проверьте абсолютный путь `DORM_PYTHON`. Не смешивайте пакеты Airflow и MLflow в одном окружении. |
| Порт 8000 занят | Укажите `--port 8010` и передайте `--url http://127.0.0.1:8010` в `scripts.smoke`. |
| Docker недоступен | Убедитесь, что Docker Desktop запущен и `docker version` возвращает секцию Server. Проверьте права на Docker Engine из своего терминала. |
| Повреждён артефакт | Не загружайте чужой joblib. Пересоберите выпуск из проверенных исходных данных. |

Все фразы синтетические. Одна ошибка меняет accuracy на 6,25 процентного пункта. Выборка не доказывает качество на реальных заявках. Модель выдаёт одну из четырёх меток и для постороннего текста. Смешанные заявки, отрицание, жаргон и незнакомые слова требуют проверки человеком. Сервис предназначен для локальной учебной демонстрации. Публичный доступ и автоматическое выполнение работ не предусмотрены.
