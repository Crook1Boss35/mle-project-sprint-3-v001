# Инструкции по запуску микросервиса

Выполняйте команды из корня репозитория.

## 1. FastAPI-микросервис в виртуальном окружении

Запустите команды из корня репозитория. Нужен Python 3.10. При старте сервис загружает v4 из `services/models/real_estate_price_v4`.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r services/requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -B -m uvicorn services.ml_service.app:app --host 127.0.0.1 --port 8000
```

Дождитесь сообщения `Application startup complete.` и оставьте Uvicorn запущенным. В другом терминале на том же хосте проверьте готовность сервиса и запросите прогноз.

```bash
curl -fsS http://127.0.0.1:8000/health

curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "user_id": 123,
  "features": {
    "floor": 7, "is_apartment": false, "kitchen_area": 10.0,
    "living_area": 34.0, "rooms": 2, "studio": false, "total_area": 58.0,
    "build_year": 2007, "building_type_int": 2, "latitude": 55.75,
    "longitude": 37.62, "ceiling_height": 2.7, "flats_count": 180,
    "floors_total": 17, "has_elevator": true
  }
}
JSON
```

`/health` возвращает `{"status":"ok"}`. Ответ `/predict` содержит `user_id` и `prediction` в рублях. Для примера прогноз составляет около 25 553 221 ₽.

Для проверки валидации повторите `POST /predict` с `"floor": 18` и замените `-fsS` на `-sS -i`. В ответе будут HTTP `422` и описание ошибки в поле `features.floor`.

### Swagger на удалённой ВМ

Оставьте Uvicorn запущенным на ВМ. В отдельном терминале на локальном компьютере откройте SSH-туннель. `mle-vm` — SSH-алиас учебной ВМ.

```bash
ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18000:127.0.0.1:8000 mle-vm
```

Откройте [Swagger UI](http://127.0.0.1:18000/docs). В `POST /predict` нажмите **Try it out → Execute**. Готовый пример возвращает HTTP `200`.

## 2. FastAPI-микросервис в Docker-контейнере

Выполните команды из корня репозитория. Образ включает приложение и модель v4. Путь к модели передаётся через `services/.env`. Порт `8000` контейнера доступен на ВМ по адресу `http://127.0.0.1:8001`.

```bash
docker image build --progress=plain \
  -f services/Dockerfile_ml_service \
  -t mle-sprint3-ml-service:stage2 services

docker container run --detach --name mle-sprint3-docker-test \
  --env-file services/.env \
  --publish 127.0.0.1:8001:8000 \
  mle-sprint3-ml-service:stage2

curl -fsS --retry 15 --retry-all-errors --retry-delay 1 \
  --connect-timeout 2 --max-time 5 http://127.0.0.1:8001/health
docker container inspect --format '{{.State.Status}}' mle-sprint3-docker-test
```

Дождитесь ответа `{"status":"ok"}` и состояния `running`. Пока Uvicorn загружает модель, первые попытки обращения к `/health` могут завершиться сбросом соединения.

```bash
curl --fail-with-body -sS -w '\nHTTP %{http_code}\n' \
  http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "user_id": 123,
  "features": {
    "floor": 7, "is_apartment": false, "kitchen_area": 10.0,
    "living_area": 34.0, "rooms": 2, "studio": false, "total_area": 58.0,
    "build_year": 2007, "building_type_int": 2, "latitude": 55.75,
    "longitude": 37.62, "ceiling_height": 2.7, "flats_count": 180,
    "floors_total": 17, "has_elevator": true
  }
}
JSON
```

Ожидаемый ответ — HTTP `200`, `user_id` равен `123`, прогноз составляет около 25 553 221 ₽.

```bash
docker container logs --tail 25 mle-sprint3-docker-test
docker container stop mle-sprint3-docker-test
docker container inspect --format '{{.State.Status}}' mle-sprint3-docker-test
```

После остановки контейнер имеет состояние `exited`. Для повторной проверки этого же контейнера выполните `docker container start mle-sprint3-docker-test` и повторите проверку готовности и прогноз. При проверке новой сборки укажите новое имя в `docker container run` и последующих командах.

## 3. Запуск микросервиса и мониторинга через Docker Compose

Выполните команды из корня репозитория на ВМ. Нужны Docker и Docker Compose. Compose запустит FastAPI, Prometheus и Grafana. Prometheus опрашивает `ml-service:8000/metrics` каждые 5 секунд, а Grafana получает источник Prometheus при старте.

```bash
docker compose --env-file services/.env -f services/docker-compose.yaml config --quiet
docker compose --env-file services/.env -f services/docker-compose.yaml up --build --detach
docker compose --env-file services/.env -f services/docker-compose.yaml ps
```

Все три сервиса должны иметь статус `Up`. Проверьте FastAPI и отправьте готовый пример из OpenAPI.

```bash
api=http://127.0.0.1:8001
curl -fsS --retry 15 --retry-all-errors --retry-delay 1 --max-time 5 "$api/health"
printf '\n'

payload=$(
  curl -fsS "$api/openapi.json" |
    python3 -c '
import json
import sys

schemas = json.load(sys.stdin)["components"]["schemas"]
print(json.dumps(schemas["PredictionRequest"]["examples"][0]))
'
)
curl -fsS -w '\nHTTP %{http_code}\n' "$api/predict" \
  -H 'Content-Type: application/json' --data-binary "$payload"
curl -fsS "$api/metrics" | grep '^http_requests_total{.*handler="/predict"'
```

Ожидаем HTTP `200`, прогноз около 25 553 221 ₽ и счётчик `http_requests_total` для `POST /predict` со статусом `2xx`.

```bash
prometheus=http://127.0.0.1:9090
curl -fsS --retry 15 --retry-all-errors --retry-delay 1 --max-time 5 "$prometheus/-/ready"
sleep 6

for query in \
  'up{job="ml_service"}' \
  'http_requests_total{job="ml_service",handler="/predict",status="2xx"}'
do
  printf '\n%s\n' "$query"
  curl -fsSG --data-urlencode "query=$query" "$prometheus/api/v1/query"
  printf '\n'
done

grafana=http://127.0.0.1:3000
curl -fsS "$grafana/api/health"
printf '\n'
docker compose --env-file services/.env -f services/docker-compose.yaml config --format json grafana |
  python3 -c '
from base64 import b64encode
import json
import sys
from urllib.request import Request, urlopen

config = json.load(sys.stdin)["services"]["grafana"]["environment"]
user = config["GF_SECURITY_ADMIN_USER"]
password = config["GF_SECURITY_ADMIN_PASSWORD"]
credentials = b64encode(f"{user}:{password}".encode()).decode()
request = Request(
    f"{sys.argv[1]}/api/datasources/uid/prometheus/health",
    headers={"Authorization": f"Basic {credentials}"},
)
with urlopen(request, timeout=10) as response:
    print(response.read().decode())
' "$grafana"
```

В Prometheus первый запрос должен вернуть `up=1`, а второй — счётчик со значением не меньше `1`. У Grafana поле `database` должно иметь значение `ok`, а у проверки источника поле `status` — значение `OK`.

| Сервис | Адрес на ВМ |
| --- | --- |
| FastAPI и Swagger | http://127.0.0.1:8001/docs |
| Prometheus Targets | http://127.0.0.1:9090/targets |
| Grafana | http://127.0.0.1:3000/ |

Для доступа к мониторингу с Mac запустите один SSH-туннель в локальном терминале. `mle-vm` — SSH-алиас ВМ.

```bash
ssh -o ExitOnForwardFailure=yes -N \
  -L 127.0.0.1:19090:127.0.0.1:9090 \
  -L 127.0.0.1:13000:127.0.0.1:3000 \
  mle-vm
```

Откройте [Prometheus Targets](http://127.0.0.1:19090/targets) и проверьте, что `ml-service:8000` имеет статус `UP`. Откройте [Grafana](http://127.0.0.1:13000/) и войдите с учебными данными из `GRAFANA_USER` и `GRAFANA_PASS` в `services/.env`.

Команда проверки источника использует итоговую конфигурацию Compose. Grafana применяет эти данные администратора при первом запуске с пустой базой. Если в существующей Grafana данные менялись, используйте действующий логин в `curl -fsS --user '<логин>' "$grafana/api/datasources/uid/prometheus/health"` и введите действующий пароль по запросу.

После перезапуска ВМ повторите команды запуска Compose из начала раздела и заново откройте SSH-туннель. Именованные тома сохраняют данные Prometheus и настройки Grafana между запусками.

## 4. Нагрузочная проверка и дашборд Grafana

Запустите стек по инструкции этапа 3. Из корня репозитория на ВМ выполните команду с Python 3.

```bash
python3 scripts/load_test.py --requests 120 --interval 0.6
```

Скрипт генерирует 120 синтетических запросов к `http://127.0.0.1:8001/predict` с интервалом 0,6 секунды между ними. Он проверяет ответы сервиса и выводит количество успешных прогнозов и диапазон оценок. При ошибке скрипт завершает работу с номером запроса.

Чтобы проверить прирост в Prometheus, выполните блок до нагрузки и после неё. После нагрузки дождитесь очередного опроса FastAPI, который происходит раз в 5 секунд.

```bash
for query in \
  'sum(real_estate_predictions_total{job="ml_service"})' \
  'sum(real_estate_predicted_price_rub_count{job="ml_service"})'
do
  printf '\n%s\n' "$query"
  curl -fsSG --data-urlencode "query=$query" http://127.0.0.1:9090/api/v1/query
  printf '\n'
done
```

После 120 успешных прогнозов оба значения увеличиваются на 120, если параллельно идут только запросы скрипта.

Откройте Grafana через туннель из этапа 3. Выберите **Dashboards → New → Import dashboard**, загрузите [dashboard.json](dashboard.json) и нажмите **Import**. Если Grafana предлагает выбрать источник данных, укажите **Prometheus**. Compose создаёт этот источник с UID `prometheus`.

Откройте дашборд **Оценка недвижимости v4**. Выберите интервал, в который попадает нагрузка, или запустите скрипт с открытым дашбордом. Статус FastAPI должен быть `UP`. После первого прогона с нулевых счётчиков на панели по типу объекта видны 90 квартир и 30 апартаментов. На графике темпа появляется всплеск, а на графике оценок — линии p50 и p90.

[Скриншот проверенного дашборда](dashboard.jpg). Назначение метрик и панелей описано в [Monitoring.md](Monitoring.md).
