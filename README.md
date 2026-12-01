# Сервис оценки стоимости недвижимости

Проект выводит модель оценки недвижимости в онлайн-сервис. FastAPI принимает характеристики объекта и возвращает `user_id` и прогноз цены в рублях. Сервис загружает модель v4 при старте.

Модель представляет собой CatBoostRegressor в scikit-learn Pipeline. Исходная версия в MLflow Model Registry — `models:/real_estate_price_sprint2/4`. Артефакт этой версии хранится в проекте в `services/models/real_estate_price_v4`. Бакет эксперимента — `mle-20261123-c4ea21805c73`.

## Запуск и проверка

[Instructions.md](Instructions.md) описывает четыре сценария. В них показаны запуск FastAPI в Python 3.10 с Pydantic и Uvicorn, запуск отдельного Docker-контейнера, Docker Compose с Prometheus и Grafana, а также импорт дашборда и имитация нагрузки.

- `services/ml_service` — код API и экспорт метрик.
- `services/Dockerfile_ml_service`, `services/docker-compose.yaml` и `services/.env` — сборка и запуск.
- `services/prometheus` и `services/grafana` — настройки сбора и отображения метрик.
- `scripts/load_test.py` — генерация синтетических запросов к API.

[Monitoring.md](Monitoring.md) объясняет выбор метрик и панелей. Дашборд доступен в формате [Grafana JSON](dashboard.json). [Скриншот](dashboard.jpg) показывает четыре панели после прогона со 120 успешными прогнозами.
