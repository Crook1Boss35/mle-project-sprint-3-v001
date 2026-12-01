"""Отправляет синтетические запросы к сервису оценки недвижимости."""

import argparse
import json
import math
import random
import time
from urllib.request import Request, urlopen


def make_payload(number, rng):
    rooms = rng.randint(1, 4)
    area = round(rng.uniform(29, 45) + 16 * (rooms - 1), 1)
    floors = rng.choice((5, 9, 12, 17, 25))
    return {
        "user_id": number,
        "features": {
            "floor": rng.randint(1, floors),
            "is_apartment": number % 4 == 0,
            "kitchen_area": round(area * rng.uniform(0.13, 0.20), 1),
            "living_area": round(area * rng.uniform(0.48, 0.65), 1),
            "rooms": rooms,
            "studio": False,
            "total_area": area,
            "build_year": rng.randint(1970, 2020),
            "building_type_int": rng.choice((1, 2, 3, 4, 5)),
            "latitude": round(rng.uniform(55.55, 55.90), 5),
            "longitude": round(rng.uniform(37.30, 37.85), 5),
            "ceiling_height": rng.choice((2.55, 2.65, 2.70, 3.0, 3.2)),
            "flats_count": floors * rng.choice((4, 6, 8, 12)),
            "floors_total": floors,
            "has_elevator": floors > 5,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001/predict")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--interval", type=float, default=0.6)
    args = parser.parse_args()
    if args.requests < 1 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("Нужно хотя бы 1 обращение и конечный неотрицательный интервал.")

    rng = random.Random(42)
    prices = []
    for number in range(1, args.requests + 1):
        request = Request(
            args.url,
            data=json.dumps(make_payload(number, rng)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=10) as response:
                result = json.load(response)
            price = float(result["prediction"])
            if result["user_id"] != number or not math.isfinite(price):
                raise ValueError("Некорректный идентификатор или прогноз в ответе.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Ошибка в запросе {number} ({exc})") from exc
        prices.append(price)
        if number < args.requests:
            time.sleep(args.interval)

    print(f"Успешных прогнозов — {len(prices)}")
    print(f"Диапазон оценок — {min(prices):,.0f} – {max(prices):,.0f} ₽")


if __name__ == "__main__":
    main()
