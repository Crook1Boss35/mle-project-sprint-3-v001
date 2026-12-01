from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow.pyfunc import PyFuncModel, load_model
import pandas as pd
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "real_estate_price_v4"
logger = logging.getLogger(__name__)

PREDICTIONS_TOTAL = Counter(
    "real_estate_predictions_total",
    "Completed price estimates by property type",
    ["property_type"],
)
for property_type in ("flat", "apartment"):
    PREDICTIONS_TOTAL.labels(property_type=property_type)

PREDICTED_PRICE_RUB = Histogram(
    "real_estate_predicted_price_rub",
    "Distribution of estimated property prices in rubles",
    buckets=(
        0, 5_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000,
        25_000_000, 35_000_000, 50_000_000, 80_000_000, 120_000_000,
        200_000_000,
    ),
)

MAX_LONG = 2**63 - 1
Long = Annotated[int, Field(ge=-(2**63), le=MAX_LONG)]
NonNegativeLong = Annotated[int, Field(ge=0, le=MAX_LONG)]
PositiveLong = Annotated[int, Field(ge=1, le=MAX_LONG)]


class FlatFeatures(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    floor: PositiveLong
    is_apartment: bool
    kitchen_area: float = Field(ge=0)
    living_area: float = Field(ge=0)
    rooms: NonNegativeLong
    studio: bool
    total_area: float = Field(gt=0)
    build_year: PositiveLong
    building_type_int: Long
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    ceiling_height: float = Field(gt=0)
    flats_count: NonNegativeLong
    floors_total: PositiveLong
    has_elevator: bool


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        json_schema_extra={"examples": [{
            "user_id": 123,
            "features": {
                "floor": 7, "is_apartment": False, "kitchen_area": 10.0,
                "living_area": 34.0, "rooms": 2, "studio": False, "total_area": 58.0,
                "build_year": 2007, "building_type_int": 2, "latitude": 55.75,
                "longitude": 37.62, "ceiling_height": 2.7, "flats_count": 180,
                "floors_total": 17, "has_elevator": True,
            },
        }]},
    )

    user_id: PositiveLong
    features: FlatFeatures


class PredictionResponse(BaseModel):
    user_id: int
    prediction: FiniteFloat


class PredictionHandler:
    def __init__(self, model: PyFuncModel) -> None:
        self.model = model
        self.columns = model.metadata.signature.inputs.input_names()
        if set(self.columns) != set(FlatFeatures.model_fields):
            raise RuntimeError("Model signature does not match the API fields")

    def predict(self, payload: PredictionRequest) -> PredictionResponse:
        features = payload.features
        if features.floor > features.floors_total:
            raise HTTPException(status_code=422, detail=[{
                "loc": ["body", "features", "floor"],
                "msg": "Floor must be less than or equal to floors_total",
                "type": "value_error",
            }])

        frame = pd.DataFrame([features.model_dump()], columns=self.columns)
        try:
            price = float(self.model.predict(frame)[0])
            result = PredictionResponse(user_id=payload.user_id, prediction=price)
        except Exception:
            logger.exception("Model prediction failed")
            raise HTTPException(status_code=500, detail="Model prediction failed") from None

        property_type = "apartment" if features.is_apartment else "flat"
        PREDICTIONS_TOTAL.labels(property_type=property_type).inc()
        PREDICTED_PRICE_RUB.observe(result.prediction)
        return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))).resolve()
    app.state.handler = PredictionHandler(load_model(str(model_path)))
    yield


app = FastAPI(title="Real Estate Price API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Return error locations and messages without echoing invalid inputs.
    detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    return request.app.state.handler.predict(payload)


Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(
    app, include_in_schema=False
)
