"""FastAPI service for Delivery Delay Risk.

The model and preprocessing metadata are loaded once during application startup.
The browser UI communicates with the model only through this HTTP API.
"""
from __future__ import annotations

import io
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from torch import nn

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
META_PATH = ART / "metadata.json"
MODEL_PATH = ART / "model.pth"
WEB_DIR = ROOT / "web"
MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 500

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("delivery_delay_api")

FEATURES = [
    "distance_km",
    "weather",
    "traffic_level",
    "courier_load",
    "package_weight_kg",
    "hour",
]
CLASS_NAMES = ["Низкий риск", "Средний риск", "Высокий риск"]


class DeliveryNet(nn.Module):
    def __init__(self, input_size: int = 6, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PredictionInput(BaseModel):
    """One delivery record. Ranges match the generated training dataset."""

    model_config = ConfigDict(extra="ignore")

    distance_km: float = Field(ge=1, le=30, description="Расстояние, 1–30 км")
    weather: int = Field(ge=0, le=3, description="0 ясно, 1 дождь, 2 снег, 3 шторм")
    traffic_level: int = Field(ge=1, le=5, description="Загруженность дорог, 1–5")
    courier_load: float = Field(ge=0.1, le=1.0, description="Загрузка курьера, 0.1–1.0")
    package_weight_kg: float = Field(ge=0.1, le=15, description="Вес посылки, 0.1–15 кг")
    hour: int = Field(ge=8, le=22, description="Час оформления заказа, 8–22")


model: DeliveryNet | None = None
metadata: dict[str, Any] | None = None
scaler_mean: np.ndarray | None = None
scaler_scale: np.ndarray | None = None


def load_model_once() -> None:
    """Load checkpoint and preprocessing parameters once, at API startup."""
    global model, metadata, scaler_mean, scaler_scale
    if model is not None:
        return
    if not META_PATH.is_file() or not MODEL_PATH.is_file():
        logger.error("Model artifacts are missing. Run `python train.py` first.")
        return

    loaded_metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    loaded_model = DeliveryNet(
        input_size=len(loaded_metadata["features"]),
        num_classes=len(loaded_metadata["class_names"]),
    )
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    loaded_model.load_state_dict(state)
    loaded_model.eval()

    metadata = loaded_metadata
    scaler_mean = np.asarray(loaded_metadata["mean"], dtype=np.float32)
    scaler_scale = np.asarray(loaded_metadata["scale"], dtype=np.float32)
    model = loaded_model
    logger.info("Model loaded once: %s", MODEL_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model_once()
    yield


app = FastAPI(
    title="Delivery Delay Risk API",
    description=(
        "Оценка риска задержки доставки. Модель загружается один раз при старте. "
        "Интерфейс использует этот API и не обращается к модели напрямую."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
security = HTTPBasic(auto_error=False)


@app.exception_handler(HTTPException)
async def http_error_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Ошибка входных данных"
    details = None if isinstance(exc.detail, str) else exc.detail
    payload: dict[str, Any] = {
        "error": {"code": _error_code(exc.status_code), "message": message}
    }
    if details is not None:
        payload["error"]["details"] = details
    headers = exc.headers or {}
    return JSONResponse(status_code=exc.status_code, content=payload, headers=headers)


@app.exception_handler(StarletteHTTPException)
async def starlette_http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Ошибка HTTP-запроса"
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": _error_code(exc.status_code), "message": message}},
        headers=exc.headers or {},
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "Внутренняя ошибка сервера"}},
    )


def _error_code(status: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "validation_error",
        500: "internal_error",
        503: "service_unavailable",
    }.get(status, "http_error")


async def require_basic_auth(
    credentials: HTTPBasicCredentials | None = Depends(security),
) -> str:
    expected_user = os.getenv("API_USERNAME")
    expected_password = os.getenv("API_PASSWORD")
    if not expected_user or not expected_password:
        raise HTTPException(
            status_code=503,
            detail="Авторизация не настроена: задайте API_USERNAME и API_PASSWORD в переменных окружения",
        )
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Требуется авторизация Basic Auth",
            headers={"WWW-Authenticate": "Basic"},
        )
    user_ok = secrets.compare_digest(credentials.username, expected_user)
    password_ok = secrets.compare_digest(credentials.password, expected_password)
    if not (user_ok and password_ok):
        raise HTTPException(
            status_code=401,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def ensure_model_ready() -> None:
    if model is None or metadata is None or scaler_mean is None or scaler_scale is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена. Выполните обучение командой python train.py и перезапустите API.",
        )


def validate_rows(rows: list[dict[str, Any]]) -> list[PredictionInput]:
    if not rows:
        raise HTTPException(status_code=400, detail="Пустой ввод: передайте хотя бы одну запись")
    if len(rows) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Слишком много записей: максимум {MAX_BATCH_ROWS}",
        )
    validated: list[PredictionInput] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise HTTPException(status_code=400, detail=f"Запись {index + 1} должна быть JSON-объектом")
        try:
            validated.append(PredictionInput.model_validate(row))
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Ошибка валидации записи {index + 1}",
                    "fields": exc.errors(include_url=False),
                },
            ) from exc
    return validated


def preprocess_rows(rows: list[PredictionInput]) -> np.ndarray:
    """Apply the exact StandardScaler parameters fitted by train.py."""
    ensure_model_ready()
    assert scaler_mean is not None and scaler_scale is not None
    values = np.asarray(
        [[getattr(row, feature) for feature in FEATURES] for row in rows],
        dtype=np.float32,
    )
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="Признаки должны быть конечными числами")
    return ((values - scaler_mean) / scaler_scale).astype(np.float32)


def predict_validated(rows: list[PredictionInput]) -> dict[str, Any]:
    ensure_model_ready()
    assert model is not None and metadata is not None
    scaled = preprocess_rows(rows)

    try:
        with torch.inference_mode():
            logits = model(torch.from_numpy(scaled))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Не удалось выполнить предсказание") from exc

    names = metadata["class_names"]
    results = []
    for row_probs in probabilities:
        order = np.argsort(row_probs)[::-1]
        predicted = int(order[0])
        results.append(
            {
                "class_id": predicted,
                "prediction": names[predicted],
                "confidence": round(float(row_probs[predicted]), 4),
                "probabilities": {
                    names[i]: round(float(row_probs[i]), 4) for i in range(len(names))
                },
                "top_k": [
                    {"class_id": int(i), "class_name": names[int(i)], "probability": round(float(row_probs[i]), 4)}
                    for i in order[: min(3, len(order))]
                ],
            }
        )
    return {"count": len(results), "predictions": results}


@app.get("/", include_in_schema=False)
async def web_interface() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=500, detail="Файл веб-интерфейса не найден")
    return FileResponse(index_file)


@app.get("/health", tags=["service"])
async def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/info", tags=["model"])
async def info() -> dict[str, Any]:
    ensure_model_ready()
    assert metadata is not None
    return {
        "model": "PyTorch MLP",
        "model_version": "2.0.0",
        "task": "multiclass_classification",
        "description": "Предсказание риска задержки доставки",
        "features": metadata["features"],
        "classes": metadata["class_names"],
        "input_size": len(metadata["features"]),
        "dataset_rows": metadata["dataset_rows"],
        "test_accuracy": round(float(metadata["accuracy"]), 4),
        "data_source": "Синтетический датасет, созданный generate_data.py (seed=42)",
        "model_loaded": True,
    }


@app.post(
    "/predict",
    tags=["prediction"],
    dependencies=[Depends(require_basic_auth)],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "oneOf": [
                            {"$ref": "#/components/schemas/PredictionInput"},
                            {"type": "array", "items": {"$ref": "#/components/schemas/PredictionInput"}},
                        ]
                    },
                    "examples": {
                        "delivery": {
                            "summary": "Одна доставка",
                            "value": {
                                "distance_km": 12,
                                "weather": 1,
                                "traffic_level": 4,
                                "courier_load": 0.75,
                                "package_weight_kg": 3.2,
                                "hour": 18,
                            },
                        }
                    },
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                },
            },
        }
    },
    summary="Предсказать риск задержки",
    description="Принимает JSON-объект, список JSON-объектов или CSV-файл в поле file. Требуется Basic Auth.",
)
async def predict(request: Request) -> dict[str, Any]:
    ensure_model_ready()
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        raw = await request.body()
        if len(raw) > MAX_JSON_BYTES:
            raise HTTPException(status_code=413, detail="JSON-запрос превышает лимит 1 МБ")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Некорректный JSON") from exc
        if isinstance(body, dict):
            raw_rows = [body]
        elif isinstance(body, list):
            raw_rows = body
        else:
            raise HTTPException(status_code=400, detail="Ожидается JSON-объект или список объектов")
        return predict_validated(validate_rows(raw_rows))

    if "multipart/form-data" in content_type:
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Не удалось прочитать multipart-форму") from exc
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(status_code=400, detail="Передайте CSV-файл в поле 'file'")
        if upload.size is not None and upload.size > MAX_CSV_BYTES:
            raise HTTPException(status_code=413, detail="CSV-файл превышает лимит 5 МБ")
        raw = await upload.read(MAX_CSV_BYTES + 1)
        if len(raw) > MAX_CSV_BYTES:
            raise HTTPException(status_code=413, detail="CSV-файл превышает лимит 5 МБ")
        try:
            frame = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Не удалось прочитать CSV-файл") from exc
        missing = [feature for feature in FEATURES if feature not in frame.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f"В CSV отсутствуют колонки: {', '.join(missing)}")
        if frame.empty:
            raise HTTPException(status_code=400, detail="CSV-файл не содержит записей")
        if len(frame) > MAX_BATCH_ROWS:
            raise HTTPException(status_code=413, detail=f"В CSV максимум {MAX_BATCH_ROWS} строк")
        return predict_validated(validate_rows(frame.to_dict(orient="records")))

    raise HTTPException(
        status_code=415,
        detail="Используйте application/json или multipart/form-data с CSV-файлом",
    )


# Add the input model to OpenAPI even though the endpoint accepts multiple media types manually.
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    schema.setdefault("components", {}).setdefault("schemas", {})["PredictionInput"] = PredictionInput.model_json_schema(ref_template="#/components/schemas/{model}")
    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi
