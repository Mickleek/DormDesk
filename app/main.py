"""FastAPI. В память загружается только выпущенная локальная модель."""
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import uuid4

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.domain import LIMIT, classify, normalize
from pipeline.storage import digest, pointer, read

WRITE_LOCK = Lock()
BODY_LIMIT = 4096


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=LIMIT, examples=["Капает кран на кухне"])

    @field_validator("text")
    @classmethod
    def clean(cls, text):
        return normalize(text)


class Prediction(BaseModel):
    category: Literal["network", "plumbing", "power", "repair"]
    score: float = Field(ge=0, le=1, description="Максимальная оценка класса, без калибровки")
    version: str
    request_id: str


class Failure(BaseModel):
    detail: str
    request_id: str


def load_release(variant):
    index = pointer(variant)
    if not index.exists():
        raise RuntimeError(f"Выпуск {variant} не найден. Выполните python -m pipeline all")
    meta = read(index)
    if meta["variant"] != variant or not meta["job"].isalnum():
        raise ValueError("Повреждён указатель выпуска")
    folder = index.parent / variant / meta["job"]
    model_file = folder / "model.joblib"
    if meta != read(folder / "manifest.json") or digest(model_file) != meta["model_sha256"]:
        raise ValueError("Нарушена целостность выпуска")
    # joblib допускается только для своих артефактов из доверенного каталога.
    return meta, joblib.load(model_file)


@asynccontextmanager
async def lifespan(api):
    api.state.meta, api.state.model = load_release(os.getenv("MODEL_VARIANT", "candidate"))
    api.state.log = os.getenv("DORM_LOG")
    if api.state.log:
        Path(api.state.log).parent.mkdir(parents=True, exist_ok=True)
    yield


def emit(record, log):
    line = json.dumps(record, ensure_ascii=False)
    if not log:
        print(line, flush=True)
    else:
        with WRITE_LOCK, open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def failure(status, message, rid):
    return JSONResponse({"detail": message, "request_id": rid}, status_code=status)


class BodyLimit:
    """Ограничение до разбора JSON, включая запрос без Content-Length."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            part = await receive()
            if part["type"] == "http.disconnect":
                return
            body.extend(part.get("body", b""))
            scope["state"]["n_bytes"] = len(body)
            if len(body) > BODY_LIMIT:
                response = failure(413, "Тело запроса больше 4096 байт", scope["state"]["rid"])
                return await response(scope, receive, send)
            if not part.get("more_body"):
                break
        received = False

        async def replay():
            nonlocal received
            if received:
                return await receive()
            received = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}
        await self.app(scope, replay, send)


app = FastAPI(title="DormDesk", version="1.1.0", lifespan=lifespan,
              description="Подсказка диспетчеру общежития. Решение подтверждает человек.")
app.add_middleware(BodyLimit)


@app.middleware("http")
async def observe(request: Request, call_next):
    start = perf_counter()
    request.state.rid = uuid4().hex
    meta = request.app.state.meta
    try:
        response = await call_next(request)
    except Exception:
        response = failure(500, "Ошибка обработки заявки", request.state.rid)
    response.headers["X-Request-ID"] = request.state.rid
    path = request.url.path
    emit({
        "ts": datetime.now(timezone.utc).isoformat(), "request_id": request.state.rid,
        "route": path if path in ("/predict", "/health", "/version") else "other",
        "status": response.status_code, "version": meta["version"],
        "job": meta["job"], "mlflow_run_id": meta["mlflow_run_id"],
        "latency_ms": round((perf_counter() - start) * 1000, 3),
        "inference_ms": getattr(request.state, "inference_ms", None),
        "input_bytes": getattr(request.state, "n_bytes", 0),
        "result": getattr(request.state, "result", None),
    }, request.app.state.log)
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc):
    return failure(422, "Нужно только поле text, строка 1–300 символов с буквами, "
                        "без разметки и управляющих символов", request.state.rid)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "version": request.app.state.meta["version"]}


@app.get("/version")
def version(request: Request):
    return request.app.state.meta


@app.post("/predict", response_model=Prediction,
          responses={422: {"model": Failure}, 413: {"model": Failure}, 500: {"model": Failure}})
def predict(ticket: Ticket, request: Request):
    start = perf_counter()
    label, score = classify(request.app.state.model, ticket.text)
    request.state.inference_ms = round((perf_counter() - start) * 1000, 3)
    request.state.result = label
    return Prediction(category=label, score=score,
                      version=request.app.state.meta["version"], request_id=request.state.rid)
