"""HTTP service: prediction with version tags, status, registry export, operator controls.

Operator controls (PRM-4) change what the system serves, so they are disabled unless an
operator key is configured, and each request must send it in the ``X-Operator-Key`` header.
This is a minimal gate for development; production deployments should sit behind real
authentication and authorisation.

Learning endpoints (/ingest, /labels) arrive with the evaluation harness.
"""

from __future__ import annotations

import hmac
import io
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from . import __version__
from .registry import Registry
from .runtime import Runtime
from .serving import Predictor, ServingPointer


class PredictRequest(BaseModel):
    x: list[float]


class PredictResponse(BaseModel):
    prediction: Any
    model_version: str
    encoder_version: str
    latency_ms: float


class FreezeRequest(BaseModel):
    frozen: bool = True


class ApproveRequest(BaseModel):
    approve: bool = True


def _py(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def create_app(
    pointer: ServingPointer,
    registry: Registry | None = None,
    runtime: Runtime | None = None,
    operator_key: str | None = None,
    predictor: Predictor | None = None,
) -> FastAPI:
    app = FastAPI(title="Stremm", version=__version__)
    predictor = predictor or Predictor(pointer)

    def operator(x_operator_key: str | None = Header(default=None)) -> None:
        if runtime is None:
            raise HTTPException(503, "no runtime is attached to this service")
        if not operator_key:
            raise HTTPException(403, "operator controls are disabled")
        if x_operator_key is None or not hmac.compare_digest(x_operator_key, operator_key):
            raise HTTPException(403, "invalid operator key")

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        result = predictor.predict(req.x)
        return PredictResponse(
            prediction=_py(result.value),
            model_version=result.model_version,
            encoder_version=result.encoder_version,
            latency_ms=result.latency_ms,
        )

    @app.get("/status")
    def status() -> dict[str, Any]:
        served = pointer.current()
        body: dict[str, Any] = {
            "champion_version": served.version,
            "encoder_version": served.encoder.version,
            "swaps": pointer.swaps,
            "registry_events": registry.count() if registry else None,
        }
        if runtime is not None:
            body["runtime"] = runtime.status()
        return body

    @app.get("/registry/export", response_class=PlainTextResponse)
    def export() -> str:
        if registry is None:
            return ""
        buf = io.StringIO()
        registry.export_jsonl(buf)
        return buf.getvalue()

    @app.post("/control/freeze", dependencies=[Depends(operator)])
    def freeze(req: FreezeRequest) -> dict[str, Any]:
        assert runtime is not None
        runtime.set_frozen(req.frozen)
        return {"frozen": runtime.frozen}

    @app.post("/control/rollback", dependencies=[Depends(operator)])
    def rollback() -> dict[str, Any]:
        assert runtime is not None
        try:
            runtime.force_rollback()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"champion_version": pointer.current().version}

    @app.post("/control/approve", dependencies=[Depends(operator)])
    def approve(req: ApproveRequest) -> dict[str, Any]:
        assert runtime is not None
        try:
            runtime.approve() if req.approve else runtime.reject_pending()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"champion_version": pointer.current().version}

    return app
