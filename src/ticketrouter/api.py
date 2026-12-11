"""FastAPI wrapper for ticket classification, routing, batching, and model info."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ticketrouter.config import get_settings
from ticketrouter.llm_provider import get_llm_provider
from ticketrouter.models import ClassificationResult, RoutingDecision
from ticketrouter.pipeline import classify_text, load_model_bundle
from ticketrouter.redaction import redact_pii
from ticketrouter.router import route_ticket

logger = logging.getLogger("ticketrouter.api")


class TicketRequest(BaseModel):
    """Single support ticket request body."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Ticket text must not be empty or whitespace-only")
        return value


class BatchTicketRequest(BaseModel):
    """Batch ticket routing request body."""

    model_config = ConfigDict(extra="forbid")

    tickets: list[TicketRequest] = Field(..., min_length=1)


def create_app(model_dir: Path | None = None) -> FastAPI:
    """Create FastAPI app with CORS restricted to local Vite origin."""
    settings = get_settings()
    resolved_model_dir = model_dir or Path(settings.model_dir)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.model_dir = resolved_model_dir
        try:
            application.state.bundle = load_model_bundle(resolved_model_dir)
        except FileNotFoundError:
            application.state.bundle = None
        yield

    application = FastAPI(
        title="Support Ticket NLP/LLM Pipeline",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_bundle(request: Request) -> dict[str, Any]:
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model bundle not trained yet. Run `ticketrouter train` first.",
            )
        return bundle

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "synthetic": True}

    @application.post("/api/tickets/classify", response_model=ClassificationResult)
    def classify_endpoint(body: TicketRequest, request: Request) -> ClassificationResult:
        if len(body.text) > settings.max_ticket_chars:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Ticket exceeds {settings.max_ticket_chars} character limit",
            )
        bundle = _require_bundle(request)
        redacted = redact_pii(body.text).redacted_text
        logger.info("classify text=%s", redacted[:120])
        return classify_text(body.text, bundle)

    @application.post("/api/tickets/route", response_model=RoutingDecision)
    def route_endpoint(body: TicketRequest, request: Request) -> RoutingDecision:
        if len(body.text) > settings.max_ticket_chars:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Ticket exceeds {settings.max_ticket_chars} character limit",
            )
        bundle = _require_bundle(request)
        redacted = redact_pii(body.text).redacted_text
        logger.info("route text=%s", redacted[:120])
        return route_ticket(body.text, bundle)

    @application.post("/api/tickets/batch", response_model=list[RoutingDecision])
    def batch_endpoint(body: BatchTicketRequest, request: Request) -> list[RoutingDecision]:
        if len(body.tickets) > settings.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Batch exceeds max_batch_size={settings.max_batch_size}",
            )
        for item in body.tickets:
            if len(item.text) > settings.max_ticket_chars:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Ticket exceeds {settings.max_ticket_chars} character limit",
                )
        bundle = _require_bundle(request)
        return [route_ticket(item.text, bundle) for item in body.tickets]

    @application.get("/api/model/info")
    def model_info(request: Request) -> dict[str, Any]:
        provider = get_llm_provider(settings)
        m_dir: Path = request.app.state.model_dir
        meta_path = m_dir / "ticket_bundle.meta.json"
        eval_path = m_dir / "evaluation_report.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        eval_data = (
            json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
        )
        return {
            "synthetic": True,
            "data_provenance": "seeded synthetic generator (example.com / 555-01xx only)",
            "provider_label": provider.provider_label,
            "model_loaded": getattr(request.app.state, "bundle", None) is not None,
            "metadata": meta,
            "evaluation": eval_data,
        }

    return application


app = create_app()
