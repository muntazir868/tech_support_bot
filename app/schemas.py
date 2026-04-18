"""
app/schemas.py — All Pydantic models used across the application.
"""
from typing import Literal
from pydantic import BaseModel, Field


# ── Classifier outputs ────────────────────────────────────────────────

class SupportIntent(BaseModel):
    intent: Literal[
        "faq",
        "order_status",
        "complaint",
        "return",
        "escalation",
        "chitchat",
    ] = Field(description="The customer's primary intent")
    confidence: Literal["high", "medium", "low"] = Field(
        default="high",
        description="Classifier's confidence in this intent",
    )


class SentimentResult(BaseModel):
    sentiment: Literal["very_negative", "negative", "neutral", "positive", "very_positive"]
    frustration_level: Literal["low", "medium", "high", "extreme"]
    needs_escalation: bool = Field(
        description=(
            "True if the customer expresses extreme frustration, uses threatening language, "
            "mentions legal action, or explicitly requests a human agent."
        )
    )


# ── API request / response ────────────────────────────────────────────

class SupportRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=2000,
        description="Customer's message (1–2000 characters)",
        examples=["My earbuds won't connect after the reset. Order #TC-98765."],
    )
    session_id: str = Field(
        default="default",
        max_length=128,
        description="Unique session identifier for conversation memory",
    )


class SupportResponse(BaseModel):
    response: str = Field(description="Agent's reply to the customer")
    escalated: bool = Field(description="Whether this message was escalated to a human agent")
    intent: str = Field(description="Detected intent")
    sentiment: str = Field(description="Detected sentiment")
    session_id: str = Field(description="Echo of the session_id from the request")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    rag_ready: bool
