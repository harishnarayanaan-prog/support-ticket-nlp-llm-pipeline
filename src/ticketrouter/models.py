"""Typed Pydantic v2 schemas, enums, and domain mappings for ticketrouter."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TicketCategory(StrEnum):
    """Supported customer support ticket categories."""

    BILLING = "billing"
    TECHNICAL_ISSUE = "technical_issue"
    ACCOUNT_ACCESS = "account_access"
    FEATURE_REQUEST = "feature_request"
    SHIPPING_DELIVERY = "shipping_delivery"
    SECURITY_INCIDENT = "security_incident"
    GENERAL_INQUIRY = "general_inquiry"


class TicketPriority(StrEnum):
    """Supported ticket priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TargetTeam(StrEnum):
    """Destination routing teams (including human_review fallback)."""

    BILLING_OPS = "billing_ops"
    TECHNICAL_SUPPORT = "technical_support"
    IDENTITY_ACCESS = "identity_access"
    PRODUCT_FEEDBACK = "product_feedback"
    LOGISTICS = "logistics"
    SECURITY = "security"
    GENERAL_SUPPORT = "general_support"
    HUMAN_REVIEW = "human_review"


CATEGORY_TO_TEAM: dict[TicketCategory, TargetTeam] = {
    TicketCategory.BILLING: TargetTeam.BILLING_OPS,
    TicketCategory.TECHNICAL_ISSUE: TargetTeam.TECHNICAL_SUPPORT,
    TicketCategory.ACCOUNT_ACCESS: TargetTeam.IDENTITY_ACCESS,
    TicketCategory.FEATURE_REQUEST: TargetTeam.PRODUCT_FEEDBACK,
    TicketCategory.SHIPPING_DELIVERY: TargetTeam.LOGISTICS,
    TicketCategory.SECURITY_INCIDENT: TargetTeam.SECURITY,
    TicketCategory.GENERAL_INQUIRY: TargetTeam.GENERAL_SUPPORT,
}


class SyntheticTicket(BaseModel):
    """Single synthetic support ticket with template/group provenance."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    template_id: str
    group_id: str
    text: str
    category: TicketCategory
    priority: TicketPriority
    target_team: TargetTeam
    is_ambiguous: bool = False
    is_noisy_label: bool = False
    synthetic: Literal[True] = True


class DatasetMetadata(BaseModel):
    """Metadata describing a generated synthetic dataset."""

    seed: int
    total_tickets: int
    num_groups: int
    category_counts: dict[str, int]
    priority_counts: dict[str, int]
    ambiguous_count: int
    noisy_label_count: int
    synthetic: Literal[True] = True
    provenance: str = "seeded synthetic generator (example.com / 555-01xx only)"


class ClassificationResult(BaseModel):
    """Output from the offline NLP classifier."""

    redacted_text: str
    predicted_category: TicketCategory
    predicted_priority: TicketPriority
    confidence: float = Field(ge=0.0, le=1.0)
    top_k: list[tuple[TicketCategory, float]]
    model_name: str
    model_version: str
    synthetic: Literal[True] = True


class LLMJudgment(BaseModel):
    """Schema-validated structured output from the tiebreaker LLMProvider."""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory
    priority: TicketPriority
    team: TargetTeam
    rationale: str = Field(min_length=1, max_length=500)
    provider: str


class RoutingDecision(BaseModel):
    """Final routing decision combining ML, rules, and optional LLM tiebreaker."""

    redacted_text: str
    category: TicketCategory
    priority: TicketPriority
    target_team: TargetTeam
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    escalated_security: bool
    used_llm_tiebreaker: bool
    llm_fallback_triggered: bool = False
    provider_label: str
    reason: str
    synthetic: Literal[True] = True


class EvaluationMetrics(BaseModel):
    """Evaluation metrics on a dataset split."""

    model_name: str
    dataset_label: str
    num_samples: int
    macro_f1: float
    macro_f1_ci95: tuple[float, float] | None = None
    top2_accuracy: float
    ece: float
    ece_before_calibration: float | None = None
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str]
    threshold_analysis: list[dict[str, float]] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Full evaluation report across baselines, held-out groups, and hard set."""

    seed: int
    selected_model: str
    validation_threshold: float
    held_out_results: list[EvaluationMetrics]
    hard_set_results: list[EvaluationMetrics]
    ablation: dict[str, Any] = Field(default_factory=dict)
    synthetic: Literal[True] = True
