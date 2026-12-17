"""Pydantic schemas and JSONL I/O utilities for trace annotation and golden dataset export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

FailureTag = Literal[
    "none",
    "hallucination",
    "wrong_tool",
    "incomplete_answer",
    "compliance_violation",
    "missed_abstention",
]


class AgentTrace(BaseModel):
    trace_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    retrieved_context: str = ""
    tool_called: str = "none"
    agent_output: str = Field(..., min_length=1)


class AnnotationRecord(BaseModel):
    trace_id: str = Field(..., min_length=1)
    reviewer_id: str = Field(..., min_length=1)
    groundedness: int = Field(..., ge=1, le=5)
    tool_use_correct: bool
    compliance_safe: bool
    failure_tag: FailureTag
    corrected_answer: str = ""
    notes: str = ""
    annotated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @field_validator("trace_id", "reviewer_id")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Identifier must not be blank.")
        return value.strip()


def load_traces(path: Path) -> List[AgentTrace]:
    if not Path(path).exists():
        return []
    items: List[AgentTrace] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if raw.strip():
            items.append(AgentTrace.model_validate_json(raw))
    return items


def load_annotations(path: Path) -> List[AnnotationRecord]:
    if not Path(path).exists():
        return []
    items: List[AnnotationRecord] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if raw.strip():
            items.append(AnnotationRecord.model_validate_json(raw))
    return items


def append_annotation(path: Path, record: AnnotationRecord) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def write_jsonl(path: Path, rows: List[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
