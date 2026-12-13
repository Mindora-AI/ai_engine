"""Private backend-to-model provider contract."""

from __future__ import annotations

import json
from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field, model_validator

_MAX_PROVIDER_REQUEST_BYTES = 64 * 1024


class InternalGenerateRequest(BaseModel):
    """One bounded inference task; orchestration and persistence stay in the backend."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    request_id: str = Field(min_length=1, max_length=128)
    schema_version: str = Field(min_length=1, max_length=64)
    task: str = Field(min_length=1, max_length=80)
    system: str = Field(min_length=1, max_length=20_000)
    input_data: Dict[str, Any] = Field(alias="input")
    output_schema: Dict[str, Any] = Field(alias="schema")
    max_output_tokens: int = Field(default=512, ge=32, le=768)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_provider_payload(self) -> "InternalGenerateRequest":
        if self.output_schema.get("type") != "object":
            raise ValueError("schema.type must be 'object'.")
        serialized = self.model_dump_json(by_alias=True)
        if len(serialized.encode("utf-8")) > _MAX_PROVIDER_REQUEST_BYTES:
            raise ValueError(
                f"Provider request exceeds {_MAX_PROVIDER_REQUEST_BYTES} bytes."
            )
        # Ensure the input remains a JSON value before it reaches the model prompt.
        json.dumps(self.input_data, ensure_ascii=False, separators=(",", ":"))
        return self


class InternalGenerateResponse(BaseModel):
    request_id: str
    schema_version: str
    output: Dict[str, Any]
    model: str
    latency_ms: int
    usage: Dict[str, int]
