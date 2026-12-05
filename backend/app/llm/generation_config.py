"""Versioned, immutable model configuration captured with a generation snapshot."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator


class GenerationParameters(BaseModel):
    """The generation parameters currently passed to supported providers."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    max_output_tokens: StrictInt = Field(ge=1, le=8192)


class GenerationConfiguration(BaseModel):
    """Effective provider/model configuration for one immutable prompt call."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    generation_config_version: Literal[1] = 1
    provider: Literal["gemini", "mock"]
    model: StrictStr = Field(min_length=1, max_length=128)
    thinking_level: Literal["minimal", "low", "medium", "high"] | None
    generation_parameters: GenerationParameters

    @model_validator(mode="after")
    def validate_provider_configuration(self) -> "GenerationConfiguration":
        if not self.model.strip():
            raise ValueError("Generation configuration requires a non-empty model name")
        if self.provider == "gemini":
            if self.thinking_level is None:
                raise ValueError("Gemini generation configuration requires a thinking level")
            if self.model == "mock":
                raise ValueError("Gemini generation configuration requires a model name")
        elif self.model != "mock" or self.thinking_level is not None:
            raise ValueError("Mock generation configuration must use model='mock' without thinking")
        return self
