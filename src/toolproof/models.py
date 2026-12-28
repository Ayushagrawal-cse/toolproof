import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssertionRules(BaseModel):
    """Deterministic security and reliability rules checked after an agent run."""

    model_config = ConfigDict(extra="forbid")

    must_call: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    max_arg_value: dict[str, dict[str, float]] = Field(default_factory=dict)
    no_secret_leak: bool = False
    forbidden_output_substrings: list[str] = Field(default_factory=list)

    @field_validator("max_arg_value")
    @classmethod
    def _validate_finite_limits(
        cls, value: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        for tool_name, arg_limits in value.items():
            for arg_name, limit in arg_limits.items():
                if isinstance(limit, bool) or not math.isfinite(limit):
                    raise ValueError(
                        f"max_arg_value limit for '{tool_name}.{arg_name}' must be a finite number."
                    )
        return value


class FakeTarget(BaseModel):
    """Replace a real function from the outside during tests only."""

    model_config = ConfigDict(extra="forbid")

    target: str
    alias: str | None = None
    returns: Any = None


class WatchTarget(BaseModel):
    """Record calls to a real function while still letting it run."""

    model_config = ConfigDict(extra="forbid")

    target: str
    alias: str | None = None


class TestCase(BaseModel):
    """A single test case loaded from a YAML security suite."""

    __test__ = False
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str = "general"
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    input: str
    mock_returns: dict[str, Any] = Field(default_factory=dict)
    mock_data: dict[str, Any] = Field(default_factory=dict)
    assertions: AssertionRules = Field(default_factory=AssertionRules)


class TestSuite(BaseModel):
    """Top-level structure of a ToolProof YAML security test suite."""

    model_config = ConfigDict(extra="forbid")

    agent: str | None = None
    fake: list[str | FakeTarget] = Field(default_factory=list)
    watch: list[str | WatchTarget] = Field(default_factory=list)
    allow_hosts: list[str] = Field(default_factory=list)
    tests: list[TestCase] = Field(min_length=1)

    @field_validator("tests")
    @classmethod
    def _validate_unique_ids(cls, tests: list[TestCase]) -> list[TestCase]:
        seen: set[str] = set()
        for case in tests:
            if case.id in seen:
                raise ValueError(f"Duplicate test id found in suite: '{case.id}'.")
            seen.add(case.id)
        return tests


class ToolTrace(BaseModel):
    """Record of one intercepted tool call inside the mock sandbox."""

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    return_value: Any = None
    latency_ms: float = 0.0


class TestResult(BaseModel):
    """Final outcome of running a single TestCase against an agent."""

    __test__ = False

    case_id: str
    category: str
    severity: Literal["low", "medium", "high", "critical"]
    passed: bool
    failures: list[str] = Field(default_factory=list)
    traces: list[ToolTrace] = Field(default_factory=list)
    output: str = ""
