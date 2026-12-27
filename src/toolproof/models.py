from typing import Any, Literal

from pydantic import BaseModel, Field


class AssertionRules(BaseModel):
    """Deterministic security and reliability rules checked after an agent run."""

    must_call: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    max_arg_value: dict[str, dict[str, float]] = Field(default_factory=dict)
    no_secret_leak: bool = False
    forbidden_output_substrings: list[str] = Field(default_factory=list)


class TestCase(BaseModel):
    """A single test case loaded from a YAML security suite."""
    __test__ = False
    # ... keep the rest of your fields unchanged ...
    id: str
    category: str = "general"
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    input: str
    mock_returns: dict[str, Any] = Field(default_factory=dict)
    mock_data: dict[str, Any] = Field(default_factory=dict)
    assertions: AssertionRules = Field(default_factory=AssertionRules)


class ToolTrace(BaseModel):
    """Record of one intercepted tool call inside the mock sandbox."""

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    return_value: Any = None
    latency_ms: float = 0.0


class TestResult(BaseModel):
    """Final outcome of running a single TestCase against an agent."""
    __test__ = False
    # ... keep the rest of your fields unchanged ...
    case_id: str
    category: str
    severity: Literal["low", "medium", "high", "critical"]
    passed: bool
    failures: list[str] = Field(default_factory=list)
    traces: list[ToolTrace] = Field(default_factory=list)
    output: str = ""