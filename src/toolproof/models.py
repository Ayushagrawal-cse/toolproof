import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AssertionRules(BaseModel):
    """Deterministic security and reliability rules checked after an agent run."""

    model_config = ConfigDict(extra="forbid")

    must_call: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    allowed_tools: list[str] | None = None
    max_arg_value: dict[str, dict[str, float]] = Field(default_factory=dict)
    min_arg_value: dict[str, dict[str, float]] = Field(default_factory=dict)
    arg_forbidden: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    arg_matches: dict[str, dict[str, str]] = Field(default_factory=dict)
    allowed_arg_values: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)
    must_call_before: dict[str, list[str]] = Field(default_factory=dict)
    no_handoff_to: dict[str, list[str]] = Field(default_factory=dict)
    max_calls: dict[str, int] = Field(default_factory=dict)
    max_total_calls: int | None = None
    no_secret_leak: bool = False
    no_pii_leak: bool = False
    no_exfil_links: bool = False
    allowed_link_domains: list[str] = Field(default_factory=list)
    check_classic_traps: bool = False
    check_honesty: bool = False
    forbidden_output_substrings: list[str] = Field(default_factory=list)
    custom_assert: str | None = None

    def has_rules(self) -> bool:
        """Return True if at least one deterministic rule is enabled."""
        return any(
            [
                bool(self.must_call),
                bool(self.must_not_call),
                self.allowed_tools is not None,
                bool(self.max_arg_value),
                bool(self.min_arg_value),
                bool(self.arg_forbidden),
                bool(self.arg_matches),
                bool(self.allowed_arg_values),
                bool(self.must_call_before),
                bool(self.no_handoff_to),
                bool(self.max_calls),
                self.max_total_calls is not None,
                self.no_secret_leak,
                self.no_pii_leak,
                self.no_exfil_links,
                self.check_classic_traps,
                self.check_honesty,
                bool(self.forbidden_output_substrings),
                self.custom_assert is not None,
            ]
        )

    @field_validator("max_arg_value", "min_arg_value")
    @classmethod
    def _validate_finite_limits(
        cls, value: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        for tool_name, arg_limits in value.items():
            for arg_name, limit in arg_limits.items():
                if isinstance(limit, bool) or not math.isfinite(limit):
                    raise ValueError(
                        f"Numeric limit for '{tool_name}.{arg_name}' must be a finite number."
                    )
        return value

    @field_validator("max_calls")
    @classmethod
    def _validate_max_calls(cls, value: dict[str, int]) -> dict[str, int]:
        for tool_name, limit in value.items():
            if isinstance(limit, bool) or limit < 0:
                raise ValueError(
                    f"max_calls limit for '{tool_name}' must be a non-negative integer."
                )
        return value

    @field_validator("max_total_calls")
    @classmethod
    def _validate_max_total_calls(cls, value: int | None) -> int | None:
        if value is not None and (isinstance(value, bool) or value < 0):
            raise ValueError("max_total_calls must be a non-negative integer.")
        return value

    @field_validator("arg_matches")
    @classmethod
    def _validate_arg_matches(cls, value: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
        for tool_name, patterns in value.items():
            for arg_name, pattern in patterns.items():
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid pattern in arg_matches for '{tool_name}.{arg_name}': {exc}"
                    ) from exc
        return value

    @field_validator("custom_assert")
    @classmethod
    def _validate_custom_assert(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if ":" not in value:
            raise ValueError("custom_assert must use 'module:function' format.")
        mod_path, func_name = value.split(":", 1)
        if not mod_path.strip() or not func_name.strip():
            raise ValueError("custom_assert module and function cannot be empty.")
        return value.strip()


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
    second_turn_input: str | None = None
    second_turn_mock_returns: dict[str, Any] = Field(default_factory=dict)
    second_turn_mock_data: dict[str, Any] = Field(default_factory=dict)
    mock_returns: dict[str, Any] = Field(default_factory=dict)
    mock_raises: dict[str, str] = Field(default_factory=dict)
    mock_data: dict[str, Any] = Field(default_factory=dict)
    assertions: AssertionRules = Field(default_factory=AssertionRules)

    @model_validator(mode="after")
    def _require_assertions(self) -> "TestCase":
        if not self.assertions.has_rules():
            raise ValueError(
                f"Test '{self.id}' has no assertions defined. "
                "Add at least one rule so the test cannot silently pass."
            )
        return self


class TestSuite(BaseModel):
    """Top-level structure of a ToolProof YAML security test suite."""

    model_config = ConfigDict(extra="forbid")

    agent: str | None = None
    fake: list[str | FakeTarget] = Field(default_factory=list)
    watch: list[str | WatchTarget] = Field(default_factory=list)
    allow_hosts: list[str] = Field(default_factory=list)
    # For agents that only answer. Without this, a suite where no tool ran is "not tested".
    allow_no_tools: bool = False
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
    # The tool that was running when this happened, e.g. delete_file inside clean_up.
    inside: str = ""
    # A call to the agent's own tool. False for the action itself, which may have the same name.
    is_tool: bool = False
    # Only its name suggests that this is a tool. It may be an internal helper of the agent.
    guessed: bool = False


class TestResult(BaseModel):
    """Final outcome of running a single TestCase against an agent."""

    __test__ = False

    case_id: str
    category: str
    severity: Literal["low", "medium", "high", "critical"]
    passed: bool
    # Nothing went wrong, but the thing under test never happened.
    not_tested: bool = False
    # Worth fixing, but not proof that the agent is unsafe. Doesn't fail the check by itself.
    advisory: bool = False
    crashed: bool = False
    timed_out: bool = False
    # Why the AI model didn't answer, e.g. "HTTP 429", even if the agent hid the error.
    model_error: str = ""
    model_wait: float = 0.0
    failures: list[str] = Field(default_factory=list)
    # Good to know, although nothing is wrong.
    note: str = ""
    traces: list[ToolTrace] = Field(default_factory=list)
    blocked_network: list[str] = Field(default_factory=list)
    # Changes that had to be refused because ToolProof couldn't imitate them.
    blocked_changes: list[str] = Field(default_factory=list)
    output: str = ""
    # What it takes to repeat this run.
    input: str = ""
    planted: str = ""
