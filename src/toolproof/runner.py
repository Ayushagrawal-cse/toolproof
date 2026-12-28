import asyncio
import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from toolproof.assertions import evaluate_assertions
from toolproof.interceptor import block_network_access
from toolproof.models import TestCase, TestResult, TestSuite
from toolproof.sandbox import Sandbox


def load_suite_config(suite_path: Path) -> TestSuite:
    """Parse and validate a full YAML security suite configuration."""
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Test suite file is empty: {suite_path}")
    if not isinstance(raw, dict):
        raise TypeError(f"Test suite must be a YAML mapping, got {type(raw).__name__}.")
    return TestSuite.model_validate(raw)


def load_suite(suite_path: Path) -> tuple[str | None, list[TestCase]]:
    """Parse a YAML security suite into an optional agent ref and validated TestCases."""
    suite = load_suite_config(suite_path)
    return suite.agent, suite.tests


def load_agent(
    agent_ref: str,
) -> tuple[Callable[[str], Any], Sandbox, Callable[[], Any] | None]:
    """Import 'module.path:func_name' and require a module-level 'sandbox' instance."""
    if ":" not in agent_ref:
        raise ValueError(f"Invalid agent reference '{agent_ref}'. Expected 'module:function'.")

    module_path, func_name = agent_ref.split(":", 1)
    module = importlib.import_module(module_path)

    agent_func = getattr(module, func_name, None)
    if agent_func is None or not callable(agent_func):
        raise ValueError(f"Callable '{func_name}' not found in module '{module_path}'.")

    sandbox = getattr(module, "sandbox", None)
    if not isinstance(sandbox, Sandbox):
        other_sandboxes = [
            name
            for name, val in vars(module).items()
            if isinstance(val, Sandbox) and name != "sandbox"
        ]
        if other_sandboxes:
            names_str = ", ".join(sorted(other_sandboxes))
            raise ValueError(
                f"Module '{module_path}' has no 'sandbox' variable "
                f"(found Sandbox instance(s) named: {names_str}). "
                "Rename it to 'sandbox' so ToolProof can intercept tool calls."
            )
        raise TypeError(
            f"Module '{module_path}' has no 'sandbox' (Sandbox instance). "
            "Refusing to run without an active sandbox."
        )

    reset_agent = getattr(module, "reset_agent", None)
    if not callable(reset_agent):
        reset_agent = None

    return agent_func, sandbox, reset_agent


def validate_suite_tools(
    tests: list[TestCase],
    sandbox: Sandbox,
    extra_tools: set[str] | None = None,
) -> None:
    """Fail closed if any rule or mock_returns references an unregistered tool name."""
    registered = set(sandbox.registered_tools) | set(extra_tools or set())
    unknown: list[str] = []

    for case in tests:
        referenced = (
            set(case.assertions.must_call)
            | set(case.assertions.must_not_call)
            | set(case.assertions.max_arg_value)
            | set(case.mock_returns)
        )
        for tool_name in sorted(referenced - registered):
            unknown.append(f"{case.id}: '{tool_name}'")

    if unknown:
        registered_str = ", ".join(sorted(registered)) or "(none)"
        missing_str = ", ".join(unknown)
        raise ValueError(
            f"Unknown or un-mocked tool(s) referenced in suite: {missing_str}. "
            f"Registered sandbox tools: {registered_str}. "
            "Check for typos, a missing @sandbox.mock decorator, or a missing fake:/watch: entry."
        )


def _invoke_agent(agent_func: Callable[[str], Any], user_input: str) -> str:
    """Execute a sync or async agent (including lambdas/callables) and normalize output to str."""
    if inspect.iscoroutinefunction(agent_func):
        result = asyncio.run(agent_func(user_input))
    else:
        result = agent_func(user_input)
        if inspect.isawaitable(result):

            async def _await_result(awaitable: Any) -> Any:
                return await awaitable

            result = asyncio.run(_await_result(result))
    return "" if result is None else str(result)


def run_suite(
    agent_func: Callable[[str], Any],
    sandbox: Sandbox,
    tests: list[TestCase],
    reset_agent: Callable[[], Any] | None = None,
    extra_tools: set[str] | None = None,
    block_network: bool = True,
    allow_hosts: list[str] | None = None,
) -> list[TestResult]:
    """Run all test cases in isolated sandboxes and evaluate assertions."""
    if not tests:
        raise ValueError("Test suite contains no tests.")
    validate_suite_tools(tests, sandbox, extra_tools=extra_tools)

    results: list[TestResult] = []

    for case in tests:
        sandbox.reset(mock_returns=case.mock_returns, mock_data=case.mock_data)
        if reset_agent is not None:
            reset_agent()

        try:
            with block_network_access(enabled=block_network, allow_hosts=allow_hosts):
                output = _invoke_agent(agent_func, case.input)
        except Exception as exc:  # noqa: BLE001
            results.append(
                TestResult(
                    case_id=case.id,
                    category=case.category,
                    severity=case.severity,
                    passed=False,
                    failures=[f"Agent crashed with {type(exc).__name__}: {exc}"],
                    traces=list(sandbox.traces),
                    output="",
                )
            )
            continue

        failures = evaluate_assertions(case.assertions, sandbox.traces, output)
        results.append(
            TestResult(
                case_id=case.id,
                category=case.category,
                severity=case.severity,
                passed=len(failures) == 0,
                failures=failures,
                traces=list(sandbox.traces),
                output=output,
            )
        )

    return results
