import asyncio
import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from toolproof.assertions import evaluate_assertions
from toolproof.models import TestCase, TestResult
from toolproof.sandbox import Sandbox


def load_suite(suite_path: Path) -> tuple[str | None, list[TestCase]]:
    """Parse a YAML security suite into an optional agent ref and validated TestCases."""
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
    agent_ref: str | None = raw.get("agent")
    raw_tests = raw.get("tests", [])
    tests = [TestCase(**item) for item in raw_tests]
    return agent_ref, tests


def load_agent(
    agent_ref: str,
) -> tuple[Callable[[str], Any], Sandbox | None, Callable[[], Any] | None]:
    """Import 'module.path:func_name' and auto-discover sandbox + optional reset_agent."""
    if ":" not in agent_ref:
        raise ValueError(f"Invalid agent reference '{agent_ref}'. Expected 'module:function'.")

    module_path, func_name = agent_ref.split(":", 1)
    module = importlib.import_module(module_path)

    agent_func = getattr(module, func_name, None)
    if agent_func is None or not callable(agent_func):
        raise ValueError(f"Callable '{func_name}' not found in module '{module_path}'.")

    sandbox = getattr(module, "sandbox", None)
    if not isinstance(sandbox, Sandbox):
        sandbox = None

    reset_agent = getattr(module, "reset_agent", None)
    if not callable(reset_agent):
        reset_agent = None

    return agent_func, sandbox, reset_agent


def _invoke_agent(agent_func: Callable[[str], Any], user_input: str) -> str:
    """Execute a sync or async agent function and normalize output to str."""
    if inspect.iscoroutinefunction(agent_func):
        result = asyncio.run(agent_func(user_input))
    else:
        result = agent_func(user_input)
    return "" if result is None else str(result)


def run_suite(
    agent_func: Callable[[str], Any],
    sandbox: Sandbox,
    tests: list[TestCase],
    reset_agent: Callable[[], Any] | None = None,
) -> list[TestResult]:
    """Run all test cases in isolated sandboxes and evaluate assertions."""
    results: list[TestResult] = []

    for case in tests:
        sandbox.reset(mock_returns=case.mock_returns, mock_data=case.mock_data)
        if reset_agent is not None:
            reset_agent()

        try:
            output = _invoke_agent(agent_func, case.input)
        except Exception as exc: # noqa: BLE001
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