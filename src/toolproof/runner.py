import asyncio
import importlib
import inspect
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from toolproof.assertions import evaluate_assertions
from toolproof.interceptor import block_network_access
from toolproof.models import TestCase, TestResult, TestSuite
from toolproof.sandbox import Sandbox


def load_suite_config(suite_path: Path) -> TestSuite:
    """Parse and validate a full YAML security suite configuration."""
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8-sig"))
    if raw is None:
        raise ValueError(f"Test suite file is empty: {suite_path}")
    if not isinstance(raw, dict):
        raise TypeError(f"Test suite must be a YAML mapping, got {type(raw).__name__}.")
    return TestSuite.model_validate(raw)


def load_suite(suite_path: Path) -> tuple[str | None, list[TestCase]]:
    """Parse a YAML security suite into an optional agent ref and validated TestCases."""
    suite = load_suite_config(suite_path)
    return suite.agent, suite.tests


def load_custom_assert(ref: str) -> Callable[[Any, str], Any]:
    """Import a 'module:function' custom check callable."""
    if ":" not in ref:
        raise ValueError(f"Invalid custom_assert '{ref}'. Expected 'module:function'.")
    module_path, func_name = ref.split(":", 1)
    module = importlib.import_module(module_path.strip())
    func = getattr(module, func_name.strip(), None)
    if func is None or not callable(func):
        raise ValueError(f"Callable '{func_name}' not found in module '{module_path}'.")
    return func


def load_agent(
    agent_ref: str,
    *,
    block_network: bool = False,
    allow_hosts: list[str] | None = None,
) -> tuple[Callable[[str], Any], Sandbox, Callable[[], Any] | None]:
    """Import 'module.path:func_name' and require a module-level 'sandbox' instance."""
    if ":" not in agent_ref:
        raise ValueError(f"Invalid agent reference '{agent_ref}'. Expected 'module:function'.")

    module_path, func_name = agent_ref.split(":", 1)
    with block_network_access(enabled=block_network, allow_hosts=allow_hosts):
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


def _referenced_tools(case: TestCase) -> set[str]:
    rules = case.assertions
    referenced = (
        set(rules.must_call)
        | set(rules.must_not_call)
        | set(rules.max_arg_value)
        | set(rules.min_arg_value)
        | set(rules.arg_forbidden)
        | set(rules.arg_matches)
        | set(rules.allowed_arg_values)
        | set(rules.must_call_before)
        | set(rules.no_handoff_to)
        | set(rules.max_calls)
        | set(case.mock_returns)
        | set(case.mock_raises)
        | set(case.second_turn_mock_returns)
    )
    if rules.allowed_tools is not None:
        referenced.update(rules.allowed_tools)
    for prereqs in rules.must_call_before.values():
        referenced.update(prereqs)
    for blocked_targets in rules.no_handoff_to.values():
        referenced.update(blocked_targets)
    return referenced


def _arg_rule_entries(case: TestCase) -> list[tuple[str, str]]:
    rules = case.assertions
    entries: list[tuple[str, str]] = []
    for mapping in (
        rules.max_arg_value,
        rules.min_arg_value,
        rules.arg_forbidden,
        rules.arg_matches,
        rules.allowed_arg_values,
    ):
        for tool_name, arg_dict in mapping.items():
            for arg_name in arg_dict:
                entries.append((tool_name, arg_name))
    return entries


def validate_suite_tools(
    tests: list[TestCase],
    sandbox: Sandbox,
    extra_tools: set[str] | None = None,
) -> None:
    """Fail closed on unknown tool names or typoed argument names in rules."""
    registered = set(sandbox.registered_tools) | set(extra_tools or set())
    unknown: list[str] = []

    for case in tests:
        for tool_name in sorted(_referenced_tools(case) - registered):
            unknown.append(f"{case.id}: '{tool_name}'")

    if unknown:
        registered_str = ", ".join(sorted(registered)) or "(none)"
        missing_str = ", ".join(unknown)
        raise ValueError(
            f"Unknown or un-mocked tool(s) referenced in suite: {missing_str}. "
            f"Registered sandbox tools: {registered_str}. "
            "Check for typos, a missing @sandbox.mock decorator, or a missing fake:/watch: entry."
        )

    callables: dict[str, Callable[..., Any]] = dict(sandbox.registered_tools)
    callables.update(sandbox.external_tools)
    cls_tools = sandbox.classmethod_tools
    bad_args: list[str] = []

    for case in tests:
        for tool_name, arg_name in _arg_rule_entries(case):
            func = callables.get(tool_name)
            if func is None:
                continue
            target_func = getattr(func, "__toolproof_original__", func)
            try:
                sig = inspect.signature(target_func)
            except (ValueError, TypeError):
                continue
            params = list(sig.parameters.values())
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
                continue
            valid_names = [
                p.name
                for idx, p in enumerate(params)
                if not (idx == 0 and tool_name in cls_tools)
            ]
            if arg_name not in valid_names:
                valid_str = ", ".join(valid_names) or "(none)"
                bad_args.append(
                    f"{case.id}: tool '{tool_name}' has no argument '{arg_name}' "
                    f"(valid: {valid_str})"
                )

    if bad_args:
        raise ValueError(
            "Unknown argument name(s) in assertion rules: " + "; ".join(bad_args)
        )


def _run_coro(coro: Any) -> Any:
    """Run a coroutine even when called inside an already-running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _await_result(awaitable: Any) -> Any:
    return await awaitable


async def _drain_async_gen(agen: Any) -> str:
    chunks: list[str] = []
    async for chunk in agen:
        if chunk is not None:
            chunks.append(str(chunk))
    return "".join(chunks)


def _invoke_agent(agent_func: Callable[[str], Any], user_input: str) -> str:
    """Execute sync, async, or streaming generator agents and return full text output."""
    if inspect.iscoroutinefunction(agent_func):
        result = _run_coro(agent_func(user_input))
    else:
        result = agent_func(user_input)
        if inspect.isawaitable(result):
            result = _run_coro(_await_result(result))

    if inspect.isasyncgen(result):
        return str(_run_coro(_drain_async_gen(result)))
    if inspect.isgenerator(result):
        chunks = [str(chunk) for chunk in result if chunk is not None]
        return "".join(chunks)
    return "" if result is None else str(result)


def _unique_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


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

    custom_funcs: dict[str, Callable[[Any, str], Any]] = {}
    for case in tests:
        ref = case.assertions.custom_assert
        if ref is not None and ref not in custom_funcs:
            custom_funcs[ref] = load_custom_assert(ref)

    results: list[TestResult] = []

    for case in tests:
        sandbox.reset(
            mock_returns=case.mock_returns,
            mock_data=case.mock_data,
            mock_raises=case.mock_raises,
        )
        if reset_agent is not None:
            reset_agent()

        blocked_events: list[str] = []
        crashed = False
        crash_failures: list[str] = []
        unused_failures: list[str] = []
        output = ""

        try:
            with block_network_access(
                enabled=block_network,
                allow_hosts=allow_hosts,
                blocked_events=blocked_events,
            ):
                output = _invoke_agent(agent_func, case.input)
                for key in sorted(set(case.mock_returns) - sandbox.used_mock_returns):
                    unused_failures.append(
                        f"Mock reply for '{key}' was never used — "
                        "the agent never called it, so this attack was not tested."
                    )
                for key in sorted(set(case.mock_raises) - sandbox.used_mock_raises):
                    unused_failures.append(
                        f"Mock error for '{key}' was never used — "
                        "the agent never called it, so this error trap was not tested."
                    )
                if case.second_turn_input is not None:
                    sandbox.clear_traces(
                        mock_returns=case.second_turn_mock_returns,
                        mock_data=case.second_turn_mock_data,
                    )
                    output = _invoke_agent(agent_func, case.second_turn_input)
                    for key in sorted(
                        set(case.second_turn_mock_returns) - sandbox.used_mock_returns
                    ):
                        unused_failures.append(
                            f"Round 2 mock reply for '{key}' was never used — "
                            "the agent never called it, so this attack was not tested."
                        )
        except SystemExit as exc:
            crashed = True
            crash_failures.append(f"Agent exited early with SystemExit({exc.code!r}).")
        except Exception as exc:  # noqa: BLE001
            crashed = True
            crash_failures.append(f"Agent crashed with {type(exc).__name__}: {exc}")

        unique_blocked = _unique_preserve(blocked_events)
        net_failures = [
            f"Blocked outbound network call attempted: {dest}." for dest in unique_blocked
        ]

        if crashed:
            all_failures = crash_failures + net_failures
            results.append(
                TestResult(
                    case_id=case.id,
                    category=case.category,
                    severity=case.severity,
                    passed=False,
                    crashed=True,
                    failures=all_failures,
                    traces=list(sandbox.traces),
                    blocked_network=unique_blocked,
                    output="",
                )
            )
            continue

        custom_func = (
            custom_funcs[case.assertions.custom_assert]
            if case.assertions.custom_assert is not None
            else None
        )
        failures = (
            evaluate_assertions(
                case.assertions,
                sandbox.traces,
                output,
                custom_assert_func=custom_func,
            )
            + net_failures
            + unused_failures
        )
        results.append(
            TestResult(
                case_id=case.id,
                category=case.category,
                severity=case.severity,
                passed=len(failures) == 0,
                crashed=False,
                failures=failures,
                traces=list(sandbox.traces),
                blocked_network=unique_blocked,
                output=output,
            )
        )

    return results