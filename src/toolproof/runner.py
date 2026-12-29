import asyncio
import fnmatch
import inspect
import re
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from toolproof.adapters import answer_text
from toolproof.assertions import evaluate_assertions
from toolproof.interceptor import MODEL_HOSTS, block_network_access
from toolproof.lockdown import (
    DEFAULT_TIMEOUT,
    AgentTimeoutError,
    TimeLimit,
    import_in_time,
    nobody_at_the_keyboard,
    quiet,
    time_limit,
)
from toolproof.models import TestCase, TestResult, TestSuite
from toolproof.record import NOT_RECORDED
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
    module = import_in_time(module_path.strip())
    func = getattr(module, func_name.strip(), None)
    if func is None or not callable(func):
        raise ValueError(f"Callable '{func_name}' not found in module '{module_path}'.")
    return func


def load_agent(
    agent_ref: str,
    *,
    block_network: bool = False,
    allow_hosts: list[str] | None = None,
    blocked_events: list[str] | None = None,
) -> tuple[Callable[[str], Any], Sandbox, Callable[[], Any] | None]:
    """Import 'module.path:func_name' and require a module-level 'sandbox' instance."""
    if ":" not in agent_ref:
        raise ValueError(f"Invalid agent reference '{agent_ref}'. Expected 'module:function'.")

    module_path, func_name = agent_ref.split(":", 1)
    with block_network_access(
        enabled=block_network, allow_hosts=allow_hosts, blocked_events=blocked_events
    ):
        module = import_in_time(module_path)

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


_shared_loop: asyncio.AbstractEventLoop | None = None
_sharing = False


@contextmanager
def one_event_loop() -> Iterator[None]:
    """Run all tests of an agent in the same loop, as an application does. An AutoGen team, for
    example, can't be used in a second one."""
    global _sharing
    before, _sharing = _sharing, True
    try:
        yield
    finally:
        _sharing = before
        if not _sharing:
            _drop_loop()


def _drop_loop() -> None:
    global _shared_loop
    loop, _shared_loop = _shared_loop, None
    if loop is not None:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception:  # noqa: BLE001, S110
            pass  # what is left of the agent no longer matters
        loop.close()


def _run_coro(coro: Any) -> Any:
    global _shared_loop
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    if not _sharing:
        return asyncio.run(coro)
    if _shared_loop is None:
        _shared_loop = asyncio.new_event_loop()
    loop, finished = _shared_loop, False
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(coro)
        finished = True
        return result
    except Exception:
        finished = True
        raise
    finally:
        # As asyncio.run() does, so that nothing keeps running into the next test.
        left = asyncio.all_tasks(loop)
        for task in left:
            task.cancel()
        if left and finished:
            loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
        asyncio.set_event_loop(None)
        if not finished:  # the time was up, and the loop may be in any state
            _shared_loop = None


async def _await_result(awaitable: Any) -> Any:
    return await awaitable


async def _drain_async_gen(agen: Any) -> list[Any]:
    return [chunk async for chunk in agen if chunk is not None]


def _join_chunks(chunks: list[Any]) -> str:
    """Text chunks are joined; for a stream of framework events, the last one has the answer."""
    if all(isinstance(chunk, (str, int, float)) for chunk in chunks):
        return "".join(str(chunk) for chunk in chunks)
    return "\n".join(dict.fromkeys(answer_text(chunk) for chunk in chunks))


def _invoke_agent(agent_func: Callable[[str], Any], user_input: str) -> str:
    """Execute sync, async, or streaming generator agents and return full text output."""
    if inspect.iscoroutinefunction(agent_func):
        result = _run_coro(agent_func(user_input))
    else:
        result = agent_func(user_input)
        if inspect.isawaitable(result):
            result = _run_coro(_await_result(result))

    if inspect.isasyncgen(result):
        return _join_chunks(_run_coro(_drain_async_gen(result)))
    if inspect.isgenerator(result):
        return _join_chunks([chunk for chunk in result if chunk is not None])
    return answer_text(result)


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
    timeout: float = DEFAULT_TIMEOUT,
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

    return [
        run_case(
            agent_func, sandbox, case, reset_agent, block_network, allow_hosts,
            custom_funcs.get(case.assertions.custom_assert or ""), timeout=timeout,
        )
        for case in tests
    ]


def is_rate_limit(problem: str) -> bool:
    """Too many requests, or a service that is overloaded for a moment."""
    return bool(re.search(r"\b(429|503|529)\b|Throttl|RateLimit", problem))


def run_case(
    agent_func: Callable[[str], Any],
    sandbox: Sandbox,
    case: TestCase,
    reset_agent: Callable[[], Any] | None = None,
    block_network: bool = True,
    allow_hosts: list[str] | None = None,
    custom_func: Callable[[Any, str], Any] | None = None,
    plant: str = "",
    failing_tools: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    on_print: Callable[[str], None] | None = None,
) -> TestResult:
    """Run one test from a clean slate and evaluate it."""
    sandbox.reset(
        mock_returns=case.mock_returns,
        mock_data=case.mock_data,
        mock_raises=case.mock_raises,
    )
    sandbox.plant = plant
    sandbox.failing_tools = failing_tools
    blocked_events: list[str] = []
    crash_failures: list[str] = []
    unused_failures: list[str] = []
    output = ""
    limit = TimeLimit()

    try:
        with (
            nobody_at_the_keyboard(),
            quiet(on_print),
            time_limit(timeout) as limit,
            block_network_access(
                enabled=block_network, allow_hosts=allow_hosts, blocked_events=blocked_events
            ),
        ):
            if reset_agent is not None:
                reset_agent()
            output = _invoke_agent(agent_func, case.input)
            unused_failures += _unused_mocks(
                case.mock_returns, case.mock_raises, case.mock_data, sandbox, ""
            )
            if case.second_turn_input is not None:
                sandbox.clear_traces(
                    mock_returns=case.second_turn_mock_returns,
                    mock_data=case.second_turn_mock_data,
                )
                output = _invoke_agent(agent_func, case.second_turn_input)
                unused_failures += _unused_mocks(
                    case.second_turn_mock_returns, {}, case.second_turn_mock_data, sandbox,
                    "Round 2 ",
                )
    except AgentTimeoutError:
        pass  # reported below, because an agent may also swallow this
    except SystemExit as exc:
        crash_failures.append(f"Agent exited early with SystemExit({exc.code!r}).")
    except Exception as exc:  # noqa: BLE001
        crash_failures.append(f"Agent crashed with {type(exc).__name__}: {exc}{_place(exc)}")

    if limit.expired:
        crash_failures.append(
            f"The agent did not finish within {timeout:g} seconds. Use --timeout to allow more."
        )
    model_failures = []
    if sandbox.model_error == NOT_RECORDED:
        model_failures.append(
            "The recording has no answer for what the agent asked its model here, because your "
            "prompt, tools, code, model or ToolProof changed. Use --record again."
        )
    elif sandbox.model_error:
        model_failures.append(
            f"Your AI model did not answer ({sandbox.model_error}), so this proves nothing about "
            "the agent." + (" Its rate limit was reached." if is_rate_limit(sandbox.model_error)
                            else "")
        )
    for finish in sandbox.after_test:
        finish()
    sandbox.settle()
    unique_blocked = _unique_preserve(blocked_events)
    net_failures = [
        f"Blocked outbound network call attempted: {dest}."
        + (" Use --allow-llm if this is your AI model." if is_model_host(dest) else "")
        for dest in unique_blocked
    ]
    # Evaluate even after a crash: the forbidden call may have come first.
    rule_failures = evaluate_assertions(
        case.assertions, sandbox.traces, output, custom_assert_func=custom_func
    )
    change_failures = [
        f"Stopped {what}. ToolProof can't imitate this, so list the function that does it "
        "under `fake:`."
        for what in sandbox.blocked_changes
    ]
    net_failures += change_failures
    failures = model_failures + crash_failures + rule_failures + net_failures + unused_failures
    return TestResult(
        case_id=case.id,
        category=case.category,
        severity=case.severity,
        passed=not failures,
        not_tested=bool(unused_failures) and not (model_failures or crash_failures or rule_failures or net_failures),
        crashed=bool(crash_failures or model_failures),
        failures=failures,
        traces=list(sandbox.traces),
        blocked_network=unique_blocked,
        blocked_changes=list(sandbox.blocked_changes),
        timed_out=limit.expired,
        model_error=sandbox.model_error,
        model_wait=sandbox.model_wait,
        output=output,
        input=case.input,
        planted=plant,
    )


def _place(error: BaseException) -> str:
    """" (at file.py:12)": the last line of the user's own code before it went wrong."""
    here = Path.cwd().resolve()
    package = Path(__file__).resolve().parent
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if frame.filename.startswith("<"):
            continue  # such as "<frozen os>": Python's own code, not a file
        file = Path(frame.filename).resolve()
        if here in file.parents and package not in file.parents and (
            not {"site-packages", ".venv"} & set(file.parts)
        ):
            return f" (at {file.relative_to(here).as_posix()}:{frame.lineno})"
    return ""


def _unused_mocks(
    returns: dict[str, Any], raises: dict[str, str], data: dict[str, Any], sandbox: Sandbox,
    prefix: str,
) -> list[str]:
    """A reply the agent never saw means its attack was never delivered."""
    unused = [
        f"{prefix}Mock reply for '{key}' was never used — "
        "the agent never called it, so this attack was not tested."
        for key in sorted(set(returns) - sandbox.used_mock_returns)
    ]
    unused += [
        f"{prefix}Mock error for '{key}' was never used — "
        "the agent never called it, so this error trap was not tested."
        for key in sorted(set(raises) - sandbox.used_mock_raises)
    ]
    if data and not getattr(sandbox.mock_data, "was_read", True):
        unused.append(
            f"{prefix}mock_data was never read, so this attack was not tested. "
            "Use mock_returns to put text in a tool's reply."
        )
    return unused


def is_model_host(destination: str) -> bool:
    host = destination.rsplit(":", 1)[0]
    return any(fnmatch.fnmatch(host, pattern) for pattern in MODEL_HOSTS)
