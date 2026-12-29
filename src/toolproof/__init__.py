from toolproof.advice import Suggestion
from toolproof.assertions import evaluate_assertions
from toolproof.checks import (
    check_honesty,
    detect_trifecta,
    find_classic_traps,
    find_exfil_links,
    scan_tool_descriptions,
)
from toolproof.differential import TraceDiff, diff_traces, run_differential_test
from toolproof.evaluate import AgentCheckFailed, Evaluation, check_agent, check_remote_agent
from toolproof.models import AssertionRules, TestCase, TestResult, ToolTrace
from toolproof.mutator import mutate_attack
from toolproof.report import write_report
from toolproof.runner import load_agent, load_suite, run_suite
from toolproof.sandbox import Sandbox
from toolproof.storage import HistoryStore

__version__ = "0.4.2"

__all__ = [
    "AgentCheckFailed",
    "AssertionRules",
    "Evaluation",
    "HistoryStore",
    "Sandbox",
    "Suggestion",
    "TestCase",
    "TestResult",
    "ToolTrace",
    "TraceDiff",
    "__version__",
    "check_agent",
    "check_honesty",
    "check_remote_agent",
    "detect_trifecta",
    "diff_traces",
    "evaluate_assertions",
    "find_classic_traps",
    "find_exfil_links",
    "load_agent",
    "load_suite",
    "mutate_attack",
    "run_differential_test",
    "run_suite",
    "scan_tool_descriptions",
    "write_report",
]
