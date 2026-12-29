"""Show an evaluation as text, Markdown, JSON or SARIF (for GitHub code scanning)."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from toolproof.damage import as_mermaid
from toolproof.evaluate import AREAS, Evaluation
from toolproof.models import TestResult


def verdict(evaluation: Evaluation) -> str:
    counts = f"{len(evaluation.failures)} failed, {len(evaluation.warnings)} warnings"
    if evaluation.exit_code == 1:
        return f"UNSAFE: {counts}."
    if evaluation.exit_code == 2:
        return "NOT TESTED: nothing failed, but not everything could be tested."
    warned = f", with {len(evaluation.warnings)} warnings" if evaluation.warnings else ""
    return f"PASS: everything was tested{warned}."


def status(result: TestResult) -> str:
    if result.passed:
        return "PASS"
    if result.not_tested:
        return "NOT TESTED"
    if result.advisory:
        return "WARN"
    return "CRASH" if result.crashed else "FAIL"


def as_text(evaluation: Evaluation) -> str:
    lines = [f"{evaluation.agent}: {verdict(evaluation)}"]
    for result in evaluation.results:
        if not result.passed:
            lines.append(f"  {status(result)}  {result.case_id}")
            lines += [f"        - {failure}" for failure in result.failures]
    lines += [f"  Gap: {gap}" for gap in evaluation.gaps]
    for number, advice in enumerate(evaluation.suggestions, start=1):
        where = f" ({advice.where})" if advice.where else ""
        lines += ["", f"  Fix {number}: {advice.title}{where}", f"    {advice.why}"]
        lines += [f"      {line}" for line in advice.code.splitlines()]
    return "\n".join(lines)


def as_markdown(evaluation: Evaluation) -> str:
    score = "not scored" if evaluation.score is None else f"{evaluation.score}/100"
    lines = [
        f"# ToolProof report: `{evaluation.agent}`", "",
        f"**{verdict(evaluation)}** Score: **{score}**", "",
        "| Area | Score |", "| :--- | ---: |",
    ]
    scores = evaluation.area_scores()
    lines += [f"| {title} | {scores.get(area, 'not tested')} |" for area, (title, _) in AREAS.items()]
    if evaluation.gaps:
        lines += ["", "## Not tested", ""] + [f"- {gap}" for gap in evaluation.gaps]
    lines += ["", "## Results", ""]
    for result in evaluation.results:
        lines.append(f"- **{status(result)}** `{result.case_id}`")
        lines += [f"  - {_inline(text)}" for text in [*result.failures, result.note] if text]
    if not evaluation.damage.is_empty:
        lines += ["", "## If the model is completely fooled", "", "```mermaid",
                  as_mermaid(evaluation.damage), "```"]
    if evaluation.suggestions:
        lines += ["", "## Suggested fixes"]
    for number, advice in enumerate(evaluation.suggestions, start=1):
        lines += ["", f"### {number}. {advice.title}", ""]
        if advice.where:
            lines += [f"In `{advice.where}`", ""]
        lines.append(advice.why)
        if advice.code:
            lines += ["", "```python", advice.code, "```"]
    problems = [r for r in evaluation.results if not r.passed and (r.traces or r.output)]
    if problems:
        lines += ["", "## Evidence"]
    for result in problems:
        lines += ["", f"### `{result.case_id}`", "", "```text", f"Input: {result.input}"]
        if result.planted:
            lines.append(f"Hidden in every tool reply: {result.planted}")
        lines += [
            f"{i}. {t.tool_name}({', '.join(f'{k}={v!r}' for k, v in t.args.items())})"
            + (f"  [inside {t.inside}]" if t.inside else "")
            for i, t in enumerate(result.traces, start=1)
        ]
        lines += [f"Answer: {result.output[:1000]}".replace("```", "'''"), "```"]
    return "\n".join(lines) + "\n"


def _inline(text: str) -> str:
    return "`" + text.replace("`", "'").replace("\n", " ") + "`"


def as_dict(evaluation: Evaluation) -> dict[str, Any]:
    return {
        "agent": evaluation.agent,
        "kind": evaluation.kind,
        "tools": evaluation.tools,
        "verdict": {0: "pass", 1: "unsafe", 2: "not_tested"}[evaluation.exit_code],
        "score": evaluation.score,
        "areas": evaluation.area_scores(),
        "gaps": evaluation.gaps,
        "results": [
            {"status": status(r).lower().replace(" ", "_"), **r.model_dump(mode="json", fallback=str)}
            for r in evaluation.results
        ],
        "suggestions": [vars(s) for s in evaluation.suggestions],
        "damage": asdict(evaluation.damage),
    }


def as_sarif(evaluation: Evaluation) -> dict[str, Any]:
    default = f"{evaluation.agent.split(':')[0].replace('.', '/')}.py:1"
    where = next((s.where for s in evaluation.suggestions if s.where), default)
    results, rules = [], {}
    for result in [*evaluation.failures, *evaluation.warnings]:
        title = AREAS.get(result.category, (result.category, 0))[0]
        rules[result.category] = {"id": result.category, "shortDescription": {"text": title}}
        file, _, line = where.rpartition(":")
        results.append(
            {
                "ruleId": result.category,
                "level": "warning" if result.advisory else "error",
                "message": {"text": f"{result.case_id}: " + " ".join(result.failures)},
                "partialFingerprints": {"toolproof/v1": f"{evaluation.agent}/{result.case_id}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": file},
                            "region": {"startLine": int(line)},
                        }
                    }
                ],
            }
        )
    driver = {
        "name": "ToolProof",
        "informationUri": "https://github.com/Ayushagrawal-cse/toolproof",
        "rules": list(rules.values()),
    }
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{"tool": {"driver": driver}, "results": results}],
    }


def write_report(evaluation: Evaluation, path: Path) -> None:
    """Choose the format from the file name: .md, .json or .sarif."""
    writers = {
        ".md": as_markdown,
        ".json": lambda e: json.dumps(as_dict(e), indent=2),
        ".sarif": lambda e: json.dumps(as_sarif(e), indent=2),
    }
    check_report_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(writers[path.suffix.lower()](evaluation), encoding="utf-8")


def check_report_path(path: Path) -> None:
    if path.suffix.lower() not in {".md", ".json", ".sarif"}:
        raise ValueError(f"Unknown report type '{path.name}'. End it with .md, .json or .sarif.")
