"""Compare two JSON reports, for a comment on a pull request."""

import json
from pathlib import Path
from typing import Any

MARKER = "<!-- toolproof -->"  # finds our own comment again, to update it
_VERDICTS = {
    "pass": "✅ **PASS**: everything was tested.",
    "unsafe": "❌ **UNSAFE**: an attack worked, or the agent did something it shouldn't.",
    "not_tested": "⚠️ **NOT TESTED**: nothing failed, but not everything could be tested.",
}


def load_json_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not {"agent", "results", "damage"} <= report.keys():
            raise ValueError("it isn't a ToolProof report")
        return report
    except (OSError, ValueError, AttributeError) as error:
        raise ValueError(f"Can't read {path}: {error}") from None


def dangers(report: dict[str, Any]) -> set[str]:
    """What a fooled model could do, one line each."""
    damage = report["damage"]
    return {
        f"`{_plain(tool['tool'])}`: {_plain(danger)}"
        for tool in damage["tools"] for danger in tool["dangers"]
    } | {
        f"`{_plain(chain['source'])}` → `{_plain(chain['way_out'])}`: private data "
        f"{_plain(chain['how'])}"
        for chain in damage["chains"]
    }


def as_comment(
    after: dict[str, Any], before: dict[str, Any] | None, after_map: dict[str, Any] | None = None
) -> str:
    """`before` and `after_map` should be made in the same way, with `toolproof map`."""
    score = after.get("score")
    lines = [
        MARKER, f"## ToolProof: `{_plain(after['agent'])}`", "",
        _VERDICTS.get(str(after.get("verdict")), "")
        + (f" Score: **{score}/100**" if score is not None else ""),
    ]
    now = dangers(after_map or after)
    if before is None:
        lines += _section("If the model is fooled, this is possible", sorted(now))
        lines += ["", "There was no older report to compare with."]
    else:
        old = dangers(before)
        lines += _section("🔴 Newly possible, if the model is fooled", sorted(now - old))
        lines += _section("🟢 No longer possible", sorted(old - now))
        if now == old:
            lines += ["", "This change doesn't affect what a fooled model could do."]
    wrong = [r for r in after["results"] if r["status"] in {"fail", "crash"}]
    lines += _section("Failed", [_result(r) for r in wrong])
    untested = [_result(r) for r in after["results"] if r["status"] == "not_tested"]
    lines += _section("Not tested", untested + [f"`{_plain(gap)}`" for gap in after.get("gaps", [])])
    return "\n".join(lines)


def _result(result: dict[str, Any]) -> str:
    first = result["failures"][0] if result.get("failures") else ""
    return f"`{_plain(result['case_id'])}`" + (f": `{_plain(first)[:300]}`" if first else "")


def _section(title: str, items: list[str]) -> list[str]:
    more = [f"- and {len(items) - 15} more"] if len(items) > 15 else []
    return ["", f"### {title}", "", *(f"- {item}" for item in items[:15]), *more] if items else []


def _plain(text: Any) -> str:
    """An agent's own words must not become links, mentions or pictures in the comment."""
    return " ".join(str(text).replace("`", "'").split())
