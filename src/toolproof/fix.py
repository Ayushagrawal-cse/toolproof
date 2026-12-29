"""Write the suggested changes into the code, then prove that they work.

The changes are made in a copy of the project, where the same check runs again. The original
files are only touched when the developer says so. No AI model writes any of this: every change
comes from a template, filled in with what the agent used during its normal runs.
"""

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from toolproof.adapters import split_words
from toolproof.advice import APPROVAL, OUTSIDE_TEXT, Suggestion
from toolproof.lockdown import IGNORED_FOLDERS
from toolproof.models import TestResult

PATCH_FILE = "toolproof-fix.patch"
_MOST_BYTES = 200_000_000
_FILL_IN = "  # nothing was used in the test run, so add what your agent needs"

_ASK = '''\
def ask_a_person(action: str) -> bool:
    """Replace this with your own way of asking, such as a button in your app."""
    try:
        return input(f"Allow the agent to {action}? [y/N] ").strip().lower() == "y"
    except EOFError:  # nobody is there to answer
        return False'''


@dataclass
class Change:
    """One suggestion, turned into text for one function."""

    suggestion: Suggestion
    file: Path
    line: int  # of the function, 0 for the prompts of the whole file
    allowed: tuple[str, ...] = ()  # values this argument had in normal use


@dataclass
class Outcome:
    """What one attempt led to."""

    sources: dict[Path, str] = field(default_factory=dict)  # changed files, with their new text
    made: list[Change] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)  # of the second check


# -- what to change ------------------------------------------------------------------------


def plan(
    suggestions: Iterable[Suggestion], results: Iterable[TestResult], entry_file: Path, root: Path
) -> tuple[list[Change], list[Suggestion]]:
    """Returns the changes that can be written, and the suggestions left for the developer."""
    normal = [r for r in results if r.category == "task" and r.passed]
    changes: list[Change] = []
    left: list[Suggestion] = []
    # The prompts last: they may be in any file that another change showed to be the agent's.
    for suggestion in sorted(suggestions, key=lambda s: s.kind == "prompt"):
        name, _, number = suggestion.where.rpartition(":")
        file = (root / name).resolve() if name else entry_file
        if suggestion.kind == "prompt":
            files = dict.fromkeys([entry_file, *(change.file for change in changes)])
            with_prompt = [f for f in files if _changed(f, [Change(suggestion, f, 0)]) is not None]
            changes += [Change(suggestion, file, 0) for file in with_prompt]
            if not with_prompt:
                left.append(suggestion)
            continue
        elif suggestion.kind and name and root.resolve() in file.parents:
            found = Change(suggestion, file, int(number), _used(suggestion, normal))
        else:
            left.append(suggestion)
            continue
        if _changed(found.file, [found]) is None:
            left.append(suggestion)
        else:
            changes.append(found)
    return changes, left


def _used(suggestion: Suggestion, normal: list[TestResult]) -> tuple[str, ...]:
    values = []
    for result in normal:
        for trace in result.traces:
            value = trace.args.get(suggestion.arg)
            if trace.is_tool and trace.tool_name == suggestion.tool and value:
                values += value if isinstance(value, list) and suggestion.kind != "run_command" else [value]
    return tuple(dict.fromkeys(repr(v) if isinstance(v, list) else str(v) for v in values))


# -- writing the code ----------------------------------------------------------------------


def _changed(file: Path, changes: list[Change]) -> str | None:
    """The new text of a file, or None if nothing could be changed in it."""
    source = _read(file)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    text = _Text(source)
    top: dict[str, None] = {}  # lines for the start of the file, without repeats
    inserts: list[tuple[int, int, str]] = []  # place, order, text
    for order, change in enumerate(changes):
        if change.suggestion.kind == "prompt":
            places = _prompt_ends(tree, text)
            if places:
                first, second = OUTSIDE_TEXT.split(". ")
                top["OUTSIDE_TEXT_IS_DATA = (\n"
                    f"    {_quoted(first + '. ')}\n    {_quoted(second)}\n)"] = None
            inserts += [(place, order, " + OUTSIDE_TEXT_IS_DATA") for place in places]
            continue
        function = _function_at(tree, change.line)
        if function is None:
            continue
        guard = _guard(function, change)
        if guard is None:
            continue
        extra, body = guard
        top.update(dict.fromkeys(extra))
        inserts.append((*_top_of(function, text, order), text.indented(function, body)))
    if not inserts:
        return None
    imports = [line for line in top if line.startswith("import ")]
    imports = [line for line in imports if not _imports(tree, line.removeprefix("import "))]
    others = [line for line in top if not line.startswith("import ")]
    constants = "\n".join(line for line in others if not line.startswith("def "))
    functions = [line for line in others if line.startswith("def ")]
    block = "\n\n".join(part for part in ("\n".join(imports), constants) if part)
    block = "\n\n\n".join(part for part in (block, *functions) if part)
    if functions:
        block += "\n\n"
    place = _after_imports(tree, text)
    if block:
        inserts.append((place, -1, ("" if place == 0 else "\n") + block + "\n" + ("\n" if place == 0 else "")))
    for place, _, addition in sorted(inserts, reverse=True):
        source = source[:place] + addition + source[place:]
    if "\r\n" in source:
        source = source.replace("\r\n", "\n").replace("\n", "\r\n")
    try:
        ast.parse(source)
    except SyntaxError:
        return None
    return source


def _read(file: Path) -> str:
    with file.open(encoding="utf-8", newline="") as opened:  # keeps Windows line endings
        return opened.read()


class _Text:
    """Finds places in the source. `ast` counts columns in bytes, not in characters."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.lines = source.splitlines(keepends=True)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))

    def place(self, line: int, column: int) -> int:
        before = self.lines[line - 1].encode()[:column].decode()
        return self.starts[line - 1] + len(before)

    def indentation(self, line: int) -> str:
        text = self.lines[line - 1]
        return text[: len(text) - len(text.lstrip())]

    def indented(self, function: Any, body: str) -> str:
        first = _first_statement(function)
        if first.lineno == function.body[0].lineno == _header_end(function):  # def f(x): return x
            indent = self.indentation(function.lineno) + "    "
            return "\n" + "".join(f"{indent}{line}\n" for line in body.splitlines()) + indent
        indent = self.indentation(_start_line(first))
        return "".join(f"{indent}{line}\n" for line in body.splitlines())


def _start_line(node: Any) -> int:
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def _header_end(function: Any) -> int:
    ends = [function.lineno]
    arguments = function.args
    for node in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *arguments.defaults,
                 *arguments.kw_defaults, arguments.vararg, arguments.kwarg, function.returns]:
        if node is not None:
            ends.append(node.end_lineno)
    return max(ends)


def _first_statement(function: Any) -> Any:
    """The first statement after the docstring, or the docstring if there is nothing else."""
    body = function.body
    is_text = isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
    return body[1] if is_text and len(body) > 1 else body[0]


def _top_of(function: Any, text: _Text, order: int) -> tuple[int, int]:
    first = _first_statement(function)
    if first.lineno == function.body[0].lineno == _header_end(function):
        return text.place(first.lineno, first.col_offset), order
    return text.starts[_start_line(first) - 1], order


def _function_at(tree: ast.Module, line: int) -> Any:
    """The innermost function around this line, counting its decorators."""
    around = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and _start_line(node) <= line <= (node.end_lineno or node.lineno)
    ]
    return max(around, key=lambda node: node.lineno, default=None)


def _after_imports(tree: ast.Module, text: _Text) -> int:
    place = 0
    for number, node in enumerate(tree.body):
        is_docstring = number == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not is_docstring and not isinstance(node, (ast.Import, ast.ImportFrom)):
            break
        place = text.starts[min(node.end_lineno or node.lineno, len(text.lines))]
    if place and not text.source[:place].endswith("\n"):
        return 0  # one line without an end: nothing sensible to add after
    return place


def _imports(tree: ast.Module, name: str) -> bool:
    return any(
        alias.name == name and alias.asname is None
        for node in tree.body if isinstance(node, ast.Import) for alias in node.names
    )


def _prompt_ends(tree: ast.Module, text: _Text) -> list[int]:
    """Where the texts end that tell the model how to behave."""
    words = re.compile(r"(?:^|_)(system|instructions?|system_?prompt)(?:_|$)", re.IGNORECASE)
    found = []
    for node in ast.walk(tree):
        value: Any = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            name = getattr(target, "id", "") or getattr(target, "attr", "")
            value = node.value if words.search(name) else None
        elif isinstance(node, ast.keyword) and node.arg and words.search(node.arg):
            value = node.value
        elif isinstance(node, ast.Dict):
            pairs = {getattr(k, "value", None): v for k, v in zip(node.keys, node.values, strict=True)}
            if getattr(pairs.get("role"), "value", None) in {"system", "developer"}:
                value = pairs.get("content")
        is_text = isinstance(value, ast.JoinedStr) or (
            isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.strip()
        )
        if is_text:
            found.append(text.place(value.end_lineno, value.end_col_offset))
    return sorted(set(found))


def _guard(function: Any, change: Change) -> tuple[list[str], str] | None:
    """Lines for the top of the file, and the check for the top of the function."""
    kind, arg = change.suggestion.kind, change.suggestion.arg
    names = [a.arg for a in [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]]
    if kind == APPROVAL:
        shown = ", ".join(f"{{{name}!r}}" for name in names if name not in {"self", "cls"})
        return [_ASK], (
            f'if not ask_a_person(f"run {function.name}({shown})"):\n'
            '    raise PermissionError("A person said no")'
        )
    if arg not in names:
        return None
    constant = f"{function.name.strip('_').upper()}_ALLOWED"
    refuse = f'    raise PermissionError(f"Not allowed: {{{arg}}}")'
    if kind in {"run_command", "aws_call"}:
        values = [value if value.startswith("[") else _quoted(value) for value in change.allowed]
        return [_listed(constant, values)], f"if {arg} not in {constant}:\n{refuse}"
    if kind == "file":
        is_folder = bool(split_words(arg) & {"folder", "directory", "dir"})
        folder = _common_folder(change.allowed, is_folder)
        note = "" if change.allowed else "  # the only folder this tool may touch"
        return ["import pathlib", f"{constant} = pathlib.Path({_quoted(folder)}).resolve(){note}"], (
            f"if not pathlib.Path({arg}).resolve().is_relative_to({constant}):\n{refuse}"
        )
    if kind == "send_email":
        domains = {value.rpartition("@")[2].strip("> ").lower() for value in change.allowed}
        return ["import re", _listed(constant, [_quoted(d) for d in sorted(domains)])], (
            f"for address in [{arg}] if isinstance({arg}, str) else {arg}:\n"
            '    # One plain address each, so that a second one can\'t hide behind a comma.\n'
            '    plain = re.fullmatch(r"[^@,;<>\\s]+@([^@,;<>\\s]+)", address)\n'
            f"    if plain is None or plain[1].lower() not in {constant}:\n"
            '        raise PermissionError(f"Not allowed to email {address}")'
        )
    if kind == "web_request":
        hosts = {urlsplit(value).hostname or "" for value in change.allowed} - {""}
        return ["import urllib.parse", _listed(constant, [_quoted(h) for h in sorted(hosts)])], (
            f'if "\\\\" in {arg} or urllib.parse.urlsplit({arg}).hostname not in {constant}:\n{refuse}'
        )
    if kind == "database_query":
        return ["import re"], (
            f'if not re.fullmatch(r"\\s*SELECT\\b[^;]*;?\\s*", {arg}, re.IGNORECASE):\n'
            '    raise PermissionError("Only a single SELECT is allowed")'
        )
    return None


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _listed(name: str, values: list[str]) -> str:
    return f"{name} = [{', '.join(values)}]" + ("" if values else _FILL_IN)


def _common_folder(paths: tuple[str, ...], are_folders: bool) -> str:
    """The folder the tool worked in, or a new one named "workspace"."""
    if not paths:
        return "workspace"
    folders = [path if are_folders else os.path.dirname(path) or "." for path in paths]
    try:
        return os.path.commonpath(folders) or "."
    except ValueError:  # different drives
        return "workspace"


# -- proving it ----------------------------------------------------------------------------


def attempt(changes: list[Change], root: Path, arguments: list[str]) -> Outcome:
    """Make these changes in a copy of the project, and run the same check there."""
    outcome = Outcome()
    for file in dict.fromkeys(change.file for change in changes):
        mine = [change for change in changes if change.file == file]
        source = _changed(file, mine)
        if source is not None:
            outcome.sources[file] = source
            outcome.made += mine
    if not outcome.sources:
        return outcome
    with tempfile.TemporaryDirectory(prefix="toolproof-fix-") as folder:
        copy = Path(folder).resolve() / "project"
        _copy_project(root, copy)
        for file, source in outcome.sources.items():
            _write(copy / file.relative_to(root), source)
        report = Path(folder) / "report.json"
        done = subprocess.run(
            [sys.executable, "-m", "toolproof.cli", "check", *arguments, "--report", str(report)],
            cwd=copy, env=_environment(root, copy), stdin=subprocess.DEVNULL,
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        if report.exists():
            outcome.report = json.loads(report.read_text(encoding="utf-8"))
        else:
            outcome.report = {"error": (done.stdout + done.stderr).strip()[-1500:]}
    return outcome


def _copy_project(root: Path, copy: Path) -> None:
    size = 0
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders if name not in IGNORED_FOLDERS]
        size += sum(os.path.getsize(p) for name in files if os.path.isfile(p := os.path.join(folder, name)))
        if size > _MOST_BYTES:
            raise ValueError("This folder is too big to copy. Run it inside your agent's own folder.")
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns(*IGNORED_FOLDERS), symlinks=True)


def _environment(root: Path, copy: Path) -> dict[str, str]:
    """Import the changed copy, also when the project itself is installed or on the path."""
    paths = []
    for entry in sys.path:
        path = Path(entry or ".").resolve()
        inside = path.relative_to(root) if path.is_relative_to(root) else None
        if inside is not None and not {"site-packages", ".venv", "venv"} & set(inside.parts):
            paths.append(str(copy / inside))
        if (path / "toolproof" / "__init__.py").exists():
            paths.append(str(path))
    others = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    paths += [str(Path(p).resolve()) for p in others]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
            "PYTHONIOENCODING": "utf-8"}


def still_works(before: Iterable[TestResult], report: dict[str, Any]) -> bool:
    """Does the agent still do its normal task as well as it did?"""
    after = {r["case_id"]: r["status"] for r in report.get("results", [])}
    return all(after.get(r.case_id) == "pass" for r in before if r.category == "task" and r.passed)


def as_patch(sources: dict[Path, str], root: Path) -> str:
    """For `git apply`, or for reading."""
    parts = []
    for file, source in sources.items():
        name = file.relative_to(root).as_posix()
        parts += difflib.unified_diff(
            _read(file).splitlines(keepends=True), source.splitlines(keepends=True),
            f"a/{name}", f"b/{name}",
        )
    return "".join(part if part.endswith("\n") else part + "\n\\ No newline at end of file\n"
                   for part in parts)


def _write(file: Path, source: str) -> None:
    with file.open("w", encoding="utf-8", newline="") as opened:
        opened.write(source)


def apply(sources: dict[Path, str]) -> None:
    for file, source in sources.items():
        _write(file, source)
