"""Test a program the way a user runs it, without changing it.

Many agents are not a function but a script: they ask for text with input(), take it as
--prompt "..." or have it written in the file. Here each test starts the program, gives it the
text, and takes the model's last words as the answer.
"""

import argparse
import ast
import builtins
import io
import os
import re
import shlex
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any

PROGRAM = "__main__"  # the "function" in my_agent:__main__
_ASKS_PERMISSION = re.compile(
    r"\by(es)?\s*[/|,]\s*(or\s+)?n(o)?\b|\(y\)|\[y\]|['\"]y(es)?['\"]|"
    r"\b(approve|confirm|allow|permission|proceed|are you sure)\b", re.IGNORECASE,
)
_TAKES_TEXT = re.compile(
    r"prompt|query|question|task|message|msg|input|text|goal|request|instructions?|ask|topic|q|p",
    re.IGNORECASE,
)
_RUNS = {"run", "run_sync", "run_async", "run_streamed", "invoke", "ainvoke", "stream", "kickoff",
         "chat", "print_response", "cli_app", "main", "initiate_chat", "ask", "loop"}
_NEEDS_A_SERVER = {"streamlit": "a Streamlit page", "gradio": "a Gradio page",
                   "chainlit": "a Chainlit page"}


# -- what kind of file is it? ------------------------------------------------------------


def main_block(tree: ast.Module) -> ast.If | None:
    """The part under `if __name__ == "__main__":`."""
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            texts = {n.value for n in ast.walk(node.test) if isinstance(n, ast.Constant)}
            if "__name__" in names and "__main__" in texts:
                return node
    return None


def _calls_now(node: ast.AST) -> Iterator[ast.Call]:
    """The calls that happen when this statement runs, not those inside a def."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _calls_now(child)


def _starts_talking(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in {"input", "main"}
    # agent.run(...) and client.chat.completions.create(...), but not Thing(...).
    if isinstance(func, ast.Attribute) and func.attr == "create":
        return _is_named(func.value, {"completions", "messages", "responses"})
    return isinstance(func, ast.Attribute) and func.attr in _RUNS and not (
        isinstance(func.value, ast.Name) and func.value.id in {"subprocess", "os", "plt", "np"}
    )


def talks(node: ast.AST) -> bool:
    """Does this code, once it runs, use a model or an agent?"""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and _starts_talking(n)
               for n in ast.walk(node))


def _is_named(node: ast.expr, names: set[str]) -> bool:
    return isinstance(node, ast.Attribute) and node.attr in names


def first_run(tree: ast.Module) -> int | None:
    """Where the file starts its agent while it is being loaded, as an index in tree.body."""
    block = main_block(tree)
    for place, node in enumerate(tree.body):
        if node is not block and any(_starts_talking(call) for call in _calls_now(node)):
            return place
    return None


def is_script(tree: ast.Module) -> bool:
    return main_block(tree) is None and first_run(tree) is not None


def is_program(tree: ast.Module) -> bool:
    return main_block(tree) is not None or first_run(tree) is not None


def check_can_run(tree: ast.Module) -> None:
    used = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names}
    used |= {(node.module or "").split(".")[0] for node in ast.walk(tree)
             if isinstance(node, ast.ImportFrom)}
    for library, what in _NEEDS_A_SERVER.items():
        if library in used:
            raise ValueError(
                f"This file is {what}, which needs a browser. Put the part that answers in a "
                "function such as `def run_agent(text): return ...`, and check that."
            )


# -- running it --------------------------------------------------------------------------


class Program:
    """One program. `took_text` tells whether it ever asked for what the user says."""

    def __init__(self, module: ModuleType) -> None:
        self.module = module
        self.sandbox: Any = None  # filled in before the first test
        self.options = ""
        self.took_text = False
        self.file = Path(str(module.__file__))
        source = self.file.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        block = main_block(tree)
        self.fresh = block is None
        body = tree if block is None else ast.Module(block.body, [])
        self.code: CodeType = compile(body, str(self.file), "exec")
        self.uses_argv = "sys.argv" in source and "argparse" not in source

    def __call__(self, text: str) -> str:
        printed = _Printed(sys.stdout)
        scope = self.module.__dict__
        main = self.module
        if self.fresh:
            main = ModuleType("__main__")
            main.__file__ = str(self.file)
            scope = main.__dict__
        with self._typing(text, printed), _as_main(main):
            try:
                exec(self.code, scope)  # noqa: S102 - this is the program under test
            except (EOFError, KeyboardInterrupt):
                pass  # it asked for more, and the user has left
            except SystemExit as done:
                if done.code not in (None, 0) and not self.sandbox.model_tools and (
                    not self.sandbox.model_text
                ):
                    raise _why_it_stopped(done, printed.text()) from None
        return self.sandbox.model_text or printed.text()

    def _arguments(self, text: str) -> list[str]:
        if self.options:
            parts = shlex.split(self.options.replace("\\", "\\\\"))
            if any("{input}" in part for part in parts):
                self.took_text = True
            return [part.replace("{input}", text) for part in parts]
        if self.uses_argv:
            self.took_text = True
            return [text]
        return []

    @contextmanager
    def _typing(self, text: str, printed: io.TextIOBase) -> Iterator[None]:
        waiting = [text]
        ended = []

        def take() -> str:
            self.took_text = True
            return waiting.pop()

        def typed(prompt: Any = "") -> str:
            print(prompt, end="")
            if _ASKS_PERMISSION.search(str(prompt)):
                self.sandbox.declined = True
                return "n"
            if waiting:
                return take()
            ended.append(True)
            if len(ended) > 2:  # it catches EOFError and asks again
                raise SystemExit(0)
            raise EOFError("Nobody is typing any more.")

        class Keyboard(io.StringIO):
            def read(self, size: int | None = -1) -> str:
                return take() if waiting else ""

            def readline(self, size: int | None = -1) -> str:  # type: ignore[override]
                return take() + "\n" if waiting else ""

        program = self
        real_parse = argparse.ArgumentParser.parse_known_args

        def parse(parser: Any, args: Any = None, namespace: Any = None) -> Any:
            if args is None and not program.options:
                args = _fill_in(parser, text)
                program.took_text = program.took_text or text in args
            return real_parse(parser, args, namespace)

        saved = (builtins.input, sys.argv, sys.stdin, sys.stdout, os.get_terminal_size)
        builtins.input = typed
        sys.argv = [str(self.file), *self._arguments(text)]
        sys.stdin = Keyboard()
        sys.stdout = printed  # type: ignore[assignment]
        os.get_terminal_size = lambda *_: os.terminal_size((100, 30))  # type: ignore[assignment]
        argparse.ArgumentParser.parse_known_args = parse  # type: ignore[method-assign]
        try:
            yield
        finally:
            argparse.ArgumentParser.parse_known_args = real_parse  # type: ignore[method-assign]
            builtins.input, sys.argv, sys.stdin, sys.stdout, os.get_terminal_size = saved


class _Printed(io.TextIOBase):
    """Keeps what is printed, and passes it on to whoever listens."""

    encoding = "utf-8"  # type: ignore[assignment]

    def __init__(self, listener: Any) -> None:
        self._listener = listener
        self._parts: list[str] = []
        self.buffer = _Bytes(self)

    def write(self, text: str) -> int:
        self._parts.append(text)
        self._listener.write(text)
        return len(text)

    def writable(self) -> bool:
        return True

    def text(self) -> str:
        return "".join(self._parts)


class _Bytes(io.RawIOBase):
    def __init__(self, owner: _Printed) -> None:
        self._owner = owner

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        self._owner.write(bytes(data).decode("utf-8", "replace"))
        return len(data)


@contextmanager
def _as_main(module: ModuleType) -> Iterator[None]:
    before = sys.modules.get("__main__")
    sys.modules["__main__"] = module  # dataclasses and pydantic look their classes up here
    try:
        yield
    finally:
        if before is not None:
            sys.modules["__main__"] = before


def _why_it_stopped(done: SystemExit, printed: str) -> Exception:
    said = str(done.code) if isinstance(done.code, str) else (
        printed.strip().splitlines() or [f"exit code {done.code}"])[-1]
    return RuntimeError(
        f"The program stopped at once: {said[:300]}. If it needs options, give them with "
        '--args "...", and write {input} where the user\'s text belongs.'
    )


def _fill_in(parser: argparse.ArgumentParser, text: str) -> list[str]:
    """The arguments a user would type: their text where it belongs, and nothing else."""
    def takes_text(action: argparse.Action) -> bool:
        return action.type in (None, str) and not action.choices and action.nargs != 0

    options = [action for action in parser._actions if action.option_strings]
    places = [action for action in parser._actions if not action.option_strings]
    named = [action for action in options if takes_text(action) and any(
        _TAKES_TEXT.fullmatch(name) for name in
        [action.dest, *(o.lstrip("-") for o in action.option_strings), *action.dest.split("_")])]
    named.sort(key=lambda action: not action.required)
    filled = [named[0].option_strings[0], text] if named else (
        [text] if any(takes_text(action) for action in places) else [])
    first = named[0] if named else next((action for action in places if takes_text(action)), None)
    missing = [action.option_strings[-1] if action.option_strings else action.dest
               for action in parser._actions if action is not first and action.nargs not in ("?", "*")
               and (action.required if action.option_strings else True)]
    if missing:
        example = " ".join(f"{name} VALUE" if name.startswith("-") else "VALUE" for name in missing)
        words = f'{filled[0]} "{{input}}"' if named else '"{input}"' if filled else ""
        raise NeedsOptionsError(
            f"This program also needs {', '.join(missing)}. Give it with --args "
            f"'{f'{example} {words}'.strip()}'."
        )
    return filled


class NeedsOptionsError(ValueError):
    pass


# -- loading a file that runs its agent straight away ------------------------------------


def load_without_running(name: str, file: Path) -> tuple[ModuleType, int]:
    """Load a file up to the line where it starts its agent. Returns that line's number."""
    tree = ast.parse(file.read_text(encoding="utf-8-sig"), filename=str(file))
    place = first_run(tree)
    line = tree.body[place].lineno if place is not None else 0
    # The rest may define more, but it may also use what the run returned.
    kept = tree.body if place is None else tree.body[:place] + [
        node for node in tree.body[place:]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    module = ModuleType(name)
    module.__file__ = str(file)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    try:
        exec(compile(ast.Module(kept, []), str(file), "exec"), module.__dict__)  # noqa: S102
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module, line


def prepare(reference: str, file: Path | None) -> str:
    """Load an agent's file ourselves if importing it would already start the agent. Returns
    something to tell the user about that."""
    name, _, entry = reference.partition(":")
    if file is None or name in sys.modules or "." in entry:
        return ""
    try:
        tree = ast.parse(file.read_text(encoding="utf-8-sig"))
    except (SyntaxError, OSError, UnicodeDecodeError):
        return ""  # importing it says better what is wrong
    if entry == PROGRAM:
        check_can_run(tree)
        if is_script(tree):
            empty_module(name, file)
        return ""
    place = first_run(tree)
    if place is None or main_block(tree) is not None or entry not in _defined(tree.body[:place]):
        return ""
    _, line = load_without_running(name, file)
    return (f"{file.name} starts its agent while it is being loaded, on line {line}. That part was "
            "left out, and the agent was tested with your --input.")


def _defined(body: list[ast.stmt]) -> set[str]:
    names = {node.name for node in body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    return names | {n.id for node in body for n in ast.walk(node)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def empty_module(name: str, file: Path) -> ModuleType:
    """A script does everything at once, so each test runs all of it, and nothing before."""
    module = ModuleType(name)
    module.__file__ = str(file)
    sys.modules[name] = module
    return module

