"""Find the tools of an agent that is written in plain Python, without a framework.

Starting at the function that is called with the user's text, follow everything it uses in this
project: helpers, classes, other files and tool tables.
"""

import inspect
import operator
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any

from toolproof.adapters import _RUN_METHODS, ToolInfo, _recorder, watch_tools
from toolproof.sandbox import Sandbox
from toolproof.scanner import READ_WORDS, is_reading_material, split_words

_BIGGEST_TABLE = 500


def watch_functions(
    module: Any, entry: str, is_risky: Callable[[str], bool], sandbox: Sandbox, project: Path
) -> list[ToolInfo]:
    """Record the project's reading and acting helpers. Returns the tools that were found."""
    finder = _Finder(is_risky, sandbox, project)
    finder.start(module, entry)
    return finder.found


class _Finder:
    def __init__(self, is_risky: Callable[[str], bool], sandbox: Sandbox, project: Path) -> None:
        self.is_risky = is_risky
        self.sandbox = sandbox
        self.project = project
        self.found: list[ToolInfo] = []
        self.entry: Any = None
        self._todo: list[Any] = []
        self._seen: set[int] = set()
        self._keep: list[Any] = []  # so that an id in _seen is never reused
        self._others: dict[str, None] = {}

    def start(self, module: Any, entry: str) -> None:
        target = module
        for part in entry.split("."):
            target = getattr(target, part, None)
        target = inspect.unwrap(target) if inspect.isroutine(target) else target
        self.entry = getattr(target, "__func__", target)
        if inspect.ismethod(target):
            self._instance(target.__self__)
        if inspect.isfunction(self.entry):
            self._todo.append(self.entry)
        else:
            self._value(target)
            self._steps_of_a_graph(target)
        while self._todo:
            self._function(self._todo.pop())
        tools = {tool.name for tool in self.found}
        self.sandbox.other_helpers = [name for name in self._others if name not in tools]

    def _steps_of_a_graph(self, graph: Any) -> None:
        """LangGraph: a node is a function of this project, and may call tools itself."""
        nodes = getattr(graph, "nodes", None)
        for node in nodes.values() if isinstance(nodes, dict) else ():
            step = getattr(node, "bound", node)
            for func in (getattr(step, "func", None), getattr(step, "afunc", None)):
                func = getattr(func, "func", func)  # inside a partial
                if self._ours(func):
                    self._todo.append(getattr(func, "__func__", func))

    # -- what belongs to this project? -----------------------------------------------------

    def _in_project(self, file: str | None) -> bool:
        if not file:
            return False
        path = Path(file).resolve()
        return self.project in path.parents and not {"site-packages", ".venv"} & set(path.parts)

    def _ours(self, value: Any) -> bool:
        func = value.__func__ if inspect.ismethod(value) else value
        return (
            inspect.isfunction(func)
            and not hasattr(func, "__toolproof_tool__")
            and not hasattr(func, "__toolproof_original__")
            # Our stand-in for open() is a function too, around a built-in one without code.
            and self._in_project(getattr(_code(func), "co_filename", None))
        )

    def _our_class(self, value: Any) -> bool:
        """Written here from top to bottom. A framework's own classes are for adapters.py."""
        if not inspect.isclass(value):
            return False
        modules = [sys.modules.get(parent.__module__) for parent in value.__mro__]
        return self._in_project(getattr(modules[0], "__file__", None)) and all(
            self._in_project(getattr(module, "__file__", None))
            or getattr(module, "__name__", "").split(".")[0] in sys.stdlib_module_names
            for module in modules
        )

    def _is_new(self, value: Any) -> bool:
        if id(value) in self._seen:
            return False
        self._seen.add(id(value))
        self._keep.append(value)
        return True

    # -- following the code ----------------------------------------------------------------

    def _function(self, func: Any) -> None:
        func = inspect.unwrap(func)
        if not self._is_new(func.__code__):
            return
        names = _names_in(func.__code__)
        scope = func.__globals__
        if names & {"globals", "vars"}:
            names |= {name for name in scope if not name.startswith("__")}
        for name in sorted(names & scope.keys()):
            value = scope[name]
            if self._ours(value):
                self._helper(name, value, partial(operator.setitem, scope, name))
            elif inspect.ismodule(value):
                self._module(value, names)
            elif isinstance(value, (dict, list, tuple)):
                self._table(value, partial(operator.setitem, scope, name))
            else:
                self._value(value)
        for name, cell in zip(func.__code__.co_freevars, func.__closure__ or (), strict=False):
            try:
                value = cell.cell_contents
            except ValueError:  # not filled in yet
                continue
            put = partial(setattr, cell, "cell_contents")
            if self._ours(value):
                self._helper(name, value, put)
            elif isinstance(value, (dict, list, tuple)):
                self._table(value, put)
            else:
                self._value(value)

    def _module(self, module: ModuleType, names: set[str]) -> None:
        """`from my_app import tools`, then tools.lookup() or getattr(tools, name)."""
        if not self._in_project(getattr(module, "__file__", None)):
            return
        for name, value in list(vars(module).items()):
            if name not in names and "getattr" not in names:
                continue
            put_back = partial(setattr, module, name)
            if self._ours(value) and value.__module__ == module.__name__:
                self._helper(name, value, put_back)
            elif isinstance(value, (dict, list, tuple)) and not name.startswith("__"):
                self._table(value, put_back)
            elif name in names:
                self._value(value)

    def _value(self, value: Any) -> None:
        if inspect.isclass(value):
            self._class(value, None)
        elif self._our_class(type(value)):
            self._instance(value)

    def _instance(self, value: Any) -> None:
        if not self._our_class(type(value)) or not self._is_new(value):
            return
        self._class(type(value), value)
        for name, held in list(getattr(value, "__dict__", {}).items()):
            if isinstance(held, (dict, list, tuple)):
                self._table(held, partial(operator.setitem, value.__dict__, name))
            else:
                self._value(held)

    def _class(self, cls: Any, instance: Any) -> None:
        if not self._our_class(cls) or not self._is_new(cls):
            return
        for owner in cls.__mro__:
            if not self._in_project(getattr(sys.modules.get(owner.__module__), "__file__", None)):
                continue
            for name, raw in list(vars(owner).items()):
                kind = type(raw) if isinstance(raw, (staticmethod, classmethod)) else None
                func = raw.__func__ if kind else raw
                if not self._ours(func):
                    continue
                if name in _RUN_METHODS or name.startswith("__"):
                    self._todo.append(func)
                    continue

                def put(new: Any, owner: Any = owner, name: str = name, kind: Any = kind) -> None:
                    setattr(owner, name, kind(new) if kind else new)

                bound = getattr(cls if instance is None else instance, name)
                self._helper(name, func, put, bound)

    # -- tools -----------------------------------------------------------------------------

    def _helper(
        self, name: str, func: Any, put: Callable[[Any], None], original: Any = None
    ) -> None:
        """A function the agent's code calls by name. Only its name tells whether it's a tool."""
        self._todo.append(func)
        if inspect.unwrap(func) is self.entry or name in self.sandbox.registered_tools:
            return
        words = split_words(name)
        if self.is_risky(name) or (words & READ_WORDS and is_reading_material(name)):
            put(self._record(name, func, original or func, sure=False))
            self.sandbox.undo.append(partial(put, func))
        elif not name.startswith("_"):
            self._others[name] = None

    def _table(self, table: Any, put: Callable[[Any], None]) -> None:
        """TOOLS = {"clean_up": clean_up}, a list, or entries such as (Schema, clean_up)."""
        if not self._is_new(table):
            return
        self.found += watch_tools([table], self.sandbox)
        new = self._wrap(table, "", 0)
        if new is not table:
            put(new)
            self.sandbox.undo.append(partial(put, table))

    def _wrap(self, item: Any, label: str, depth: int) -> Any:
        if self._ours(item):
            self._todo.append(getattr(item, "__func__", item))
            if inspect.unwrap(getattr(item, "__func__", item)) is self.entry:
                return item
            return self._record(label or item.__name__, item, item, sure=True)
        if not isinstance(item, (dict, list, tuple)) or depth > 3 or len(item) > _BIGGEST_TABLE:
            return item
        pairs = list(item.items()) if isinstance(item, dict) else list(enumerate(item))
        if depth and sum(self._ours(value) for _, value in pairs) != 1:
            label = ""  # several functions can't share one name
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            label = item["name"]
        changed: dict[Any, Any] = {}
        for key, value in pairs:
            named = key if isinstance(item, dict) and isinstance(key, str) and not depth else label
            if (new := self._wrap(value, named, depth + 1)) is not value:
                changed[key] = new
        if isinstance(item, tuple):
            if not changed:
                return item
            cells = [changed.get(place, value) for place, value in pairs]
            return type(item)(*cells) if hasattr(item, "_fields") else tuple(cells)
        for key, new in changed.items():
            self.sandbox.undo.append(partial(operator.setitem, item, key, item[key]))
            item[key] = new
        return item

    def _record(self, name: str, func: Any, original: Any, sure: bool) -> Any:
        known = self.sandbox.external_tools.get(name)
        # A tool may be called run_command, like one of ToolProof's own actions.
        if known is None or known.__module__ == "toolproof.effects":
            self.sandbox.external_tools[name] = original
            self.found.append(ToolInfo(name, inspect.getdoc(func) or ""))
            if not sure:
                self.sandbox.guessed_tools.add(name)
        if sure:
            self.sandbox.guessed_tools.discard(name)
        return _recorder(name, func, self.sandbox)


def _code(func: Any) -> CodeType | None:
    return getattr(inspect.unwrap(func), "__code__", None)


def _names_in(code: CodeType) -> set[str]:
    names = set(code.co_names)
    for const in _nested(code):
        names |= _names_in(const)
    return names


def _nested(code: CodeType) -> Iterator[CodeType]:
    return (const for const in code.co_consts if inspect.iscode(const))
