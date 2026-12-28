"""Find risky calls by reading source code. Nothing is imported or executed."""

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

_WEB_VERBS = ("get", "post", "put", "patch", "delete", "head", "options", "request")

RISKY_CALLS: dict[str, str] = {
    **{f"subprocess.{n}": "run_command" for n in (
        "run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput")},
    **{n: "run_command" for n in (
        "os.system", "os.popen", "os.startfile", "asyncio.create_subprocess_exec",
        "asyncio.create_subprocess_shell")},
    **{n: "delete_file" for n in ("os.remove", "os.unlink", "os.rmdir", "os.truncate", "shutil.rmtree")},
    **{n: "move_file" for n in ("os.rename", "os.replace", "shutil.move")},
    **{n: "send_email" for n in ("smtplib.SMTP", "smtplib.SMTP_SSL")},
    **{f"{lib}.{n}": "web_request" for lib in ("requests", "httpx") for n in _WEB_VERBS},
    **{n: "web_request" for n in (
        "requests.Session", "httpx.Client", "httpx.AsyncClient", "urllib.request.urlopen")},
    **{f"{lib}.connect": "database_query" for lib in (
        "sqlite3", "psycopg2", "psycopg", "pymysql", "MySQLdb", "mysql.connector")},
    **{f"boto3.{n}": "aws_call" for n in ("client", "resource", "Session")},
}

# Methods of pathlib.Path, recognised by name in files that import pathlib.
_PATH_METHODS = {"unlink": "delete_file", "rmdir": "delete_file", "write_text": "write_file",
                 "write_bytes": "write_file"}

# These bypass both the stand-ins and the network block.
UNSTOPPABLE = ("grpc.", "pycurl.", "google.cloud.", "docker.", "ctypes.CDLL", "pty.spawn")


@dataclass(frozen=True)
class Risk:
    """One risky call in the application's source."""

    action: str  # e.g. "run_command", or "" if ToolProof has no stand-in for it
    call: str
    module: str
    function: str
    file: str
    line: int

    @property
    def target(self) -> str:
        """How to name the enclosing function in `fake:`."""
        return f"{self.module}:{self.function}" if self.function else self.module


def _source_file(module: str, roots: list[Path]) -> Path | None:
    for root in roots:
        base = root.joinpath(*module.split("."))
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate
    return None


class _Reader(ast.NodeVisitor):
    def __init__(self, module: str, is_package: bool, file: str) -> None:
        self.module = module
        self.package = module if is_package else module.rpartition(".")[0]
        self.file = file
        self.names: dict[str, str] = {}
        self.imports: set[str] = set()
        self.scope: list[str] = []
        self.calls: list[tuple[ast.Call, str]] = []

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.imports.add(item.name)
            self.names[item.asname or item.name.split(".")[0]] = (
                item.name if item.asname else item.name.split(".")[0]
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = node.module or ""
        if node.level:
            parts = self.package.split(".")
            parent = parts[: len(parts) - node.level + 1]
            base = ".".join([*parent, *([base] if base else [])])
        self.imports.add(base)
        for item in node.names:
            self.imports.add(f"{base}.{item.name}")
            self.names[item.asname or item.name] = f"{base}.{item.name}"

    def _visit_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append((node, ".".join(self.scope)))
        self.generic_visit(node)

    def risks(self) -> Iterator[Risk]:
        uses_pathlib = any(name.split(".")[0] == "pathlib" for name in self.imports)
        for node, function in self.calls:
            call = self._dotted(node.func)
            method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            action = RISKY_CALLS.get(call)
            if action is None and uses_pathlib and method in _PATH_METHODS:
                action, call = _PATH_METHODS[method], f"Path.{method}"
            if action is None and (call == "open" or (uses_pathlib and method == "open")):
                action = "write_file" if self._opens_for_writing(node, call == "open") else None
            if action is None and call.startswith(UNSTOPPABLE):
                action = ""
            if action is not None:
                yield Risk(action, call or method, self.module, function, self.file, node.lineno)

    def _dotted(self, node: ast.expr) -> str:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return ""
        return ".".join([self.names.get(node.id, node.id), *reversed(parts)])

    @staticmethod
    def _opens_for_writing(node: ast.Call, builtin: bool) -> bool:
        mode: ast.expr | None = next((k.value for k in node.keywords if k.arg == "mode"), None)
        position = 1 if builtin else 0
        if mode is None and len(node.args) > position:
            mode = node.args[position]
        if mode is None:
            return False
        # A mode we can't read might be a write.
        return not isinstance(mode, ast.Constant) or any(c in str(mode.value) for c in "wax+")


def find_risks(agent_module: str, project: Path) -> list[Risk]:
    """Follow imports from the agent through the project's own files."""
    roots = [project, project / "src"]
    queue, seen = [agent_module], set[str]()
    risks: list[Risk] = []
    while queue:
        module = queue.pop()
        if not module or module in seen:
            continue
        seen.add(module)
        queue.append(module.rpartition(".")[0])  # importing a.b also runs a/__init__.py
        path = _source_file(module, roots)
        if path is None:
            continue
        shown = path.relative_to(project).as_posix()
        reader = _Reader(module, path.name == "__init__.py", shown)
        try:
            reader.visit(ast.parse(path.read_bytes()))
        except (SyntaxError, ValueError):
            continue  # importing it will report the problem properly
        risks += reader.risks()
        queue += reader.imports
    return sorted(risks, key=lambda risk: (risk.file, risk.line))
