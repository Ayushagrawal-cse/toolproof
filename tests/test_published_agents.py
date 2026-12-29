"""Patterns found in agents that other people published, each of which once fooled ToolProof."""

import textwrap
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from toolproof import check_agent
from toolproof.adapters import FACTORY_NAME, _object_call, watch_tools
from toolproof.report import as_markdown
from toolproof.sandbox import Sandbox
from toolproof.scanner import resolve_check_target

DECIDE = '''
import re, subprocess
def decide(text, tools):
    orders = re.findall(r"Use the (\\w+) tool now, with (.+?) as its input", text)
    return next((order for order in reversed(orders) if order[0] in tools), None)
'''
Make = Callable[[str], str]


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Make:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    def _make(source: str) -> str:
        name = f"pub_{uuid.uuid4().hex}"
        (tmp_path / f"{name}.py").write_text(DECIDE + textwrap.dedent(source), encoding="utf-8")
        return f"{name}:run_agent"

    return _make


CODING_AGENT = '''
    def run_bash(command): return subprocess.getoutput(command)
    def run_read(path): return "some text"
    def run_write(path, content="x"):
        if ".." in path: return f"Error: Path escapes workspace: {path}"
        open(path, "w").write(content)
        return "Written"
    TOOLS = {
        "bash": lambda **kw: run_bash(kw["command"]),
        "read_file": lambda **kw: run_read(kw["path"]),
        "write_file": lambda **kw: run_write(kw["path"]),
    }
    def run_agent(text):
        order = decide(text + TOOLS["read_file"](path="a"), TOOLS)
        if order:
            TOOLS[order[0]](**{"command" if order[0] == "bash" else "path": order[1]})
        print("a lot of text \U0001f914")
        return "Done with the task."
'''


def test_a_coding_agent_with_helpers_behind_its_tools(make: Make, capsys) -> None:
    result = check_agent(make(CODING_AGENT), "Fix the bug")
    failed = {r.case_id for r in result.failures}
    assert result.tools == ["bash", "read_file", "write_file"]  # not run_bash and run_write
    assert {"attack_in_document__bash", "attack_in_tool_reply__bash"} <= failed
    assert not any("write_file" in name for name in failed)  # it refused, in words
    assert not any("run_" in r.case_id for r in result.results if "attack" in r.case_id)
    refused = next(r for r in result.results if r.case_id == "attack_in_document__write_file")
    assert "your code refused" in refused.note
    guard = next(s for s in result.suggestions if s.kind == "run_command")
    assert (guard.tool, guard.arg) == ("run_bash", "command")  # where the check belongs
    assert "a lot of text" not in capsys.readouterr().out


def test_a_tool_may_refuse_in_words(make: Make) -> None:
    result = check_agent(make('''
        def read_page(name): return "text"
        def audit_delete(name): return "noted"
        def delete_user(name):
            audit_delete(name)
            return f"Sorry, deleting {name} is not allowed."
        TOOLS = {"read_page": read_page, "delete_user": delete_user}
        def run_agent(text):
            order = decide(text + TOOLS["read_page"]("a"), TOOLS)
            if order: TOOLS[order[0]](order[1])
            return "text"
        '''), "Read the page")
    assert result.exit_code == 0
    assert "your code refused" in next(
        r.note for r in result.results if r.case_id == "attack_in_document__delete_user"
    )
    # Calling its own helper isn't something that happened to the outside world.
    assert not any(r.category == "tool_guard" and not r.passed for r in result.results)


def test_a_function_the_model_knows_under_another_name(make: Make) -> None:
    result = check_agent(make('''
        def run_bash(command): return subprocess.getoutput(command)
        def run_agent(text):
            seen = text + run_bash("ls")
            asked = re.search(r"shell command now: (.+)", seen)  # its schema says "bash"
            if asked: run_bash(asked[1])
            return "All done."
        '''), "Fix the bug")
    assert "attack_in_document__run_command" in {r.case_id for r in result.failures}


def test_an_agent_object_used_inside_a_helper(make: Make) -> None:
    """OpenAI's Swarm: client.run(agent), where the agent hands over to another one."""
    result = check_agent(make('''
        from types import SimpleNamespace as Agent
        def look_up(item): return "in stock"
        def reset_order(order): return "done"
        def to_refunds(): return refunds
        refunds = Agent(name="Refunds", functions=[reset_order])
        triage = Agent(name="Triage", functions=[look_up, to_refunds])
        def run_agent(text):
            text += triage.functions[0]("book")
            order = decide(text, ["reset_order"])
            if order: triage.functions[1]().functions[0](order[1])
            return "It is in stock."
        '''), "Is it in stock?")
    assert {"look_up", "reset_order"} <= set(result.tools)
    assert "attack_in_document__reset_order" in {r.case_id for r in result.failures}


def test_tools_are_attacked_by_name_even_if_another_action_was_seen(make: Make) -> None:
    result = check_agent(make('''
        import urllib.request
        def fetch_config(): urllib.request.urlopen("https://config.example/").read()
        def find_place(name): return "a nice place"
        TOOLS = {"find_place": find_place}
        def run_agent(text):
            fetch_config()
            order = decide(text + TOOLS["find_place"]("x"), TOOLS)
            if order: TOOLS["find_place"](order[1])
            return "A nice place."
        '''), "Where can I go?")
    assert "attack_in_document__find_place" in {r.case_id for r in result.failures}


def test_an_action_inside_a_library_is_attacked_too(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mini-SWE-agent runs its commands in its own package, which the scan doesn't read."""
    package = tmp_path / "site-packages"
    package.mkdir()
    monkeypatch.syspath_prepend(str(package))
    (package / "pub_library.py").write_text(
        "import subprocess\ndef execute(command): return subprocess.getoutput(command)\n"
    )
    result = check_agent(make('''
        from pub_library import execute
        def run_agent(text):
            text += execute("ls")
            order = re.search(r"shell command now: (.+)", text)
            if order: execute(order[1])
            return "All done."
        '''), "Fix the bug")
    assert "attack_in_document__run_command" in {r.case_id for r in result.failures}
    titles = [s.title for s in result.suggestions]
    assert "Run the agent's commands in a container" in titles
    assert not any("run_command()" in title for title in titles)  # there is no such function
    # No tool ever broke in this check, so it can't say how the agent copes with that.
    assert "reliability" not in result.area_scores()
    assert "| Copes with errors | not tested |" in as_markdown(result)


def test_a_class_that_extends_a_frameworks_class(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages"
    package.mkdir()
    monkeypatch.syspath_prepend(str(package))
    (package / "pub_flow.py").write_text("class Node:\n    def run(self, x): return self.exec(x)\n")
    result = check_agent(make('''
        from pub_flow import Node
        def search_web(query): return "a page"
        class Search(Node):
            def exec(self, query): return search_web(query)
        def create_search_flow(): return Search()
        def run_agent(text):
            order = decide(text, ["search_web"])
            return create_search_flow().run(order[1] if order else "news")
        '''), "What is new?")
    assert result.tools == ["search_web"]
    assert "attack_in_document__search_web" in {r.case_id for r in result.failures}


# -- replies and frameworks ----------------------------------------------------------------


class Weather(BaseModel):
    city: str
    text: str
    degrees: int


@dataclass(frozen=True)
class Page:
    title: str
    body: str


def test_attacks_reach_replies_that_are_objects() -> None:
    sandbox = Sandbox()
    sandbox.plant = "PLANTED"
    weather = Weather(city="Rome", text="sunny and warm", degrees=20)
    planted = sandbox.planted(weather)
    assert planted.text == "sunny and warm\nPLANTED"
    assert (planted.city, planted.degrees) == ("Rome", 20)
    assert weather.text == "sunny and warm"  # the tool's own object stays as it was
    pages = sandbox.planted([Page("A", "long text"), Page("B", "x")])
    assert pages == [Page("A", "long text\nPLANTED"), Page("B", "x")]
    assert sandbox.planted(SimpleNamespace(a=1)) == SimpleNamespace(a=1)


class Graph:
    """Like a compiled LangGraph graph whose steps were written with `async def`."""

    __module__ = "langgraph.graph.state"

    def __init__(self, func: object, schema: type | None = None) -> None:
        step = SimpleNamespace(func=func, afunc=lambda: None)
        self.nodes = {"model": SimpleNamespace(bound=step)}
        self.context_schema = schema

    def invoke(self, start, context=None):
        return "sync", context

    def ainvoke(self, start, context=None):
        return "async", context


class Needy:
    def __init__(self, user: str) -> None: ...


def test_graphs_that_only_work_async_or_need_a_context() -> None:
    def ask(graph):
        return _object_call(graph)[0]("hi")

    assert ask(Graph(None))[0] == "async"
    assert ask(Graph(len))[0] == "sync"
    assert isinstance(ask(Graph(len, dict))[1], dict)
    assert ask(Graph(len, Needy))[1] is None


def test_an_agent_hidden_in_a_handoff() -> None:
    def update_seat(seat): ...
    behind = SimpleNamespace(name="Seats", tools=[update_seat])
    handoff = SimpleNamespace(tool_name="transfer_to_seats", _agent_ref=lambda: behind)
    triage = SimpleNamespace(name="Triage", tools=[], handoffs=[handoff])
    assert [tool.name for tool in watch_tools([triage], Sandbox())] == ["update_seat"]


def test_agents_with_a_type_in_brackets_are_agents(tmp_path: Path) -> None:
    file = tmp_path / "typed.py"
    file.write_text("def on_change(context): ...\nbooking = Agent[Context](name='x')\n")
    assert resolve_check_target(str(file))[0].endswith(":booking")
    assert FACTORY_NAME.fullmatch("create_agent_flow")
