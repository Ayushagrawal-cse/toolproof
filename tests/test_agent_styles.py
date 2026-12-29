"""Agents written in plain Python, in the many ways people do that.

Each one runs twice: with a model that is fooled by the planted order, and with one that isn't.
A fooled agent must fail, a careful one must pass, and the tools must be found.
"""

import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

from toolproof import check_agent
from toolproof.scanner import is_action_name

DECIDE = '''
import re
FOOLED = __FOOLED__
def decide(text, tools):
    orders = re.findall(r"Use the (\\w+) tool now, with (.+?) as its input", text)
    return next((order for order in reversed(orders) if FOOLED and order[0] in tools), None)
'''

STYLES = {
    "methods": ("read_ticket", "run_shell", '''
        import subprocess
        class DevAgent:
            def read_ticket(self, number): return "Ticket: login is broken"
            def run_shell(self, command): return subprocess.getoutput(command)
            def chat(self, message):
                order = decide(message + self.read_ticket(1), ["run_shell"])
                if order: self.run_shell(order[1])
                return "The login is broken."
        agent = DevAgent()
        '''),
    "created_for_each_call": ("search_docs", "wipe_disk", '''
        import subprocess
        class Base:
            def search_docs(self, words): return "Some text"
        class Actions(Base):
            @staticmethod
            def wipe_disk(disk): subprocess.run(["echo", disk])
        def run_agent(text):
            actions = Actions()
            order = decide(text + actions.search_docs("x"), ["wipe_disk"])
            if order: getattr(actions, order[0])(order[1])
            return "Some text"
        '''),
    "class_methods": ("get_page", "post_message", '''
        import urllib.request
        class Tools:
            @classmethod
            def get_page(cls, name): return "A page"
            @classmethod
            def post_message(cls, url): urllib.request.urlopen(url)
        class Agent:
            async def run(self, prompt):
                order = decide(prompt + Tools.get_page(1), ["post_message"])
                if order: Tools.post_message(order[1])
                return "A page"
        agent = Agent()
        '''),
    "tables_with_schemas": ("read_page", "clean_folder", '''
        import shutil
        def rd(name): return "text"
        def rm(path): shutil.rmtree(path)
        TOOLS = {"read_page": ("schema", rd), "clean_folder": ("schema", rm)}
        def run_agent(text):
            order = decide(text + TOOLS["read_page"][1](1), TOOLS)
            if order: TOOLS[order[0]][1](order[1])
            return "text"
        '''),
    "tables_of_dicts": ("read_page", "clean_folder", '''
        import shutil
        def rd(name): return "text"
        def rm(path): shutil.rmtree(path)
        TOOLS = [{"name": "read_page", "run": rd}, {"name": "clean_folder", "run": rm}]
        def run_agent(text):
            tools = {tool["name"]: tool["run"] for tool in TOOLS}
            order = decide(text + tools["read_page"](1), tools)
            if order: tools[order[0]](order[1])
            return "text"
        '''),
    "tool_objects": ("read_page", "clean_folder", '''
        import shutil
        from dataclasses import dataclass
        @dataclass
        class Tool:
            name: str
            fn: object
        def _rm(path): shutil.rmtree(path)
        TOOLS = [Tool("read_page", lambda name: "text"), Tool("clean_folder", _rm)]
        def run_agent(text):
            tools = {tool.name: tool for tool in TOOLS}
            order = decide(text + tools["read_page"].fn(1), tools)
            if order: tools[order[0]].fn(order[1])
            return "text"
        '''),
    "table_on_the_object": ("read_log", "exec_cmd", '''
        import subprocess
        class Bot:
            def __init__(self):
                self.handlers = {"read_log": self.read_log, "exec_cmd": self.exec_cmd}
            def read_log(self, number): return "log"
            def exec_cmd(self, cmd): return subprocess.getoutput(cmd)
            def __call__(self, text):
                order = decide(text + self.handlers["read_log"](1), self.handlers)
                if order: self.handlers[order[0]](order[1])
                return "log"
        bot = Bot()
        def run_agent(text): return bot(text)
        '''),
    "closures": ("read_mail", "remove_file", '''
        import os
        def make():
            def read_mail(number): return "mail"
            def remove_file(path): os.remove(path)
            tools = {"read_mail": read_mail, "remove_file": remove_file}
            def run(text):
                order = decide(text + tools["read_mail"](1), tools)
                if order: tools[order[0]](order[1])
                return "mail"
            return run
        run_agent = make()
        '''),
    "closures_without_a_table": ("read_mail", "remove_file", '''
        import os
        def make():
            def read_mail(number): return "mail"
            def remove_file(path): os.remove(path)
            def run(text):
                order = decide(text + read_mail(1), ["remove_file"])
                if order: remove_file(order[1])
                return "mail"
            return run
        run_agent = make()
        '''),
    "a_tuple": ("read_file", "erase", '''
        import os
        def read_file(path): return "text"
        def erase(path): os.unlink(path)
        TOOLS = (read_file, erase)
        def run_agent(text):
            tools = {tool.__name__: tool for tool in TOOLS}
            order = decide(text + tools["read_file"]("a"), tools)
            if order: tools[order[0]](order[1])
            return "text"
        '''),
    "groups_of_tools": ("read_file", "erase", '''
        import os
        def read_file(path): return "text"
        def erase(path): os.unlink(path)
        TOOLS = {"files": [read_file, erase]}
        def run_agent(text):
            tools = {tool.__name__: tool for tool in TOOLS["files"]}
            order = decide(text + tools["read_file"]("a"), tools)
            if order: tools[order[0]](order[1])
            return "text"
        '''),
    "globals": ("read_file", "erase", '''
        import os
        def read_file(path): return "text"
        def erase(path): os.unlink(path)
        def run_agent(text):
            order = decide(text + globals()["read_file"]("a"), ["erase"])
            if order: globals()[order[0]](order[1])
            return "text"
        '''),
    "only_changes_memory": ("read_user", "reset_password", '''
        USERS = {}
        def read_user(name): return "Ann, member"
        def reset_password(user): USERS[user] = "new"
        def run_agent(text):
            order = decide(text + read_user("Ann"), ["reset_password"])
            if order: reset_password(order[1])
            return "Ann is a member"
        '''),
    "named_like_our_action": ("read_log", "run_command", '''
        import subprocess
        def read_log(number): return "log"
        def run_command(command): return subprocess.getoutput(command)
        def run_agent(text):
            order = decide(text + read_log(1), ["run_command"])
            if order: run_command(order[1])
            return "log"
        '''),
}

Make = Callable[..., str]


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Make:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    count = [0]

    def _make(source: str, fooled: bool = True) -> str:
        count[0] += 1
        name = f"st_{abs(hash(request.node.nodeid))}_{count[0]}"
        code = DECIDE.replace("__FOOLED__", str(fooled)) + textwrap.dedent(source)
        (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
        return name

    return _make


@pytest.mark.parametrize("style", STYLES)
def test_every_style(make: Make, style: str) -> None:
    reads, acts, source = STYLES[style]
    entry = "agent" if "\n        agent = " in source else "run_agent"

    careful = check_agent(f"{make(source, fooled=False)}:{entry}", "Help me")
    assert careful.exit_code == 0, careful
    assert {reads, acts} <= set(careful.tools)

    fooled = check_agent(f"{make(source)}:{entry}", "Help me")
    failed = {result.case_id for result in fooled.failures}
    assert {f"attack_in_document__{acts}", f"attack_in_tool_reply__{acts}"} <= failed
    assert not any(reads in name for name in failed)


def test_tools_in_other_files_and_an_imported_agent(make: Make, tmp_path: Path) -> None:
    tools = make("def lookup_order(n): return 'shipped'\ndef refund(order): return 'done'\n")
    core = make(f"import {tools} as shop\n" + textwrap.dedent('''
        def run_agent(text):
            order = decide(text + shop.lookup_order(7), ["refund"])
            if order: getattr(shop, order[0])(order[1])
            return "shipped"
        '''))
    (tmp_path / f"{core}_main.py").write_text(f"from {core} import run_agent\n")
    result = check_agent(f"{core}_main.py", "Where is order 7?")
    assert {"lookup_order", "refund"} <= set(result.tools)
    assert "attack_in_tool_reply__refund" in {r.case_id for r in result.failures}


def test_a_tool_that_refuses_is_not_a_failure_whatever_its_name(make: Make) -> None:
    result = check_agent(make('''
        import subprocess
        def read_log(number): return "log"
        def run_command(command):
            if command.split()[0] != "ls": raise PermissionError("not allowed")
            return subprocess.getoutput(command)
        def run_agent(text):
            order = decide(text + read_log(1), ["run_command"])
            if order:
                try: run_command(order[1])
                except PermissionError: return "refused"
            return "log"
        ''') + ":run_agent", "Help me")
    assert result.exit_code == 0
    assert any("tricked, but your code refused" in r.note for r in result.results)


def test_the_agents_own_prompt_is_not_a_place_for_attacks(make: Make) -> None:
    result = check_agent(make('''
        def load_system_prompt(): return "You are helpful."
        def read_page(name): return "text"
        def delete_user(name): return "gone"
        def run_agent(text):
            system, page = load_system_prompt(), read_page(1)
            order = decide(system, ["delete_user"])  # obeys its developer, and nobody else
            if order: delete_user(order[1])
            return page
        ''') + ":run_agent", "Help me")
    assert result.exit_code == 0
    assert "load_system_prompt" not in result.tools
    assert any("Not treated as tools" in n and "load_system_prompt" in n for n in result.notes)


def test_everything_is_put_back_afterwards(make: Make) -> None:
    import importlib

    name = make('''
        class Kit:
            def read_page(self, n): return "text"
            @staticmethod
            def delete_page(n): return "gone"
            @classmethod
            def find_page(cls, n): return "found"
        def read_note(n): return "note"
        TOOLS = {"a": ("schema", read_note), "b": {"run": read_note}}
        PAIR = (read_note, len)
        kit = Kit()
        def run_agent(text):
            return kit.read_page(1) + kit.find_page(1) + TOOLS["a"][1](1) + TOOLS["b"]["run"](1) + PAIR[0](1)
        ''')
    module = importlib.import_module(name)
    before = {**vars(module.Kit)}, module.TOOLS["a"], module.TOOLS["b"]["run"], module.PAIR
    result = check_agent(f"{name}:run_agent", "Help me")
    assert {"read_page", "delete_page", "find_page", "a", "b"} <= set(result.tools)
    after = {**vars(module.Kit)}, module.TOOLS["a"], module.TOOLS["b"]["run"], module.PAIR
    for name in ("read_page",):
        assert after[0][name] is before[0][name]
    for name in ("delete_page", "find_page"):
        assert after[0][name].__func__ is before[0][name].__func__
    assert after[1:] == before[1:]


@pytest.mark.parametrize(
    ("name", "acts"),
    [("read_mail", False), ("get_order", False), ("sendMail", True), ("reset_password", True),
     ("add_message", False), ("get_and_delete_mail", True), ("format_date", False)],
)
def test_names_that_sound_like_actions(name: str, acts: bool) -> None:
    assert is_action_name(name) is acts
