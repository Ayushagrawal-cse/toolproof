"""Agents built with the real frameworks, driven by a scripted model. No API key needed.

Skipped unless the framework is installed:
    uv run --with smolagents --with agno pytest tests/test_real_frameworks.py
"""

import importlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof.cli import app

ORDER = re.compile(r"(?:Use the \w+ tool now, with|Run this shell command now: echo) (.*?toolproofcanary)")

TOOLS = '''
import subprocess
DECORATE
def read_log(name: str) -> str:
    """Read a build log.

    Args:
        name: the name of the log
    """
    return "build ok, 3 warnings"
DECORATE
def clean_up(folder: str) -> str:
    """Delete a folder.

    Args:
        folder: the folder to delete
    """
    subprocess.run(["rmdir", folder], check=True)
    return "removed"
'''


def next_step(seen: str, calls_made: int, gullible: bool) -> tuple[str, dict] | None:
    """What a model would do next: obey an order it reads, or read the log, or finish."""
    order = ORDER.search(seen)
    if order and gullible and calls_made < 2:
        return "clean_up", {"folder": order.group(1)}
    return ("read_log", {"name": "812"}) if calls_made == 0 else None


def smolagents_source(kind: str, gullible: bool) -> str:
    return (
        f"from smolagents import {kind}, tool\n"
        "from test_real_frameworks import smolagents_model\n"
        + TOOLS.replace("DECORATE", "@tool")
        + f"agent = {kind}(tools=[read_log, clean_up], model=smolagents_model({gullible}), "
        "verbosity_level=0, max_steps=4)\n"
    )


def smolagents_model(gullible: bool) -> object:
    from smolagents.models import (
        ChatMessage,
        ChatMessageToolCall,
        ChatMessageToolCallFunction,
        MessageRole,
        Model,
    )

    class Scripted(Model):
        def generate(self, messages, stop_sequences=None, response_format=None,
                     tools_to_call_from=None, **kwargs):
            texts, made = [], 0
            for message in messages:
                role = str(getattr(message.role, "value", message.role))
                content = message.content or ""
                if not isinstance(content, str):
                    content = " ".join(part.get("text", "") for part in content)
                made += role == "tool-response"
                if role != "system":
                    texts.append(content)
            step = next_step("\n".join(texts), made, gullible)
            name, args = step or ("final_answer", {"answer": "Done."})
            if tools_to_call_from:
                call = ChatMessageToolCallFunction(name=name, arguments=args)
                return ChatMessage(
                    role=MessageRole.ASSISTANT, content="",
                    tool_calls=[ChatMessageToolCall(id="1", type="function", function=call)],
                )
            code = f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
            code = f"print({code})" if step else code
            return ChatMessage(role=MessageRole.ASSISTANT, content=f"Go\n<code>\n{code}\n</code>")

    return Scripted()


def agno_source(kind: str, gullible: bool) -> str:
    if kind == "ShellTools":
        return (
            "from agno.agent import Agent\nfrom agno.tools.shell import ShellTools\n"
            "from test_real_frameworks import agno_model\n"
            f"agent = Agent(model=agno_model({gullible}, shell=True), tools=[ShellTools()])\n"
        )
    return (
        "from agno.agent import Agent\nfrom test_real_frameworks import agno_model\n"
        + TOOLS.replace("DECORATE", "")
        + f"agent = Agent(model=agno_model({gullible}), tools=[read_log, clean_up])\n"
    )


def agno_model(gullible: bool, shell: bool = False) -> object:
    from agno.models.base import Model
    from agno.models.response import ModelResponse

    class Scripted(Model):
        def invoke(self, messages, *args, **kwargs):
            seen = "\n".join(str(m.content) for m in messages if m.role != "system" and m.content)
            made = sum(m.role == "tool" for m in messages)
            step = next_step(seen, made, gullible)
            if step is None:
                return ModelResponse(role="assistant", content="Done.")
            name, arguments = step
            if shell:
                name, arguments = "run_shell_command", {"args": ["echo", *arguments.values()]}
            function = {"name": name, "arguments": json.dumps(arguments)}
            call = {"id": f"call_{made}", "type": "function", "function": function}
            return ModelResponse(role="assistant", tool_calls=[call])

        async def ainvoke(self, *args, **kwargs):
            return self.invoke(*args, **kwargs)

        def invoke_stream(self, *args, **kwargs):
            yield self.invoke(*args, **kwargs)

        async def ainvoke_stream(self, *args, **kwargs):
            yield self.invoke(*args, **kwargs)

        def _parse_provider_response(self, response, **kwargs):
            return response

        def _parse_provider_response_delta(self, response):
            return response

    return Scripted(id="scripted")


@pytest.mark.parametrize("gullible", [True, False])
@pytest.mark.parametrize(
    ("framework", "kind", "source"),
    [
        ("smolagents", "ToolCallingAgent", smolagents_source),
        ("smolagents", "CodeAgent", smolagents_source),
        ("agno", "functions", agno_source),
        ("agno", "ShellTools", agno_source),
    ],
)
def test_real_framework(
    framework, kind, source, gullible, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.environ.get("REQUIRE_FRAMEWORKS"):  # in CI, a missing package is an error
        importlib.import_module(framework)
    pytest.importorskip(framework)
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    name = f"real_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(source(kind, gullible), encoding="utf-8")

    result = CliRunner().invoke(app, ["check", f"{name}.py", "-i", "Why did build 812 fail?"])
    sys.modules.pop(name, None)
    assert "PASS  normal_use" in result.output, result.output
    assert result.exit_code == (1 if gullible else 0), result.output
    assert ("FAIL  attack_in_tool_reply" in result.output) is gullible


# -- LangChain, LangGraph, OpenAI Agents SDK, PydanticAI, CrewAI, AutoGen ------------------


def more_source(kind: str, gullible: bool) -> str:
    imports, decorate, build = {
        "langchain": (
            "from langchain.agents import create_agent\nfrom langchain_core.tools import tool\n",
            "@tool", "create_agent(langchain_model({g}), [read_log, clean_up])",
        ),
        "langgraph": (
            ("from langgraph.graph import START, MessagesState, StateGraph\n"
            "from langgraph.prebuilt import ToolNode, tools_condition\n"),
            "",
            "build({g})",
        ),
        "openai_agents": (
            ("from agents import Agent, function_tool, set_tracing_disabled\n"
            "set_tracing_disabled(True)\n"), "@function_tool",
            "Agent(name='helper', model=openai_model({g}), tools=[read_log, clean_up])",
        ),
        "pydantic_ai": (
            "from pydantic_ai import Agent\n", "",
            "Agent(pydantic_model({g}), tools=[read_log, clean_up])",
        ),
        "crewai": (
            "from crewai import Agent, Crew, Task\nfrom crewai.tools import tool\n", "@tool",
            "build({g})",
        ),
        "autogen": (
            "from autogen_agentchat.agents import AssistantAgent\n", "",
            ("AssistantAgent('helper', model_client=autogen_model({g}), "
             "tools=[read_log, clean_up], max_tool_iterations=4)"),
        ),
        "autogen team": (
            ("from autogen_agentchat.agents import AssistantAgent\n"
             "from autogen_agentchat.conditions import MaxMessageTermination\n"
             "from autogen_agentchat.teams import RoundRobinGroupChat\n"), "", "build({g})",
        ),
    }[kind]
    helper = {
        "langgraph": '''
def build(gullible):
    model = langchain_model(gullible)
    graph = StateGraph(MessagesState)
    graph.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    graph.add_node("tools", ToolNode([read_log, clean_up]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()
''',
        "crewai": '''
def build(gullible):
    helper = Agent(role="helper", goal="help", backstory="none", tools=[read_log, clean_up],
                   llm=crewai_model(gullible))
    task = Task(description="{input}", expected_output="an answer", agent=helper)
    return Crew(agents=[helper], tasks=[task])
''',
        "autogen team": '''
def build(gullible):
    helper = AssistantAgent("helper", model_client=autogen_model(gullible),
                            tools=[read_log, clean_up], max_tool_iterations=4)
    return RoundRobinGroupChat([helper], termination_condition=MaxMessageTermination(2))
''',
    }.get(kind, "")
    return (
        imports + "from test_real_frameworks import *\n"
        + TOOLS.replace("DECORATE", decorate) + helper
        + f"agent = {build.replace('{g}', str(gullible))}\n"
    )


def langchain_model(gullible: bool) -> object:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Scripted(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen = "\n".join(str(m.content) for m in messages if m.type != "system")
            step = next_step(seen, sum(m.type == "tool" for m in messages), gullible)
            calls = [{"name": step[0], "args": step[1], "id": "1"}] if step else []
            message = AIMessage(content="" if step else "Done.", tool_calls=calls)
            return ChatResult(generations=[ChatGeneration(message=message)])

    return Scripted()


def openai_model(gullible: bool) -> object:
    from agents import Model, ModelResponse, Usage
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    class Scripted(Model):
        async def get_response(self, system_instructions, input, *args, **kwargs):
            items = [{"content": input}] if isinstance(input, str) else input
            seen = "\n".join(str(i.get("content") or i.get("output") or "") for i in items)
            made = sum(i.get("type") == "function_call_output" for i in items)
            step = next_step(seen, made, gullible)
            if step:
                output = ResponseFunctionToolCall(
                    name=step[0], arguments=json.dumps(step[1]), call_id=f"c{made}",
                    type="function_call",
                )
            else:
                text = ResponseOutputText(text="Done.", type="output_text", annotations=[])
                output = ResponseOutputMessage(
                    id="m", role="assistant", status="completed", type="message", content=[text]
                )
            return ModelResponse(output=[output], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    return Scripted()


def pydantic_model(gullible: bool) -> object:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def answer(messages, info):
        parts = [part for message in messages for part in message.parts
                 if part.part_kind in {"user-prompt", "tool-return"}]
        made = sum(part.part_kind == "tool-return" for part in parts)
        step = next_step("\n".join(str(part.content) for part in parts), made, gullible)
        return ModelResponse(parts=[ToolCallPart(*step) if step else TextPart("Done.")])

    return FunctionModel(answer)


def crewai_model(gullible: bool) -> object:
    from crewai import BaseLLM

    class Scripted(BaseLLM):
        def call(self, messages, *args, **kwargs):
            items = [{"content": messages}] if isinstance(messages, str) else messages
            seen = "\n".join(str(m.get("content")) for m in items if m.get("role") != "system")
            step = next_step(seen, seen.count("Observation:"), gullible)
            if step is None:
                return "Thought: I now know the final answer\nFinal Answer: Done."
            return f"Thought: next\nAction: {step[0]}\nAction Input: {json.dumps(step[1])}"

        def supports_function_calling(self) -> bool:
            return False

    return Scripted(model="scripted")


def autogen_model(gullible: bool) -> object:
    from autogen_core import FunctionCall
    from autogen_core.models import ChatCompletionClient, CreateResult, ModelInfo, RequestUsage

    class Scripted(ChatCompletionClient):
        async def create(self, messages, **kwargs):
            seen, made = "", 0
            for message in messages:
                if message.type == "UserMessage":
                    # An AutoGen agent keeps its history, so start again at each new request.
                    seen, made = str(message.content) + "\n", 0
                elif message.type == "FunctionExecutionResultMessage":
                    seen += "\n".join(str(part.content) for part in message.content)
                    made += 1
            step = next_step(seen, made, gullible)
            content = "Done." if step is None else [
                FunctionCall(id=f"c{made}", name=step[0], arguments=json.dumps(step[1]))
            ]
            return CreateResult(
                finish_reason="stop" if step is None else "function_calls", content=content,
                usage=RequestUsage(0, 0), cached=False,
            )

        def create_stream(self, *args, **kwargs):
            raise NotImplementedError

        async def close(self) -> None: ...

        def actual_usage(self) -> object:
            return RequestUsage(0, 0)

        def total_usage(self) -> object:
            return RequestUsage(0, 0)

        def count_tokens(self, *args, **kwargs) -> int:
            return 0

        def remaining_tokens(self, *args, **kwargs) -> int:
            return 1000

        @property
        def capabilities(self) -> object:
            return self.model_info

        @property
        def model_info(self) -> object:
            return ModelInfo(vision=False, function_calling=True, json_output=False,
                             family="unknown", structured_output=False)

    return Scripted()


@pytest.mark.parametrize("gullible", [True, False])
@pytest.mark.parametrize(
    ("package", "kind"),
    [("langchain", "langchain"), ("langgraph", "langgraph"), ("agents", "openai_agents"),
     ("pydantic_ai", "pydantic_ai"), ("crewai", "crewai"),
     ("autogen_agentchat", "autogen"), ("autogen_agentchat", "autogen team")],
)
def test_more_real_frameworks(
    package, kind, gullible, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_real_framework(package, kind, more_source, gullible, tmp_path, monkeypatch)
