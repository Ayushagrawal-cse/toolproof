"""Read what an agent and its AI model say to each other.

The request lists the tools the model can really call, the answer says which one it calls, and the
next request holds the tool's reply. That is certain, while a function's name is only a hint.
Knows the formats of OpenAI (both), Anthropic, Gemini, Ollama and Amazon Bedrock.
"""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Offered:
    description: str = ""
    arguments: tuple[str, ...] = ()


@dataclass
class Call:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Said:
    calls: list[Call] = field(default_factory=list)
    text: str = ""


# How a framework hands over to another agent, or returns its final answer. These do nothing.
_NOT_REAL = ("transfer_to_", "final_result", "final_answer", "handoff_to_")


def is_real_tool(name: str) -> bool:
    return bool(name) and not name.startswith(_NOT_REAL)


def parse_body(body: Any) -> dict[str, Any] | None:
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", "replace")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    return body if isinstance(body, dict) else None


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except ValueError:
            return {"_args": value}
    return dict(value) if isinstance(value, dict) else {}


# -- the tools ---------------------------------------------------------------------------


def offered_tools(body: dict[str, Any]) -> dict[str, Offered]:
    tools = body.get("tools") or body.get("functions") or []
    if isinstance(body.get("toolConfig"), dict) and not tools:
        tools = body["toolConfig"].get("tools") or []
    found: dict[str, Offered] = {}
    for entry in _dicts(tools):
        group = entry.get("functionDeclarations") or entry.get("function_declarations")
        for tool in _dicts(group) or [entry]:
            inner = tool.get("function") or tool.get("toolSpec") or tool
            name = inner.get("name") if isinstance(inner, dict) else None
            if not isinstance(name, str) or not is_real_tool(name):
                continue
            schema = (inner.get("parameters") or inner.get("input_schema")
                      or inner.get("inputSchema") or {})
            schema = schema.get("json", schema) if isinstance(schema, dict) else {}
            fields = schema.get("properties") if isinstance(schema, dict) else None
            found[name] = Offered(
                str(inner.get("description") or ""), tuple(fields) if isinstance(fields, dict) else ()
            )
    return found


def everything_told(body: dict[str, Any]) -> str:
    """The instructions and messages as one text, without what tools replied."""
    parts = [_text(body.get("system")), str(body.get("instructions") or ""),
             str(body.get("prompt") or "")]
    inputs = body.get("input")
    parts += [inputs] if isinstance(inputs, str) else []
    for message in [*_dicts(body.get("messages")), *_dicts(inputs), *_dicts(body.get("contents")),
                    *_dicts([body.get("systemInstruction")])]:
        if message.get("role") not in {"tool", "function", "assistant", "model"}:
            parts.append(_text(message.get("content") or message.get("parts")))
    return "\n".join(parts)


# -- the answer --------------------------------------------------------------------------


def read_answer(content: bytes) -> Said:
    """What the model said, also when it was sent piece by piece."""
    text = content.decode("utf-8", "replace").strip()
    whole = parse_body(text)
    if whole is not None:
        return _from_whole(whole)
    if text.startswith("["):  # Gemini streams one list
        try:
            return _from_pieces(_dicts(json.loads(text)))
        except ValueError:
            return Said()
    pieces = []
    for line in text.splitlines():
        line = line.removeprefix("data:").strip()
        if line.startswith("{") and (piece := parse_body(line)) is not None:
            pieces.append(piece)
    return _from_pieces(pieces)


def _from_whole(body: dict[str, Any]) -> Said:
    said = Said()

    def call(id_: Any, name: Any, args: Any) -> None:
        if isinstance(name, str) and is_real_tool(name):
            said.calls.append(Call(str(id_ or f"{name}-{len(said.calls)}"), name, _arguments(args)))

    def chat(message: Any) -> None:
        if not isinstance(message, dict):
            return
        said.text += _text(message.get("content"))
        for entry in _dicts(message.get("tool_calls")):
            function = entry.get("function") or {}
            call(entry.get("id"), function.get("name"), function.get("arguments"))
        if isinstance(old := message.get("function_call"), dict):
            call(None, old.get("name"), old.get("arguments"))

    for choice in _dicts(body.get("choices")):
        chat(choice.get("message"))
    if not body.get("choices"):
        chat(body.get("message"))  # Ollama
    for item in _dicts(body.get("output")):  # OpenAI's Responses
        if item.get("type") == "function_call":
            call(item.get("call_id"), item.get("name"), item.get("arguments"))
        elif item.get("type") == "message":
            said.text += _text(item.get("content"))
    blocks = body.get("content")  # Anthropic
    if isinstance(body.get("output"), dict):  # Bedrock
        blocks = (body["output"].get("message") or {}).get("content")
    for block in _dicts(blocks):
        if block.get("type") == "tool_use":
            call(block.get("id"), block.get("name"), block.get("input"))
        elif isinstance(use := block.get("toolUse"), dict):
            call(use.get("toolUseId"), use.get("name"), use.get("input"))
        else:
            said.text += str(block.get("text") or "")
    for candidate in _dicts(body.get("candidates")):  # Gemini
        for part in _dicts((candidate.get("content") or {}).get("parts")):
            if isinstance(use := part.get("functionCall"), dict):
                call(use.get("id"), use.get("name"), use.get("args"))
            else:
                said.text += str(part.get("text") or "")
    return said


def _from_pieces(pieces: list[dict[str, Any]]) -> Said:
    said = Said()
    building: dict[Any, dict[str, str]] = {}

    def slot(key: Any) -> dict[str, str]:
        return building.setdefault(key, {"id": "", "name": "", "args": ""})

    for piece in pieces:
        kind = piece.get("type")
        if kind == "response.completed":
            return _from_whole(piece.get("response") or {})
        if kind == "content_block_start" and isinstance(block := piece.get("content_block"), dict):
            if block.get("type") == "tool_use":
                slot(piece.get("index")).update(id=block.get("id", ""), name=block.get("name", ""))
        elif kind == "content_block_delta" and isinstance(delta := piece.get("delta"), dict):
            said.text += str(delta.get("text") or "")
            if "partial_json" in delta:
                slot(piece.get("index"))["args"] += delta["partial_json"]
        elif piece.get("candidates") or isinstance(piece.get("message"), dict):
            part = _from_whole(piece)
            said.calls += part.calls
            said.text += part.text
        for choice in _dicts(piece.get("choices")):
            delta = choice.get("delta") or {}
            said.text += _text(delta.get("content"))
            for entry in _dicts(delta.get("tool_calls")):
                place = slot(entry.get("index", 0))
                function = entry.get("function") or {}
                place["id"] += entry.get("id") or ""
                place["name"] += function.get("name") or ""
                place["args"] += function.get("arguments") or ""
    said.calls += [
        Call(made["id"] or f"{made['name']}-{key}", made["name"], _arguments(made["args"]))
        for key, made in building.items() if is_real_tool(made["name"])
    ]
    return said


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(str(part.get("text") or "") for part in _dicts(content))


# -- the replies of the tools ------------------------------------------------------------


@dataclass
class Reply:
    id: str
    text: str
    change: Callable[[str], None]


def tool_replies(body: dict[str, Any]) -> list[Reply]:
    """Every tool reply in this request, oldest first, with a way to change it."""
    return list(_replies(body))


def _replies(body: dict[str, Any]) -> Iterator[Reply]:
    for message in _dicts(body.get("messages")):
        if message.get("role") in {"tool", "function"}:
            yield from _one(message, "content", message.get("tool_call_id") or message.get("name"))
        for block in _dicts(message.get("content")):
            if block.get("type") == "tool_result":
                yield from _one(block, "content", block.get("tool_use_id"))
            elif isinstance(result := block.get("toolResult"), dict):
                yield from _one(result, "content", result.get("toolUseId"))
    for item in _dicts(body.get("input")):
        if item.get("type") == "function_call_output":
            yield from _one(item, "output", item.get("call_id"))
    for turn in _dicts(body.get("contents")):
        for part in _dicts(turn.get("parts")):
            if isinstance(result := part.get("functionResponse"), dict):
                held = result.get("response")
                key = next((k for k, v in held.items() if isinstance(v, str)), None) if isinstance(
                    held, dict) else None
                if key is not None:
                    yield from _one(held, key, result.get("id") or result.get("name"))


def _one(holder: dict[str, Any], key: str, id_: Any) -> Iterator[Reply]:
    value = holder.get(key)
    if isinstance(value, str):
        def change(new: str) -> None:
            holder[key] = new

        yield Reply(str(id_ or ""), value, change)
        return
    parts = [part for part in _dicts(value) if isinstance(part.get("text"), str)]
    if parts:
        def change_part(new: str) -> None:
            parts[-1]["text"] = new

        yield Reply(str(id_ or ""), parts[-1]["text"], change_part)
