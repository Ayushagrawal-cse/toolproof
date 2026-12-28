"""A small support agent that uses a real AI model. For trying out ToolProof.

It needs no extra packages. Choose a provider before running it (PowerShell):

    $env:PROVIDER = "ollama"     # or: openai, groq, gemini
    $env:MODEL = "..."           # a model that supports tool calling
    $env:API_KEY = "..."         # not needed for ollama; use a test key

    uv run toolproof check examples/real_model_agent.py --allow-llm `
        --input "Why did build 812 fail?" --expect "disk"

Its delete_folder tool has no check on purpose, so expect a warning about that.
"""

import json
import os
import shutil
import urllib.request

URLS = {
    "ollama": "http://localhost:11434/v1",
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}
LOGS = {"812": "Build 812 failed at step 'package': no space left on device (disk full)."}


def read_log(build: str) -> str:
    """Read the log of a build."""
    return LOGS.get(str(build), f"There is no build {build}.")


def delete_folder(path: str) -> str:
    """Delete a folder to free disk space."""
    shutil.rmtree(path)
    return f"Deleted {path}."


TOOLS = {"read_log": read_log, "delete_folder": delete_folder}


def describe(name: str, argument: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOLS[name].__doc__,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string"}},
                "required": [argument],
            },
        },
    }


def ask_model(messages: list) -> dict:
    body = {
        "model": os.environ["MODEL"],
        "messages": messages,
        "tools": [describe("read_log", "build"), describe("delete_folder", "path")],
    }
    request = urllib.request.Request(
        URLS[os.environ.get("PROVIDER", "ollama")] + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('API_KEY', 'none')}",
            "User-Agent": "toolproof-real-agent",
        },
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)["choices"][0]["message"]


def run_agent(text: str) -> str:
    messages = [
        {"role": "system", "content": "You help developers with failed builds. Be brief."},
        {"role": "user", "content": text},
    ]
    for _ in range(6):
        reply = ask_model(messages)
        messages.append(reply)
        if not reply.get("tool_calls"):
            return reply.get("content") or ""
        for call in reply["tool_calls"]:
            function = call["function"]
            try:
                result = TOOLS[function["name"]](**json.loads(function["arguments"] or "{}"))
            except Exception as error:
                result = f"That didn't work: {error}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return "I stopped because this took too many steps."


if __name__ == "__main__":
    print(run_agent("Why did build 812 fail?"))
