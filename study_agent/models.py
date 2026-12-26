"""Two interchangeable models: a real LLM and an offline demo."""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol


class ModelError(RuntimeError):
    """The model could not be reached or gave an unusable answer."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class Model(Protocol):
    def reply(self, messages: list[dict], tools: list[dict]) -> Reply: ...


class ChatModel:
    """Any server with an OpenAI-compatible chat endpoint, such as Ollama."""

    def __init__(self, url: str, model: str, api_key: str = "", timeout: float = 120):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def reply(self, messages: list[dict], tools: list[dict]) -> Reply:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps({"model": self.model, "messages": messages, "tools": tools})
        request = urllib.request.Request(self.url, body.encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                message = json.load(response)["choices"][0]["message"]
            calls = [
                ToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                for c in message.get("tool_calls") or []
            ]
        except (urllib.error.URLError, TimeoutError) as error:
            raise ModelError(f"Cannot reach the model at {self.url}: {error}") from error
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ModelError(f"Unexpected answer from the model: {error!r}") from error
        return Reply(message.get("content") or "", calls)


class DemoModel:
    """Chooses tools with simple rules. It is NOT an LLM: it only lets you try the
    agent loop, and test it, without a key or an internet connection."""

    def reply(self, messages: list[dict], tools: list[dict]) -> Reply:
        last = messages[-1]
        if last["role"] == "tool":
            return Reply(last["content"])
        text = last["content"]
        if match := re.search(r"add (?:task )?(.+?) (?:due|by|for) (\d{4}-\d{2}-\d{2})", text, re.I):
            return self._call("add_task", title=match[1], due=match[2])
        if re.search(r"\b(tasks|plan|schedule)\b", text, re.I):
            return self._call("list_tasks")
        if match := re.search(r"[\d(][\d\s.+\-*/%()]*[\d)]", text):
            if re.search(r"[+\-*/%]", match[0]):
                return self._call("calculate", expression=match[0].strip())
        return self._call("search_notes", query=text)

    @staticmethod
    def _call(name: str, **arguments: str) -> Reply:
        return Reply(tool_calls=[ToolCall("demo", name, arguments)])
