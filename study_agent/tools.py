"""Describes each tool to the model and runs the one it asks for."""

from collections.abc import Callable
from dataclasses import dataclass

from .calculator import calculate
from .planner import Planner
from .search import NoteIndex


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]  # parameter name -> description (all are strings)
    function: Callable[..., str]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        name: {"type": "string", "description": text}
                        for name, text in self.parameters.items()
                    },
                    "required": list(self.parameters),
                },
            },
        }


class ToolBox:
    def __init__(self, tools: list[Tool]):
        self.tools = {tool.name: tool for tool in tools}

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self.tools.values()]

    def run(self, name: str, arguments: dict) -> str:
        """Errors are returned as text so the model can read them and try again."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'"
        if set(arguments) != set(tool.parameters):
            return f"Error: {name} expects {sorted(tool.parameters)}, got {sorted(arguments)}"
        try:
            return tool.function(**{key: str(value) for key, value in arguments.items()})
        except ValueError as error:
            return f"Error: {error}"


def build_toolbox(index: NoteIndex, planner: Planner) -> ToolBox:
    def search_notes(query: str) -> str:
        results = index.search(query)
        if not results:
            return "No matching notes."
        return "\n".join(f"[{passage.source}] {passage.text}" for _, passage in results)

    def add_task(title: str, due: str) -> str:
        return f"Task {planner.add(title, due)} saved: {title} (due {due})"

    def list_tasks() -> str:
        rows = planner.list()
        return "\n".join(f"{due}  {title}" for _, title, due in rows) or "No tasks yet."

    return ToolBox(
        [
            Tool("search_notes", "Search the student's course notes.", {"query": "Keywords"}, search_notes),
            Tool("calculate", "Evaluate arithmetic.", {"expression": "For example 2 * (3 + 4)"},
                 lambda expression: f"{calculate(expression):g}"),
            Tool("add_task", "Save a study task.", {"title": "Task name", "due": "Date, YYYY-MM-DD"}, add_task),
            Tool("list_tasks", "List saved study tasks by due date.", {}, list_tasks),
        ]
    )
