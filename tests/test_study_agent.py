from pathlib import Path

import pytest

from study_agent.agent import Agent
from study_agent.calculator import calculate
from study_agent.models import DemoModel, Reply, ToolCall
from study_agent.planner import Planner
from study_agent.search import NoteIndex
from study_agent.tools import build_toolbox

NOTES = Path(__file__).parent.parent / "notes"


@pytest.fixture
def toolbox():
    planner = Planner(":memory:")
    yield build_toolbox(NoteIndex.from_folder(NOTES), planner)
    planner.close()


class ScriptedModel:
    """Returns prepared replies, so tests of the loop are repeatable."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def reply(self, messages, tools):
        return self.replies.pop(0)


@pytest.mark.parametrize(
    "expression, expected", [("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("-2 ** 2", -4), ("7 % 4", 3)]
)
def test_calculator(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "1 / 0", "9 ** 9 ** 9", "2 +", "True + 1", "x"]
)
def test_calculator_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises(ValueError):
        calculate(expression)


@pytest.mark.parametrize(
    "query, source, word",
    [
        ("complexity of binary search", "algorithms.md", "halving"),
        ("what does ACID mean", "databases.md", "atomicity"),
        ("why does an index slow writes", "databases.md", "index"),
    ],
)
def test_search_ranks_the_right_passage_first(query, source, word):
    _, best = NoteIndex.from_folder(NOTES).search(query)[0]
    assert best.source == source and word in best.text


def test_search_without_match_or_notes():
    assert NoteIndex.from_folder(NOTES).search("volcano") == []
    assert NoteIndex([]).search("anything") == []


def test_tasks_persist_and_are_sorted(tmp_path):
    database = str(tmp_path / "study.db")
    first = Planner(database)
    first.add("Later", "2027-02-01")
    first.add("Sooner", "2027-01-01")
    first.close()
    second = Planner(database)
    assert [title for _, title, _ in second.list()] == ["Sooner", "Later"]
    second.close()


def test_tool_errors_are_returned_as_text(toolbox):
    assert "unknown tool" in toolbox.run("delete_everything", {})
    assert "expects" in toolbox.run("calculate", {})
    assert toolbox.run("add_task", {"title": "Exam", "due": "tomorrow"}).startswith("Error")


def test_agent_chains_several_tools(toolbox):
    model = ScriptedModel(
        Reply(tool_calls=[ToolCall("1", "calculate", {"expression": "6 * 7"})]),
        Reply(tool_calls=[ToolCall("2", "add_task", {"title": "Revise", "due": "2027-01-10"})]),
        Reply("Done"),
    )
    agent = Agent(model, toolbox)
    assert agent.ask("Calculate, then plan") == "Done"
    assert [m["content"] for m in agent.messages if m["role"] == "tool"][0] == "42"
    assert "Revise" in toolbox.run("list_tasks", {})


def test_agent_stops_at_the_step_limit(toolbox):
    call = Reply(tool_calls=[ToolCall("1", "list_tasks", {})])
    agent = Agent(ScriptedModel(call, call, call), toolbox, max_steps=3)
    assert "step limit" in agent.ask("Loop")


def test_demo_model_end_to_end(toolbox):
    agent = Agent(DemoModel(), toolbox)
    assert agent.ask("What is 12 * 3?") == "36"
    assert "saved" in agent.ask("add task algorithms exercises due 2027-01-15")
    assert "algorithms exercises" in agent.ask("show my tasks")
    assert "O(log n)" in agent.ask("complexity of binary search")
