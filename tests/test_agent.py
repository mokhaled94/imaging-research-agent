import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from imaging_agent import tools
from imaging_agent.config import Settings
from imaging_agent.graph import build_agent, run
from imaging_agent.tools import build_tools, calculate, evaluate, lookup_dicom, read_abstract


class ScriptedModel(GenericFakeChatModel):
    """Replays fixed replies and records what it was sent."""

    seen: list = []

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        return self.bind(tool_choice=tool_choice)

    def _generate(self, messages, stop=None, run_manager=None, tool_choice=None, **kwargs):
        self.seen.append((messages, tool_choice))
        return super()._generate(messages, stop, run_manager)


def call(name, args, id_="1", text=""):
    return AIMessage(text, tool_calls=[{"name": name, "args": args, "id": id_}])


def agent_with(replies, **kwargs):
    model = ScriptedModel(messages=iter(replies), seen=[])
    return build_agent(model, build_tools(Settings(tavily_api_key="")), **kwargs), model


def test_tool_loop_and_trace():
    agent, _ = agent_with(
        [
            call("lookup_dicom", {"query": "(0028,1051)"}, text="Checking the dictionary."),
            AIMessage("It is Window Width."),
        ]
    )
    steps = list(run(agent, "What is (0028,1051)?", "t"))
    assert [s.kind for s in steps] == ["plan", "call", "result", "answer"]
    assert "Window Width" in steps[2].text


def test_failed_tool_is_reported_to_the_model_and_loop_continues():
    agent, model = agent_with([call("calculate", {"expression": "1/0"}), AIMessage("Undefined.")])
    steps = list(run(agent, "1/0?", "t"))
    assert steps[1].failed and "Cannot calculate" in steps[1].text
    assert steps[-1].text == "Undefined."
    assert "Cannot calculate" in model.seen[-1][0][-1].text


def test_step_budget_forces_an_answer():
    looping = [call("calculate", {"expression": "1+1"}, str(i)) for i in range(2)]
    agent, model = agent_with([*looping, AIMessage("Best effort.")], max_model_calls=3)
    assert list(run(agent, "Loop", "t"))[-1].text == "Best effort."
    assert [choice for _, choice in model.seen] == [None, None, "none"]


def test_memory_is_kept_per_thread():
    agent, model = agent_with([AIMessage("Hi"), AIMessage("Again"), AIMessage("New")])
    for task, thread in [("first", "a"), ("second", "a"), ("third", "b")]:
        list(run(agent, task, thread))
    texts = [[m.text for m in messages[1:]] for messages, _ in model.seen]
    assert texts[1] == ["first", "Hi", "second"]
    assert texts[2] == ["third"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", 14), ("-2 ** 2", -4), ("sqrt(16) / 2", 2), ("1800*0.7*0.7*1.25/1000", 1.1025)],
)
def test_calculator(expression, expected):
    assert evaluate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "(1).__class__", "9**9**9", "open('x')", "'a'*9", "True", ""]
)
def test_calculator_rejects_everything_else(expression):
    with pytest.raises(ToolException):
        calculate.func(expression)


def test_dicom_lookup():
    assert "WindowCenter" in lookup_dicom.func("0028,1050")
    assert lookup_dicom.func("window width").startswith("(0028,1051)")
    assert lookup_dicom.func("no such thing") == "No matching DICOM attribute."
    assert lookup_dicom.func("") == "No matching DICOM attribute."


def test_web_search_needs_a_key():
    assert "search_web" not in {t.name for t in build_tools(Settings(tavily_api_key=""))}
    assert "search_web" in {t.name for t in build_tools(Settings(tavily_api_key="test"))}


def test_fetch_retries_then_succeeds(monkeypatch):
    replies = iter([httpx.Response(429), httpx.Response(503), httpx.Response(200, text="ok")])
    monkeypatch.setattr(tools.httpx, "request", lambda *a, **k: next(replies))
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    assert tools.fetch("GET", "https://example.org").text == "ok"


def test_pmid_is_validated():
    with pytest.raises(ToolException):
        read_abstract.func("1&db=other")
