"""The quality check must be able to send an answer back, and must stop after three passes.

Runs without an API key: the model, the tools and the retriever are replaced with fakes.
"""
import sys
import types

import pytest


def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


class _Unused:
    def __init__(self, *args, **kwargs):
        raise AssertionError("tests must not build the real thing")


_stub("langchain_google_genai", ChatGoogleGenerativeAI=_Unused)
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("app.core.custom_retriever", HybridRetriever=_Unused, RetrieverConfig=_Unused)
_stub(
    "app.core.custom_tools",
    DocumentSummarizerTool=_Unused,
    BasicLegalQueryTool=_Unused,
    LegalEntityExtractorTool=_Unused,
)

from app.core.advanced_agent import MAX_ITERATIONS, AdvancedLegalAgent  # noqa: E402

GOOD = "Section 498A of the IPC was considered in Arnesh Kumar v. State of Bihar. " + "Reasoning. " * 50
VAGUE = "This is a legal case before a court about a provision of a section. " * 20
NOT_ENOUGH = "The retrieved judgments do not contain sufficient information to answer this."


class FakeModel:
    """Returns the given final answers one after another and remembers the prompts."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def invoke(self, prompt):
        text = str(prompt)
        self.prompts.append(text)
        if "comprehensive legal analysis" in text:
            content = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        else:
            content = "analysis"
        return types.SimpleNamespace(content=content)


def make_agent(answers, basic_answer="Basic answer."):
    agent = object.__new__(AdvancedLegalAgent)
    agent.llm = FakeModel(answers)
    agent.contexts = []

    def basic(query, context=""):
        agent.contexts.append(context)
        return basic_answer

    agent.basic_query_tool = types.SimpleNamespace(_run=basic)
    agent.analyze_query = lambda state: state
    agent.extract_legal_entities = lambda state: {**state, "extracted_entities": "{}"}
    agent.workflow = agent._build_workflow()
    return agent


def check(final_analysis, basic_answer=""):
    agent = object.__new__(AdvancedLegalAgent)
    return agent.quality_check(
        {"final_analysis": final_analysis, "basic_answer": basic_answer, "iteration_count": 0}
    )


@pytest.mark.parametrize("answer", ["", "   ", "Too short.", VAGUE])
def test_weak_answers_are_sent_back(answer):
    state = check(answer)
    assert state["needs_more_analysis"] is True
    assert state["review_notes"]
    assert object.__new__(AdvancedLegalAgent).should_continue(state) == "continue"


def test_good_answer_passes_first_time():
    result = make_agent([GOOD]).research("Is arrest automatic under Section 498A?")
    assert result["iterations"] == 1
    assert result["confidence_score"] == 1.0


def test_weak_answer_is_retried_with_the_reason():
    agent = make_agent([VAGUE, GOOD])
    result = agent.research("Is arrest automatic under Section 498A?")
    assert result["iterations"] == 2
    assert result["final_analysis"] == GOOD
    assert "names no section, article or case" in agent.contexts[1]


def test_stops_after_three_passes():
    result = make_agent([VAGUE]).research("anything")
    assert result["iterations"] == MAX_ITERATIONS == 3


def test_not_enough_context_is_passed_on_and_not_filled_in():
    agent = make_agent([GOOD], basic_answer=NOT_ENOUGH)
    result = agent.research("a question the judgments do not cover")
    assert result["final_analysis"] == NOT_ENOUGH
    assert result["iterations"] == 1
    assert agent.llm.prompts == []
