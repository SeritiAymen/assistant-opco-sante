import json
from copy import deepcopy

from src.agent import run_agent
from src.calculator import get_reimbursement

PASSAGE = "--- PASSAGE SSSMS-p6-1 ---\nplafond pour 1 nuit à Paris : 170 €\n--- FIN DU PASSAGE ---"


def fake_search(query):
    return PASSAGE


REGISTRY = {
    "search_regulations": fake_search,
    "get_reimbursement": get_reimbursement,
}


class ScriptedProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.received_messages = []

    def call_llm(self, messages, tools=None):
        self.received_messages.append(deepcopy(messages))
        return self.responses.pop(0)


def tool_request(name, arguments, call_id="call_1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def final_answer(answer, citations, abstained=False):
    content = json.dumps(
        {"answer": answer, "citations": citations, "abstained": abstained}
    )
    return {"role": "assistant", "content": content}


def test_search_then_calculation_then_answer():
    provider = ScriptedProvider(
        [
            tool_request("search_regulations", {"query": "plafond nuit Paris"}),
            tool_request(
                "get_reimbursement",
                {"number_nights": 3, "number_meals": 6, "city": "Paris"},
            ),
            final_answer("Total : 642 € [SSSMS-p6-1]", ["SSSMS-p6-1"]),
        ]
    )

    answer = run_agent(provider, "3 nuits à Paris et 6 repas ?", REGISTRY, tools=[])

    assert answer.abstained is False
    assert answer.citations == ["SSSMS-p6-1"]
    assert len(provider.received_messages) == 3
    assert provider.received_messages[2][-1]["content"] == "642"


def test_citation_not_read_is_refused_then_corrected():
    provider = ScriptedProvider(
        [
            tool_request("search_regulations", {"query": "plafond nuit Paris"}),
            final_answer("170 € [HP-p6-1]", ["HP-p6-1"]),
            final_answer("170 € [SSSMS-p6-1]", ["SSSMS-p6-1"]),
        ]
    )

    answer = run_agent(provider, "Plafond d'une nuit à Paris ?", REGISTRY, tools=[])

    assert answer.citations == ["SSSMS-p6-1"]
    assert len(provider.received_messages) == 3


def test_answer_without_source_leads_to_fallback():
    provider = ScriptedProvider(
        [
            tool_request("search_regulations", {"query": "plafond nuit Paris"}),
            final_answer("170 €", []),
            final_answer("170 €", []),
        ]
    )

    answer = run_agent(
        provider, "Plafond d'une nuit à Paris ?", REGISTRY, tools=[], max_steps=3
    )

    assert answer.abstained is True
    assert answer.citations == []


def test_unknown_tool_becomes_an_observation():
    provider = ScriptedProvider(
        [
            tool_request("get_weather", {"city": "Paris"}),
            final_answer(
                "Je ne trouve pas cette information dans les documents consultés.",
                [],
                abstained=True,
            ),
        ]
    )

    answer = run_agent(provider, "Météo à Paris ?", REGISTRY, tools=[])

    tool_message = provider.received_messages[1][-1]
    assert tool_message["role"] == "tool"
    assert "Unknown tool" in tool_message["content"]
    assert answer.abstained is True


def test_max_steps_reached_leads_to_fallback():
    provider = ScriptedProvider(
        [
            tool_request("search_regulations", {"query": "boucle"}, call_id=f"call_{i}")
            for i in range(3)
        ]
    )

    answer = run_agent(provider, "Question sans fin", REGISTRY, tools=[], max_steps=3)

    assert answer.abstained is True
    assert len(provider.received_messages) == 3
