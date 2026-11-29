from src.answer import generate_answer

RESULTS = [
    (
        {
            "chunk_id": "SSSMS-p2-1",
            "sector": "SSSMS",
            "updated": "2026-05",
            "page": 2,
            "section": "Alternance",
            "text": "Texte de test",
        },
        0.03,
    )
]


class FakeProvider:
    """Renvoie toujours la même réponse, quelle que soit la demande."""

    def __init__(self, content):
        self.content = content
        self.calls = 0

    def call_llm(self, messages, tools=None):
        self.calls += 1
        return {"role": "assistant", "content": self.content}


def test_invented_citation_leads_to_abstention():
    provider = FakeProvider(
        '{"answer": "75 % [HP-p2-t1]", "citations": ["HP-p2-t1"], "abstained": false}'
    )
    answer = generate_answer(provider, "Question de test", RESULTS)
    assert answer.abstained is True
    assert answer.citations == []
    assert provider.calls == 2


def test_invalid_json_leads_to_abstention():
    provider = FakeProvider("Ceci n'est pas du JSON")
    answer = generate_answer(provider, "Question de test", RESULTS)
    assert answer.abstained is True
    assert provider.calls == 2


def test_inconsistent_abstention_leads_to_fallback():
    provider = FakeProvider(
        '{"answer": "Je ne sais pas", "citations": ["SSSMS-p2-1"], "abstained": true}'
    )
    answer = generate_answer(provider, "Question de test", RESULTS)
    assert answer.abstained is True
    assert answer.citations == []
    assert provider.calls == 2
