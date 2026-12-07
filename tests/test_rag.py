import json
from types import SimpleNamespace

from src import rag


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def chat(self, messages, stream=False):
        self.messages.append(messages)
        return SimpleNamespace(content=json.dumps(self.responses.pop(0)))


def _hit(source, text, page=1):
    return 0.8, rag.Chunk(source=source, page=page, text=text)


def test_multiple_independent_facts_keep_passage_provenance(monkeypatch):
    hits = [_hit("Leave.md", "Staff receive 8 sick days."), _hit("Remote.md", "Office roles may work remotely 2 days each week.")]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([{"answer": "Staff receive 8 sick days [Leave.md]. Office roles may work remotely 2 days weekly [Remote.md].", "citations": ["Leave.md", "Remote.md"], "answer_days": None, "refused": False}])

    result = rag.DocAssistant(client).query("How much sick leave and remote work are available?")

    prompt = client.messages[0][1]["content"]
    assert "Source: Leave.md" in prompt and "Staff receive 8 sick days." in prompt
    assert "Source: Remote.md" in prompt and "2 days each week" in prompt
    assert "each factual sentence" in prompt
    assert result["citations"] == ["Leave.md", "Remote.md"]
    assert result["refused"] is False


def test_distinct_submission_and_payment_deadlines_remain_distinct(monkeypatch):
    hits = [_hit("Claims.md", "Claims must be submitted within 12 days."), _hit("Payments.md", "Approved claims are reimbursed within 7 working days.")]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([{"answer": "Submit claims within 12 days [Claims.md]; reimbursement follows within 7 working days [Payments.md].", "citations": ["Claims.md", "Payments.md"], "answer_days": None, "refused": False}])

    result = rag.DocAssistant(client).query("What are the claim submission and reimbursement deadlines?")

    prompt = client.messages[0][1]["content"]
    assert "submitted within 12 days" in prompt
    assert "reimbursed within 7 working days" in prompt
    assert "submission, approval, payment, and reimbursement" in prompt
    assert len(result["citations"]) == 2


def test_missing_evidence_refuses_without_calling_model(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [])
    client = FakeClient([])
    result = rag.DocAssistant(client).query("What is the unsupported policy fact?")
    assert result == rag.REFUSAL
    assert client.messages == []


def test_model_refusal_with_unrelated_retrieved_passage_is_preserved(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [_hit("General.md", "This document describes office opening hours.")])
    client = FakeClient([{"answer": rag.REFUSAL["answer"], "citations": [], "answer_days": None, "refused": True}])
    assert rag.DocAssistant(client).query("What is the unsupported payment deadline?") == rag.REFUSAL


def test_false_refusal_uses_only_matching_retrieved_sentence(monkeypatch):
    quote="Employees receive 8 days of paid sick leave per calendar year."
    monkeypatch.setattr(rag,"retrieve",lambda _q,k:[_hit("Leave.md",quote,3)])
    client=FakeClient([{"answer":rag.REFUSAL["answer"],"citations":[],"answer_days":None,"refused":True}])
    result=rag.DocAssistant(client).query("How many paid sick leave days are provided each year?")
    assert result["answer"]==f"{quote} [Leave.md, p. 3]"
    assert result["citations"]==["Leave.md"]
    assert result["evidence"]==[{"source":"Leave.md","page":3,"quote":quote}]


def test_multiple_sources_only_accepts_citations_from_retrieved_passages(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [_hit("A.md", "Fact A is supported."), _hit("B.md", "Fact B is supported.")])
    client = FakeClient([{"answer": "Fact A [A.md] and fact B [B.md].", "citations": ["A.md", "B.md", "NotRetrieved.md"], "answer_days": None, "refused": False}])
    result = rag.DocAssistant(client).query("Give me both facts.")
    assert result["citations"] == ["A.md", "B.md"]


def test_fact_level_answers_require_exact_source_page_quotes(monkeypatch):
    hits = [_hit("Leave.md", "Employees receive 8 days of paid sick leave.", 2),
            _hit("Remote.md", "Office roles may work from home up to 3 days a week.", 4)]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([
        {"fact_results": [{"requested_fact": "paid sick leave days", "supported": True, "answer": "Employees receive 8 paid sick leave days per year.", "evidence": [{"source": "Leave.md", "page": 2, "quote": "Employees receive 8 days of paid sick leave."}]}]},
        {"fact_results": [{"requested_fact": "office role remote work days", "supported": True, "answer": "Office roles may work remotely up to 3 days weekly.", "evidence": [{"source": "Remote.md", "page": 4, "quote": "Office roles may work from home up to 3 days a week."}]}]},
    ])

    result = rag.DocAssistant(client).query("How many paid sick leave days are provided each year, and how many days per week may office roles work from home?")

    assert result["refused"] is False
    assert result["citations"] == ["Leave.md", "Remote.md"]
    assert [(e["source"], e["page"]) for e in result["evidence"]] == [("Leave.md", 2), ("Remote.md", 4)]
    assert "8 paid sick leave days" in result["answer"] and "3 days weekly" in result["answer"]


def test_one_supported_and_one_unsupported_fact_answers_supported_part(monkeypatch):
    hits = [_hit("Leave.md", "Employees receive 8 days of paid sick leave.", 1)]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([
        {"fact_results": [{"requested_fact": "sick leave days", "supported": True, "answer": "Employees receive 8 days of paid sick leave.", "evidence": [{"source": "Leave.md", "page": 1, "quote": "Employees receive 8 days of paid sick leave."}]}]},
        {"fact_results": [{"requested_fact": "remote work allowance", "supported": False, "answer": "", "evidence": []}]},
    ])

    result = rag.DocAssistant(client).query("What is the sick leave allowance, and what is the remote work allowance?")
    assert result["refused"] is False
    assert result["citations"] == ["Leave.md"]
    assert "8 days" in result["answer"]
    assert "remote work allowance" in result["answer"]
    assert result["unsupported_parts"] == ["what is the remote work allowance"]


def test_two_unsupported_facts_refuse_without_adding_citations(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [_hit("General.md", "Office opening hours are 9 to 5.")])
    client = FakeClient([{"fact_results": [
        {"requested_fact": "moon base leave", "supported": False, "answer": "", "evidence": []},
        {"requested_fact": "submarine allowance", "supported": False, "answer": "", "evidence": []},
    ]}])

    assert rag.DocAssistant(client).query("What are the moon base leave and submarine allowances?") == rag.REFUSAL


def test_fact_quote_with_wrong_page_is_not_accepted(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [_hit("Policy.md", "The limit is 4 days.", 3)])
    client = FakeClient([{"fact_results": [{"requested_fact": "limit", "supported": True,
        "answer": "The limit is 4 days.", "evidence": [{"source": "Policy.md", "page": 2, "quote": "The limit is 4 days."}]}]}])
    result = rag.DocAssistant(client).query("What is the limit?")
    assert result["refused"] is False
    assert result["citations"] == ["Policy.md"]
    assert result["evidence"] == [{"source": "Policy.md", "page": 3, "quote": "The limit is 4 days."}]


def test_explicitly_independent_question_clauses_are_checked_separately(monkeypatch):
    hits = [_hit("Leave.md", "Employees receive 8 days of paid sick leave.", 1),
            _hit("Remote.md", "Office roles may work from home up to 3 days a week.", 2)]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([
        {"fact_results": [{"requested_fact": "sick leave days", "supported": True,
            "answer": "Employees receive 8 paid sick leave days.", "evidence": [{"source": "Leave.md", "page": 1,
                "quote": "Employees receive 8 days of paid sick leave."}]}]},
        {"fact_results": [{"requested_fact": "office role remote work days", "supported": True,
            "answer": "Office roles may work remotely up to 3 days a week.", "evidence": [{"source": "Remote.md", "page": 2,
                "quote": "Office roles may work from home up to 3 days a week."}]}]},
    ])

    result = rag.DocAssistant(client).query(
        "How many paid sick leave days are provided each year, and how many days per week may office roles work from home?")

    assert len(client.messages) == 2
    assert result["citations"] == ["Leave.md", "Remote.md"]
    assert "8 paid sick leave days" in result["answer"]
    assert "3 days a week" in result["answer"]
