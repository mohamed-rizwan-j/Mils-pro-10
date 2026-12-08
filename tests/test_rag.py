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


def test_numeric_question_expands_retrieval_when_initial_evidence_has_no_amount(monkeypatch):
    generic = _hit("Travel_Policy.pdf", "Per diem\nA daily allowance covers meals and incidental costs while travelling.")
    amount_quote = "In India the per diem is Rs.\n2,250 per day."
    amount = _hit("Travel_Policy.pdf", amount_quote)
    calls = []

    def retrieve(question, k):
        calls.append(k)
        return [generic] if k <= 6 else [generic, amount]

    monkeypatch.setattr(rag, "retrieve", retrieve)
    client = FakeClient([{"fact_results": [{
        "requested_fact": "daily per diem for travel",
        "supported": True,
        "answer": "A daily allowance covers meals and incidental costs while travelling.",
        "evidence": [{"source": "Travel_Policy.pdf", "page": 1,
                      "quote": "Per diem\nA daily allowance covers meals and incidental costs while travelling."}],
    }]}])

    result = rag.DocAssistant(client).query("What is the daily per diem for travel within India?")

    assert calls == [6, 12]
    assert result["refused"] is False
    assert "2,250" in result["answer"]
    assert result["citations"] == ["Travel_Policy.pdf"]
    assert result["evidence"] == [{"source": "Travel_Policy.pdf", "page": 1, "quote": amount_quote}]


def test_numeric_answer_requires_number_in_relevant_cited_evidence(monkeypatch):
    quote = "In India the per diem is Rs.\n2,250 per day."
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [_hit("Travel_Policy.pdf", quote, 1)])
    client = FakeClient([{"fact_results": [{
        "requested_fact": "daily per diem for travel within India",
        "supported": True,
        "answer": "The domestic per diem is Rs. 2,250 per day.",
        "evidence": [{"source": "Travel_Policy.pdf", "page": 1, "quote": quote}],
    }]}])

    result = rag.DocAssistant(client).query("What is the daily per diem for travel within India?")

    assert result["refused"] is False
    assert "2,250" in result["answer"]
    assert result["evidence"][0]["quote"] == quote
    assert result["citations"] == ["Travel_Policy.pdf"]


def test_numeric_question_says_unverified_when_expanded_evidence_has_no_amount(monkeypatch):
    generic = _hit("Travel_Policy.pdf", "Per diem\nA daily allowance covers meals and incidental costs while travelling.")
    calls = []
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: calls.append(k) or [generic])
    client = FakeClient([{"fact_results": [{
        "requested_fact": "daily per diem for travel",
        "supported": True,
        "answer": "A daily allowance covers meals and incidental costs while travelling.",
        "evidence": [{"source": "Travel_Policy.pdf", "page": 1,
                      "quote": "Per diem\nA daily allowance covers meals and incidental costs while travelling."}],
    }]}])

    result = rag.DocAssistant(client).query("What is the daily per diem for travel within India?")

    assert calls == [6, 12]
    assert result["refused"] is True
    assert result["citations"] == []
    assert "could not be verified" in result["answer"]


def test_entitlement_rejects_unrelated_leave_deadline_and_extracts_supported_amount(monkeypatch):
    leave = _hit("Leave_Policy.pdf", "Every permanent employee is entitled to 20 working days of paid annual leave in each calendar year.")
    deadline = _hit("Leave_Policy.pdf", "Carried-forward days must be used by 31 March, after which they lapse.")
    hits = [deadline, leave]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([{"fact_results": [{"requested_fact": "annual leave entitlement", "supported": True,
        "answer": "Annual leave must be used by 31 March.", "evidence": [{"source": "Leave_Policy.pdf", "page": 1,
        "quote": "Carried-forward days must be used by 31 March, after which they lapse."}]}]}])
    result = rag.DocAssistant(client).query("What is the annual leave entitlement?")
    assert "20 working days" in result["answer"]
    assert "31 March" not in result["answer"]
    assert result["evidence"][0]["quote"] == leave[1].text


def test_travel_claim_workflow_preserves_retrieved_amounts_and_distinct_rules(monkeypatch):
    quote = ("Step 1: open the Expenses page and create a new claim. "
             "Step 2: attach a scanned receipt for every item above Rs. 500. "
             "Step 3: submit the claim to your reporting manager. "
             "Step 4: Finance pays the approved claim within 10 working days. "
             "Claims must be submitted within 21 days of the expense or return from the trip.")
    hit = _hit("Expenses_Policy.pdf", quote, 2)
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: [hit])
    client = FakeClient([])
    result = rag.DocAssistant(client).query("How do I claim travel expenses?")
    assert "Rs. 500" in result["answer"]
    assert "10 working days" in result["answer"]
    assert "21 days" in result["answer"]
    assert result["citations"] == ["Expenses_Policy.pdf"]
    assert result["evidence"] and client.messages == []


def test_maternity_amount_is_recovered_from_retrieved_passage(monkeypatch):
    quote = "Maternity leave is 26 weeks, as the Maternity Benefit Act provides."
    hit = _hit("Leave_Policy.pdf", quote, 1)
    calls = []
    monkeypatch.setattr(rag, "retrieve", lambda q, k: calls.append(k) or [hit])
    client = FakeClient([{"fact_results": []}])
    result = rag.DocAssistant(client).query("How long is maternity leave under the leave policy?")
    assert "26 weeks" in result["answer"]
    assert result["citations"] == ["Leave_Policy.pdf"]
    assert calls == [6, 12]


def test_submission_deadline_cannot_be_satisfied_by_payment_timeframe(monkeypatch):
    payment = _hit("Expenses_Policy.pdf", "Finance checks the approved claim and pays it within 10 working days.")
    submission = _hit("Expenses_Policy.pdf", "Claims must be submitted within 21 days of the expense or trip return.")
    hits = [payment, submission]
    monkeypatch.setattr(rag, "retrieve", lambda _q, k: hits)
    client = FakeClient([{"fact_results": [{"requested_fact": "claim submission deadline", "supported": True,
        "answer": "The claim is paid within 10 working days.", "evidence": [{"source": "Expenses_Policy.pdf", "page": 1,
        "quote": payment[1].text}]}]}])
    result = rag.DocAssistant(client).query("Within how many days must an employee submit an expense claim?")
    assert "21 days" in result["answer"]
    assert "10 working days" not in result["answer"]


def test_password_change_fact_is_retrieved_independently(monkeypatch):
    wholesale = _hit("Customer_Credit_Policy.pdf", "Wholesale customers pay within 45 days of the invoice.")
    password = _hit("IT_Security_Policy.pdf", "Passwords must be at least 12 characters and are changed every 90 days.")
    calls = []
    def retrieve(question, k):
        calls.append(question)
        return [wholesale] if "wholesale" in question.casefold() else [password]
    monkeypatch.setattr(rag, "retrieve", retrieve)
    client = FakeClient([{"fact_results": []}, {"fact_results": []}])
    result = rag.DocAssistant(client).query(
        "How many days do wholesale customers have to pay, and how often must employees change their passwords?")
    assert len(calls) == 3  # the first fact needs expanded retrieval; the second is already in its top passage
    assert "45 days" in result["answer"] and "90 days" in result["answer"]
    assert result["citations"] == ["Customer_Credit_Policy.pdf", "IT_Security_Policy.pdf"]


def test_three_clause_question_is_split_and_cited_per_fact(monkeypatch):
    remote = _hit("Remote_Work_Policy.md", "Employees in office roles may work from home up to 3 days a week.")
    gift = _hit("Code_of_Conduct.md", "Employees may accept gifts worth up to Rs. 2,000 from a customer or supplier.")
    supplier = _hit("Supplier_FAQ.md", "Suppliers are paid within 30 days of the goods passing quality inspection.")
    calls = []
    def retrieve(question, k):
        calls.append(question)
        folded = question.casefold()
        if "work-from-home" in folded: return [remote]
        if "gift" in folded: return [gift]
        return [supplier]
    monkeypatch.setattr(rag, "retrieve", retrieve)
    client = FakeClient([{"fact_results": []}, {"fact_results": []}, {"fact_results": []}])
    result = rag.DocAssistant(client).query(
        "For an office-role employee, what is the weekly work-from-home limit, what customer or supplier gift value may an employee accept, and how soon are suppliers paid after quality inspection?")
    assert len(calls) == 5  # each numbered amount query gets bounded expanded retrieval
    assert "3 days a week" in result["answer"]
    assert "2,000" in result["answer"]
    assert "30 days" in result["answer"]
    assert result["citations"] == ["Remote_Work_Policy.md", "Code_of_Conduct.md", "Supplier_FAQ.md"]
    assert len(result["evidence"]) == 3
