"""End-to-end reliability tests: real HTTP API and pipeline, scripted LLM output."""

import json
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

import app.core.llm_provider as llm_provider
from app.core.config import settings
from app.core.database import get_session
from app.core.llm_provider import LLMResponse, create_llm_provider
from app.core.numeric import find_unsupported_numbers
from app.main import app

HEADERS = {"Authorization": f"Bearer {settings.api_token}"}
EXPENSE = (
    "Expense claims require itemized receipts. Claims over 20000 require department head "
    "approval. Claims over 50000 require CFO approval."
)
QUESTION = "When is department head approval required?"
GOOD_QUOTE = "Claims over 20000 require department head approval"


class ScriptedProvider:
    """Returns a fixed answer; claims cite the first chunk in the prompt unless told otherwise."""

    def __init__(self):
        self.payload = None
        self.calls = 0

    def reply(self, answer, *claims, **extra):
        self.payload = {"answer": answer, "claims": list(claims), "refusal": None,
                        "confidence": 0.95, **extra}

    async def generate(self, messages, budget=None, **kwargs):
        self.calls += 1
        chunk_id = messages[-1].content.split("(ID: ")[1].split(")")[0]
        content = json.dumps(self.payload).replace("$CID", chunk_id)
        return LLMResponse(content=content, model="scripted", provider="scripted")


def claim(text, quote, confidence=0.95, **extra):
    return {"claim_text": text, "is_valid": True, "confidence": confidence,
            "quoted_span": quote, "chunk_id": "$CID", **extra}


@pytest.fixture
def llm(monkeypatch):
    provider = ScriptedProvider()
    monkeypatch.setattr(llm_provider, "_default_provider", provider)
    return provider


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(engine)

    def session():
        with Session(engine) as s:
            yield s

    app.dependency_overrides[get_session] = session
    # No context manager: lifespan would create the default on-disk database.
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def ingest(client, policy_id, text, **meta):
    r = client.post("/api/v1/ingest", headers=HEADERS,
                    json={"policy_id": policy_id, "text": text, **meta})
    assert r.status_code == 200, r.text
    return r.json()


def ask(client, question=QUESTION, **extra):
    r = client.post("/api/v1/retrieval/query", headers=HEADERS,
                    json={"query": question, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def category(body):
    return (body["refusal"] or {}).get("refusal_category")


# --- Citations and the refusal gate -----------------------------------------

def test_verified_answer_is_returned(client, llm):
    ingest(client, "expense", EXPENSE)
    llm.reply(GOOD_QUOTE + ".", claim(GOOD_QUOTE, GOOD_QUOTE))
    body = ask(client)
    assert body["answer"] == GOOD_QUOTE + "."
    assert body["confidence"] >= settings.confidence_threshold
    assert body["trace_record"]["claims"][0]["is_valid"] is True
    assert {n["status"] for n in body["trace_record"]["numeric_validations"]} == {"supported"}


@pytest.mark.parametrize("claims", [
    [],
    [claim("Board approval over 20000", "Claims over 20000 require board approval")],
    [claim("Head approval", "e")],
    [claim("Head approval", "department")],
    # Verbatim for the first 60+ characters, then altered.
    [claim("Nobody approves", GOOD_QUOTE + ". Claims over 50000 require nobody at all")],
    [claim("Head approval", 12345)],
])
def test_unsupported_answer_is_refused(client, llm, claims):
    ingest(client, "expense", EXPENSE)
    llm.reply("Department head approval is required.", *claims)
    body = ask(client)
    assert body["answer"] is None
    assert category(body) == "low_confidence_generation"
    trace = body["trace_record"]
    assert trace["outcome"] == "refused_low_confidence_generation"
    assert trace["provider"] == "scripted"
    if claims:
        assert trace["failures"]
        assert not any(c["is_valid"] for c in trace["claims"])


def test_low_confidence_after_generation_is_a_refusal_not_a_500(client, llm):
    ingest(client, "tux", "Tuxedo rental refresh for magicians.", authority_level="departmental")
    llm.reply("bad", claim("bad", "no such quote here"))
    body = ask(client, "tuxedo rental magicians and kangaroo zebra giraffe")
    assert llm.calls == 1
    assert category(body) == "low_confidence_generation"


def test_confidence_never_exceeds_weakest_claim(client, llm):
    ingest(client, "expense", EXPENSE)
    llm.reply("Receipts and approval.", claim(GOOD_QUOTE, GOOD_QUOTE),
              claim("Receipts are required", "require itemized receipts", confidence=0.6))
    assert ask(client)["confidence"] == pytest.approx(0.6)


def test_only_the_failing_claim_is_dropped(client, llm):
    ingest(client, "expense", EXPENSE)
    llm.reply("Head approval over 20000. Interns are exempt.", claim(GOOD_QUOTE, GOOD_QUOTE),
              claim("Interns are exempt", "Interns are exempt from approval"))
    body = ask(client)
    assert GOOD_QUOTE in body["answer"]
    assert "Interns" not in body["answer"]
    assert "withheld" in body["answer"]
    assert [c["is_valid"] for c in body["trace_record"]["claims"]] == [True, False]


@pytest.mark.parametrize("quote", [
    "claims  over 20000\nrequire DEPARTMENT head approval", "“" + GOOD_QUOTE + "...”",
])
def test_quote_normalization(client, llm, quote):
    ingest(client, "expense", EXPENSE)
    llm.reply(GOOD_QUOTE, claim(GOOD_QUOTE, quote))
    assert ask(client)["answer"] == GOOD_QUOTE


# --- Numeric drift ----------------------------------------------------------

def test_numeric_drift_in_claim_is_refused(client, llm):
    ingest(client, "expense", EXPENSE)
    drift = "Claims over 70000 require department head approval"
    llm.reply(drift, claim(drift, GOOD_QUOTE))
    body = ask(client)
    assert category(body) == "low_confidence_generation"
    assert any(n["value"] == "70000" and n["status"] == "unsupported"
               for n in body["trace_record"]["numeric_validations"])


def test_numeric_drift_in_prose_falls_back_to_verified_claims(client, llm):
    ingest(client, "expense", EXPENSE)
    llm.reply(GOOD_QUOTE, claim(GOOD_QUOTE, GOOD_QUOTE))
    clean = ask(client)["confidence"]
    llm.reply("Needed over 70000.", claim(GOOD_QUOTE, GOOD_QUOTE))
    body = ask(client)
    assert "70000" not in body["answer"]
    assert "20000" in body["answer"]
    assert body["confidence"] < clean


@pytest.mark.parametrize("text,source,unsupported", [
    ("₹20,000", "over 20000", []),
    ("₹1.5 lakh", "₹1,50,000", []),
    ("2 lakh", "2 clients", ["2 lakh"]),
    ("5%", "5 years", ["5%"]),
    ("2.5 per cent", "2.5%", []),
    ("1 year", "a period of one year", []),
    ("2026-10-23", "October 23, 2026", []),
    ("1. Receipts\n2. Approval", "receipts and approval", []),
    ("within 45 days", "within 30 days", ["45"]),
])
def test_number_matching(text, source, unsupported):
    assert find_unsupported_numbers(text, source) == unsupported


def test_number_from_the_question_is_allowed_but_recorded(client, llm):
    ingest(client, "expense", EXPENSE)
    llm.reply("Yes: 35000 is over 20000.", claim(GOOD_QUOTE, GOOD_QUOTE))
    body = ask(client, "Is department head approval required for claims of 35000?")
    assert "35000" in body["answer"]
    assert any(n["value"] == "35000" and n["status"] == "from_question"
               for n in body["trace_record"]["numeric_validations"])


# --- Conflicts --------------------------------------------------------------

@pytest.mark.parametrize("a,b", [
    ("Hotel stays are capped at 5000 per night.", "Hotel stays are capped at 9000 per night."),
    ("Personal hotel stays are reimbursable.", "Personal hotel stays are not reimbursable."),
])
def test_conflict_between_different_policies(client, llm, a, b):
    ingest(client, "travel_a", a)
    ingest(client, "travel_b", b)
    body = ask(client, "What is the rule for personal hotel stays per night?")
    assert category(body) == "conflicting_evidence"
    assert llm.calls == 0


def test_versions_conflict_when_one_matches_the_question_slightly_less(client, llm):
    ingest(client, "cap", "Maximum reimbursement per fiscal year is 50000 for all employee "
           "categories.", version="1")
    ingest(client, "cap", "Maximum reimbursement per fiscal year is 75000 for managerial "
           "employees.", version="2")
    body = ask(client, "What is the maximum reimbursement limit for employees?")
    assert category(body) == "conflicting_evidence"


def test_undeclared_third_version_conflicts(client, llm):
    ingest(client, "phone", "Phone allowance is 10 dollars.", version="1")
    ingest(client, "phone", "Phone allowance is 20 dollars.", version="2", supersedes="phone")
    ingest(client, "phone", "Phone allowance is 30 dollars.", version="3")
    assert category(ask(client, "What is the phone allowance?")) == "conflicting_evidence"


def test_agreeing_and_unrelated_policies_do_not_conflict(client, llm):
    ingest(client, "travel_a", "Hotel stays are capped at 5000 per night.")
    ingest(client, "travel_b", "Note: hotel stays are capped at 5,000 per night.")
    ingest(client, "meals", "Hotel meals are reimbursed up to 800 per day.")
    llm.reply("5000 per night", claim("5000 per night", "capped at 5000 per night"))
    assert ask(client, "What are hotel stays capped at per night?")["answer"]


def test_inapplicable_version_does_not_conflict(client, llm):
    ingest(client, "gym", "Gym membership subsidy is 100.", version="1")
    ingest(client, "gym", "Gym membership subsidy is 200 in north.", version="2",
           jurisdiction="north")
    llm.reply("100", claim("Subsidy is 100", "membership subsidy is 100"))
    assert ask(client, "What is the gym membership subsidy?")["answer"] == "100"


# --- Supersession -----------------------------------------------------------

PHONE_Q = "What is the phone allowance?"


def phone(llm, amount):
    llm.reply(f"{amount}", claim(f"Allowance is {amount}", f"Phone allowance is {amount} dollars"))


def test_draft_does_not_retire_live_policy_until_promoted(client, llm):
    ingest(client, "phone", "Phone allowance is 20 dollars.", version="1")
    draft = dict(policy_id="phone", text="Phone allowance is 99 dollars.", version="2",
                 supersedes="phone")
    assert ingest(client, **draft, status="draft")["superseded"] == []
    phone(llm, 20)
    assert ask(client, PHONE_Q)["answer"] == "20"

    assert ingest(client, **draft, status="active")["superseded"] == ["phone"]
    phone(llm, 99)
    assert ask(client, PHONE_Q)["answer"] == "99"


def test_future_version_takes_over_on_its_effective_date(client, llm, monkeypatch):
    start = date.today() + timedelta(days=10)
    ingest(client, "phone", "Phone allowance is 20 dollars.", version="1")
    ingest(client, "phone", "Phone allowance is 30 dollars.", version="2", supersedes="phone",
           effective_from=start.isoformat())
    phone(llm, 20)
    assert ask(client, PHONE_Q)["answer"] == "20"

    class Later(date):
        @classmethod
        def today(cls):
            return start

    monkeypatch.setattr("app.core.retrieval.date", Later)
    phone(llm, 30)
    assert ask(client, PHONE_Q)["answer"] == "30"


def test_supersede_other_policy_with_same_version(client, llm):
    ingest(client, "tax", "Tax forms are due 1 May.")
    assert ingest(client, "tax2", "Tax forms are due 9 June.",
                  supersedes="tax")["superseded"] == ["tax"]


# --- Applicability on /query ------------------------------------------------

LEAVE_Q = "What is the maternity leave entitlement?"


def test_query_honours_jurisdiction_and_department(client, llm):
    ingest(client, "leave", "Maternity leave entitlement is 26 weeks.", jurisdiction="south",
           department="sales")
    llm.reply("26 weeks", claim("26 weeks", "entitlement is 26 weeks"))
    assert category(ask(client, LEAVE_Q)) == "inapplicable_evidence"
    assert ask(client, LEAVE_Q, jurisdiction="south")["answer"] == "26 weeks"
    assert ask(client, LEAVE_Q, jurisdiction="south", department="sales")["answer"] == "26 weeks"
    refused = ask(client, LEAVE_Q, jurisdiction="south", department="hr")
    assert category(refused) == "inapplicable_evidence"
    body = ask(client, LEAVE_Q[:-1] + " in the South?")
    assert body["answer"] == "26 weeks"
    assert body["trace_record"]["confidence_inputs"]["applicability_context"] == {
        "jurisdiction": {"value": "south", "source": "question"},
        "department": {"value": "all", "source": "default"},
    }


def test_question_naming_a_jurisdiction_excludes_headquarters_policy(client, llm):
    ingest(client, "visa", "Visa sponsorship covers 3 years.")
    ingest(client, "leave", "Maternity leave is 26 weeks.", jurisdiction="south")
    body = ask(client, "What visa sponsorship covers employees in the south?")
    assert category(body) == "inapplicable_evidence"
    assert body["trace_record"]["confidence_inputs"]["applicability_context"]["jurisdiction"] == {
        "value": "south", "source": "question"}


def test_invalid_authority_level_is_rejected(client, llm):
    r = client.post("/api/v1/retrieval/query", headers=HEADERS,
                    json={"query": LEAVE_Q, "authority_level": "bogus"})
    assert r.status_code == 422


def test_mock_provider_answers_with_a_verified_quote(client, monkeypatch):
    monkeypatch.setattr(llm_provider, "_default_provider", create_llm_provider("mock"))
    ingest(client, "expense", EXPENSE)
    body = ask(client)
    assert body["answer"]
    assert body["trace_record"]["claims"][0]["is_valid"] is True
