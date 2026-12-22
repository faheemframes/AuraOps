"""Regression tests for bugs found in the December 2026 review."""
from __future__ import annotations

import logging

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.agent import tools
from app.agent.agent import AGENT_SYSTEM_PROMPT
from app.core.settings import settings
from app.main import app
from app.rag import vector_store
from evals.evaluate_agent import BENCHMARK_CASES, route_is_correct
from ml.train import add_features, split_by_time


def test_rag_works_when_openai_embeddings_fail(monkeypatch):
    """A bad key must not leave the store expecting a different vector size."""
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "bad-key")

    def broken(_text):
        raise RuntimeError("401")

    monkeypatch.setattr(vector_store, "_openai_embed", broken)
    store = vector_store.QdrantRAGStore(location=":memory:", collection_name="fallback")
    assert store.similarity_search("Where can I park?", k=1)[0]["topic"] == "parking"


def test_rag_uses_the_vector_size_the_provider_returns(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "any-key")
    monkeypatch.setattr(vector_store, "_openai_embed", lambda text: [1.0, float(len(text)), 0.5])
    store = vector_store.QdrantRAGStore(location=":memory:", collection_name="small")
    assert store.vector_size == 3
    assert store.similarity_search("hours", k=1)


def _raw_rows():
    return pd.DataFrame({
        "PatientId": [1, 1, 1],
        "ScheduledDay": ["2016-05-01T08:00:00Z", "2016-05-02T08:00:00Z", "2016-05-20T08:00:00Z"],
        "AppointmentDay": ["2016-05-10T00:00:00Z", "2016-05-12T00:00:00Z", "2016-05-25T00:00:00Z"],
        "Age": [30, 30, 30],
        "No-show": ["Yes", "Yes", "No"],
    })


def test_past_no_shows_only_counts_outcomes_known_when_booking():
    df = add_features(_raw_rows())
    assert df.sort_values("scheduledday")["past_no_shows"].tolist() == [0, 0, 2]


def test_training_features_do_not_include_an_invented_hour():
    assert "appointment_hour" not in add_features(_raw_rows()).columns


def test_time_split_never_trains_on_later_appointments():
    train, test = split_by_time(add_features(_raw_rows()), test_fraction=0.34)
    assert train["appointmentday"].max() < test["appointmentday"].min()


def test_calendar_failure_does_not_invent_slots(monkeypatch):
    monkeypatch.setattr(tools.gcal_client, "is_configured", lambda: True)

    def broken(**_kwargs):
        raise RuntimeError("calendar down")

    monkeypatch.setattr(tools.gcal_client, "get_free_slots", broken)
    result = tools.calendar_list_slots.invoke({"service": "haircut", "date_pref": "2027-01-05"})
    assert "error" in result[0] and "start_time" not in result[0]


def test_customer_contact_details_are_not_logged(caplog):
    with caplog.at_level(logging.INFO):
        tools.db_create_customer.invoke({"name": "Asha Test", "phone": "555-0101", "email": "asha@example.com"})
    assert "555-0101" not in caplog.text and "asha@example.com" not in caplog.text


def test_admin_is_closed_when_no_key_is_configured(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_API_KEY", "")
    assert TestClient(app).get("/admin/stats", headers={"X-Admin-API-Key": "x"}).status_code == 503


def test_agent_prompt_carries_todays_date():
    assert "{today}" in AGENT_SYSTEM_PROMPT


@pytest.mark.parametrize("expected,called,ok", [
    ("faq_lookup", ["faq_lookup"], True),
    ("faq_lookup", [], False),
    (None, [], True),
    (None, ["faq_lookup"], False),
])
def test_routing_check(expected, called, ok):
    assert route_is_correct(expected, called) is ok


def test_golden_set_is_large_and_includes_no_tool_cases():
    assert len(BENCHMARK_CASES) >= 30
    assert len({c["id"] for c in BENCHMARK_CASES}) == len(BENCHMARK_CASES)
    assert any(c["expected_tool"] is None for c in BENCHMARK_CASES)
