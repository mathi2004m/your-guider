import pytest
from fastapi.testclient import TestClient

from app.main import create_app

LEAVE_ANSWER = "Full-time employees receive 24 days of paid annual leave per calendar year [1]."


@pytest.fixture
def client_factory(settings, make_service):
    def factory(responses=None, **service_kwargs):
        service = make_service(responses, **service_kwargs)
        return TestClient(create_app(settings, rag=service)), service

    return factory


def test_health_reports_index_state(client_factory):
    with client_factory(["x"])[0] as client:
        body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["documents"] == 3 and body["chunks"] > 3 and body["llm_ready"]


def test_grounded_answer_with_verified_citation(client_factory):
    client, _ = client_factory([LEAVE_ANSWER])
    with client:
        r = client.post("/api/chat", json={"question": "How many days of annual leave do employees get?"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered" and body["grounded"]
    first = body["citations"][0]
    assert first["cited"] and first["verified"] and "annual leave" in first["snippet"].lower()
    assert first["doc_name"] == "employee-handbook.md" and first["section"].endswith("Annual leave")


def test_hallucinated_detail_is_flagged_not_hidden(client_factory):
    client, _ = client_factory(["Full-time employees receive 30 days of paid annual leave per calendar year [1]."])
    with client:
        body = client.post("/api/chat", json={"question": "How many days of annual leave do employees get?"}).json()
    assert body["status"] == "answered" and not body["grounded"] and body["warnings"]


def test_irrelevant_question_is_refused_without_calling_the_llm(client_factory):
    client, service = client_factory(["THE LLM SHOULD NOT RUN"])
    with client:
        body = client.post("/api/chat", json={"question": "Explain quantum chromodynamics confinement"}).json()
    assert body["status"] == "not_found" and body["citations"] == []
    assert "SHOULD NOT" not in body["answer"]


def test_model_refusal_is_reported_as_not_found(client_factory):
    client, _ = client_factory(["I couldn't find this in the provided documents."])
    with client:
        body = client.post("/api/chat", json={"question": "What is the annual leave allowance?"}).json()
    assert body["status"] == "not_found"


def test_chat_without_llm_returns_503(client_factory):
    client, _ = client_factory(None)
    with client:
        assert client.post("/api/chat", json={"question": "annual leave days?"}).status_code == 503


def test_upload_dedupe_limits_and_delete(client_factory):
    client, _ = client_factory(["x"])
    with client:
        text = b"The refund window for hardware purchases is 45 days from the delivery date."
        first = client.post("/api/documents", files={"file": ("refunds.txt", text)})
        again = client.post("/api/documents", files={"file": ("refunds-copy.txt", text)})
        assert first.status_code == 201 and again.json()["id"] == first.json()["id"]

        assert client.post("/api/documents", files={"file": ("a.exe", b"x")}).status_code == 422
        big = client.post("/api/documents", files={"file": ("big.txt", b"x" * (1024 * 1024 + 1))})
        assert big.status_code == 413

        client.post("/api/documents", files={"file": ("second.txt", text + b" Second version of the policy.")})
        third = client.post("/api/documents", files={"file": ("third.txt", text + b" A third, different policy.")})
        assert third.status_code == 409  # max_user_documents=2

        assert client.delete(f"/api/documents/{first.json()['id']}").status_code == 204
        assert client.delete("/api/documents/nope").status_code == 404


def test_sample_documents_are_protected(client_factory):
    client, _ = client_factory(["x"])
    with client:
        sample = client.get("/api/documents").json()[0]
        assert sample["seeded"] and client.delete(f"/api/documents/{sample['id']}").status_code == 403


def test_follow_up_questions_are_rewritten(client_factory):
    client, _ = client_factory(["How many days of annual leave do employees get?", LEAVE_ANSWER])
    with client:
        body = client.post(
            "/api/chat",
            json={
                "question": "and how many can carry over?",
                "history": [{"role": "user", "content": "How many days of annual leave?"}],
            },
        ).json()
    assert body["standalone_question"] == "How many days of annual leave do employees get?"


def test_rate_limit(settings, make_service):
    settings.chat_rate_per_minute = 2
    client = TestClient(create_app(settings, rag=make_service([LEAVE_ANSWER] * 5)))
    with client:
        codes = [client.post("/api/chat", json={"question": "annual leave days?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_serves_built_frontend_alongside_api(settings, make_service, tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>spa</title>")
    settings.static_dir = static
    with TestClient(create_app(settings, rag=make_service(["x"]))) as client:
        assert "<title>spa</title>" in client.get("/").text
        assert client.get("/api/health").status_code == 200
