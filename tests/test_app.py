import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import app as flask_app  # noqa: E402
from crew_pipeline import MAX_TOPIC_LENGTH, run_pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def demo_mode(monkeypatch):
    """Force demo mode so tests never call a paid API."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def client():
    flask_app.config.update(TESTING=True)
    with flask_app.test_client() as test_client:
        yield test_client


def test_index_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Content Crew" in response.data


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_generate_rejects_empty_topic(client):
    response = client.post("/api/generate", json={"topic": "   "})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_generate_rejects_too_long_topic(client):
    response = client.post("/api/generate", json={"topic": "x" * (MAX_TOPIC_LENGTH + 1)})
    assert response.status_code == 400


def test_generate_rejects_invalid_json(client):
    response = client.post("/api/generate", data="not json", content_type="text/plain")
    assert response.status_code == 400


def test_generate_returns_all_sections_in_demo_mode(client):
    response = client.post("/api/generate", json={"topic": "AI in Healthcare"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["mode"] == "demo"
    for key in ("research", "outline", "article", "review", "seo", "report"):
        assert body[key].strip(), f"section '{key}' should not be empty"
    assert "AI in Healthcare" in body["report"]


def test_pipeline_returns_expected_keys():
    result = run_pipeline("  Renewable Energy  ")
    assert result["topic"] == "Renewable Energy"
    assert result["mode"] == "demo"
    assert "generated_at" in result


def test_unknown_route_returns_json_404(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["error"] == "Not found"
