"""
tests/test_api.py — FastAPI endpoint tests.
"""
import pytest
from unittest.mock import AsyncMock, patch
from httpx import AsyncClient, ASGITransport


def _mock_result(escalated=False, intent="faq", sentiment="neutral", session_id="test-session"):
    return {
        "response": "Here is a helpful response.",
        "escalated": escalated,
        "intent": intent,
        "sentiment": sentiment,
        "session_id": session_id,
    }


@pytest.fixture
async def client():
    """Async test client with RAG startup mocked out."""
    with (
        patch("app.rag.init_rag", new_callable=AsyncMock),
        patch("app.rag._retriever", new=object()),  # non-None so get_retriever() doesn't raise
    ):
        # Import app after patching so lifespan runs without real RAG
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            yield ac


# ── Health ────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_ok_when_rag_ready(self, client):
        with patch("app.main.get_retriever"):  # doesn't raise → rag_ready=True
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["rag_ready"] is True

    @pytest.mark.asyncio
    async def test_health_degraded_when_rag_not_ready(self, client):
        with patch("app.main.get_retriever", side_effect=RuntimeError("not ready")):
            resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["rag_ready"] is False


# ── Support endpoint ──────────────────────────────────────────────────

class TestSupportEndpoint:
    @pytest.mark.asyncio
    async def test_valid_request_returns_200(self, client):
        with patch("app.main.support_bot", new_callable=AsyncMock) as mock_bot:
            mock_bot.return_value = _mock_result()
            resp = await client.post(
                "/support",
                json={"message": "What is your return policy?", "session_id": "test-session"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["response"] == "Here is a helpful response."
        assert body["escalated"] is False
        assert body["intent"] == "faq"

    @pytest.mark.asyncio
    async def test_empty_message_returns_422(self, client):
        resp = await client.post("/support", json={"message": "", "session_id": "test"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_message_returns_422(self, client):
        resp = await client.post("/support", json={"session_id": "test"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_escalated_response_structure(self, client):
        with patch("app.main.support_bot", new_callable=AsyncMock) as mock_bot:
            mock_bot.return_value = _mock_result(escalated=True, intent="escalation")
            resp = await client.post(
                "/support",
                json={"message": "I want a human NOW", "session_id": "test"},
            )
        assert resp.status_code == 200
        assert resp.json()["escalated"] is True

    @pytest.mark.asyncio
    async def test_internal_error_returns_500(self, client):
        with patch("app.main.support_bot", new_callable=AsyncMock) as mock_bot:
            mock_bot.side_effect = Exception("Something broke")
            resp = await client.post("/support", json={"message": "Hello", "session_id": "test"})
        assert resp.status_code == 500

    @pytest.mark.asyncio
    async def test_default_session_id_passed_to_bot(self, client):
        with patch("app.main.support_bot", new_callable=AsyncMock) as mock_bot:
            mock_bot.return_value = _mock_result(session_id="default")
            resp = await client.post("/support", json={"message": "Hello"})
        assert resp.status_code == 200
        mock_bot.assert_awaited_once()
        _, kwargs = mock_bot.call_args
        assert kwargs.get("session_id") == "default"
