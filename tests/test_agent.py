"""
tests/test_agent.py — Unit and integration tests for the support bot.

Run with: pytest -v
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.schemas import SupportIntent, SentimentResult


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def neutral_sentiment():
    return SentimentResult(
        sentiment="neutral",
        frustration_level="low",
        needs_escalation=False,
    )


@pytest.fixture
def extreme_sentiment():
    return SentimentResult(
        sentiment="very_negative",
        frustration_level="extreme",
        needs_escalation=True,
    )


@pytest.fixture
def faq_intent():
    return SupportIntent(intent="faq", confidence="high")


@pytest.fixture
def escalation_intent():
    return SupportIntent(intent="escalation", confidence="high")


# ── Helpers ───────────────────────────────────────────────────────────

def _make_chain_mock(response="Test response from chain."):
    m = MagicMock()
    m.ainvoke = AsyncMock(return_value=response)
    return m


# ── Intent routing ────────────────────────────────────────────────────

class TestIntentClassification:
    @pytest.mark.parametrize("message,expected_intent", [
        ("How do I return my earbuds?", "return"),
        ("Where is my order?", "order_status"),
        ("What payment methods do you accept?", "faq"),
        ("This is terrible, I want to speak to a manager!", "escalation"),
        ("Hello, how are you?", "chitchat"),
        ("My earbuds are broken and it's been 3 weeks, this is ridiculous", "complaint"),
    ])
    @pytest.mark.asyncio
    async def test_intent_routing_logic(self, message, expected_intent):
        """Verify support_bot routes to the correct chain for each intent."""
        from app import agent

        mock_sentiment = SentimentResult(
            sentiment="neutral", frustration_level="low", needs_escalation=False
        )
        mock_intent = SupportIntent(intent=expected_intent, confidence="high")
        mock_chain = _make_chain_mock()

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
            patch.object(agent, "_get_faq_chain", return_value=mock_chain),
            patch.object(agent, "_get_complaint_chain", return_value=mock_chain),
            patch.object(agent, "_get_return_chain", return_value=mock_chain),
            patch.object(agent, "_order_chain") as mock_order,
            patch.object(agent, "_chitchat_chain") as mock_chitchat,
        ):
            mock_sa.ainvoke = AsyncMock(return_value=mock_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=mock_intent)
            mock_order.ainvoke = AsyncMock(return_value="Test response from chain.")
            mock_chitchat.ainvoke = AsyncMock(return_value="Test response from chain.")

            result = await agent.support_bot(message=message, session_id="test")
            assert result["intent"] == expected_intent
            if expected_intent != "escalation":
                assert result["response"] == "Test response from chain."


            if expected_intent == "escalation":
                assert result["escalated"] is True
                assert "specialist" in result["response"].lower()
            else:
                assert result["escalated"] is False


# ── Escalation logic ──────────────────────────────────────────────────

class TestEscalation:
    @pytest.mark.asyncio
    async def test_extreme_sentiment_escalates(self, extreme_sentiment, faq_intent):
        """Extreme sentiment should always trigger escalation regardless of intent."""
        from app import agent

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
        ):
            mock_sa.ainvoke = AsyncMock(return_value=extreme_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=faq_intent)

            result = await agent.support_bot("I WANT A REFUND NOW", session_id="test")

        assert result["escalated"] is True
        assert "specialist" in result["response"].lower()

    @pytest.mark.asyncio
    async def test_escalation_intent_escalates(self, neutral_sentiment, escalation_intent):
        """Explicit escalation intent should trigger escalation."""
        from app import agent

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
        ):
            mock_sa.ainvoke = AsyncMock(return_value=neutral_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=escalation_intent)

            result = await agent.support_bot("I want to speak to a human agent.", session_id="test")

        assert result["escalated"] is True

    @pytest.mark.asyncio
    async def test_neutral_message_not_escalated(self, neutral_sentiment, faq_intent):
        """Neutral messages should not be escalated."""
        from app import agent

        mock_chain = _make_chain_mock("Here is the answer.")

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
            patch.object(agent, "_get_faq_chain", return_value=mock_chain),
        ):
            mock_sa.ainvoke = AsyncMock(return_value=neutral_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=faq_intent)

            result = await agent.support_bot("What is your return policy?", session_id="test")

        assert result["escalated"] is False


# ── Response structure ────────────────────────────────────────────────

class TestResponseStructure:
    @pytest.mark.asyncio
    async def test_response_has_required_fields(self, neutral_sentiment, faq_intent):
        """Every response must include response, escalated, intent, sentiment, session_id."""
        from app import agent

        mock_chain = _make_chain_mock("Test response.")

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
            patch.object(agent, "_get_faq_chain", return_value=mock_chain),
        ):
            mock_sa.ainvoke = AsyncMock(return_value=neutral_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=faq_intent)

            result = await agent.support_bot("Hello", session_id="session-xyz")

        assert set(result.keys()) >= {"response", "escalated", "intent", "sentiment", "session_id"}
        assert result["session_id"] == "session-xyz"

    @pytest.mark.asyncio
    async def test_chain_error_returns_graceful_message(self, neutral_sentiment, faq_intent):
        """Chain errors should return a graceful fallback, not raise an exception."""
        from app import agent

        failing_chain = MagicMock()
        failing_chain.ainvoke = AsyncMock(side_effect=Exception("Mistral API timeout"))

        with (
            patch.object(agent, "_sentiment_analyser") as mock_sa,
            patch.object(agent, "_intent_classifier") as mock_ic,
            patch.object(agent, "_get_faq_chain", return_value=failing_chain),
        ):
            mock_sa.ainvoke = AsyncMock(return_value=neutral_sentiment)
            mock_ic.ainvoke = AsyncMock(return_value=faq_intent)

            result = await agent.support_bot("Test message", session_id="test")

        assert result["response"]
        assert "technical issue" in result["response"].lower() or "specialist" in result["response"].lower()


# ── Schemas ───────────────────────────────────────────────────────────

class TestSchemas:
    def test_support_request_rejects_empty_message(self):
        from pydantic import ValidationError
        from app.schemas import SupportRequest
        with pytest.raises(ValidationError):
            SupportRequest(message="", session_id="test")

    def test_support_request_rejects_overly_long_message(self):
        from pydantic import ValidationError
        from app.schemas import SupportRequest
        with pytest.raises(ValidationError):
            SupportRequest(message="x" * 2001, session_id="test")

    def test_support_request_accepts_valid_message(self):
        from app.schemas import SupportRequest
        req = SupportRequest(message="What is your return policy?")
        assert req.session_id == "default"

    def test_valid_intent_values(self):
        for intent in ["faq", "order_status", "complaint", "return", "escalation", "chitchat"]:
            si = SupportIntent(intent=intent)
            assert si.intent == intent

    def test_invalid_intent_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            SupportIntent(intent="invalid_intent")
