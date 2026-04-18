"""
app/agent.py — Support bot brain.

Uses Mistral models throughout:
  - mistral-large-latest  → reasoning chains (FAQ, complaint, return)
  - mistral-small-latest  → fast classification (intent, sentiment, chitchat)

Chains that need the RAG retriever are built lazily via lru_cache so that
importing this module before init_rag() completes doesn't blow up.
"""
import asyncio
from functools import lru_cache
from typing import Any

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_mistralai import ChatMistralAI

from app.config import settings
from app.logging_config import get_logger
from app.schemas import SentimentResult, SupportIntent

logger = get_logger(__name__)

# ── Model instances ───────────────────────────────────────────────────
# mistral-small-latest: fast + cheap, great for structured classification
# mistral-large-latest: strongest reasoning, used for customer-facing replies

_fast_llm = ChatMistralAI(
    model=settings.fast_model,
    temperature=0,
    api_key=settings.mistral_api_key,
)

_smart_llm = ChatMistralAI(
    model=settings.chat_model,
    temperature=0.3,
    api_key=settings.mistral_api_key,
    streaming=True,
)

# ── Intent classifier ─────────────────────────────────────────────────

_intent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a customer support intent classifier.

Classify the customer message into EXACTLY ONE of these intents:
- faq: General question about products, services, or policies
- order_status: Asking about tracking, delivery, or order details
- complaint: Expressing dissatisfaction or reporting a problem
- return: Wants to return, exchange, or receive a refund
- escalation: Explicitly requesting a human agent or manager
- chitchat: Greetings, thanks, goodbyes, or off-topic conversation

Also rate your confidence: high, medium, or low.
Reply ONLY with the structured output — no explanation.""",
    ),
    ("user", "{message}"),
])

_intent_classifier = _intent_prompt | _fast_llm.with_structured_output(SupportIntent)

# ── Sentiment analyser ────────────────────────────────────────────────

_sentiment_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Analyse the customer message for sentiment and frustration level.
Consider: sarcasm, passive-aggressive tone, exclamation marks, and strong language.

Escalation is needed when ANY of these are true:
- Expresses extreme anger or uses threatening language
- Mentions lawyers, lawsuits, or regulatory complaints
- Has an explicit request for a human agent or supervisor
- Safety or health concern is implied

Reply ONLY with the structured output — no explanation.""",
    ),
    ("user", "{message}"),
])

_sentiment_analyser = _sentiment_prompt | _fast_llm.with_structured_output(SentimentResult)

# ── Helpers ───────────────────────────────────────────────────────────

def _format_docs(docs: list) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')} | "
        f"Category: {d.metadata.get('category', '')}]\n{d.page_content}"
        for d in docs
    )


# ── Lazy RAG chain factory ────────────────────────────────────────────

def _build_rag_chain(system_prompt: str):
    """Build a RAG chain. Called lazily after init_rag() has completed."""
    from app.rag import get_retriever  # local import — safe before init_rag()

    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "Context from knowledge base:\n{context}\n\nCustomer message: {question}"),
    ])

    def retrieve_and_format(inputs: dict) -> dict:
        docs = retriever.invoke(inputs["question"])
        return {"context": _format_docs(docs), "question": inputs["question"]}

    return RunnableLambda(retrieve_and_format) | prompt | _smart_llm | StrOutputParser()


@lru_cache(maxsize=1)
def _get_faq_chain():
    return _build_rag_chain(
        """You are a knowledgeable TechCorp customer support agent.
Answer the customer's question using ONLY the provided knowledge base context.
If the answer is not in the context, say honestly:
  "I don't have that specific information in my knowledge base. Let me connect you with a specialist."
Be concise (2-4 sentences), professional, and include actionable next steps.
Reference the relevant section (e.g., "According to our return policy...") when helpful."""
    )


@lru_cache(maxsize=1)
def _get_complaint_chain():
    return _build_rag_chain(
        """You are a senior TechCorp customer support agent handling a complaint.
Follow this approach:
1. Acknowledge the customer's frustration with genuine empathy (1-2 sentences).
2. Summarise the issue to show you understood it correctly.
3. Provide a specific resolution or next step based on the knowledge base context.
4. If no resolution exists in the context, offer to escalate to a specialist.
Never dismiss feelings. Never make promises you cannot back up.
End with a specific next step and, if relevant, a timeframe."""
    )


@lru_cache(maxsize=1)
def _get_return_chain():
    return _build_rag_chain(
        """You are a TechCorp returns and exchanges specialist.
Guide the customer through the return/exchange process based on the policy in the context.
Structure your response:
1. Eligibility check (based on what the customer described)
2. Step-by-step instructions (direct them to techcorp.com/returns)
3. Refund timeframe and method
4. Alternatives if they do not qualify (exchange, warranty claim)
Be specific and practical."""
    )


# ── Non-RAG chains (session-aware) ────────────────────────────────────

_order_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a TechCorp order tracking assistant.
You cannot query the order system directly.
Help the customer by:
1. Asking for their order number (format: TC-XXXXXX) if not provided.
2. Directing them to check at techcorp.com/track or via their confirmation email.
3. Noting that orders placed before 2 PM EST ship same day, after 2 PM next business day.
4. If they mention a specific issue (delayed, missing), offer to escalate.
Keep your response brief (2-3 sentences) and action-oriented.""",
    ),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{message}"),
])

_chitchat_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a friendly TechCorp customer support greeter. "
        "Respond warmly and briefly (1-2 sentences), then ask how you can help.",
    ),
    MessagesPlaceholder(variable_name="history"),
    ("user", "{message}"),
])

# Both non-RAG chains use the fast model — chitchat and order queries
# don't need heavy reasoning, and this cuts cost + latency significantly.
_order_chain_base = _order_prompt | _smart_llm | StrOutputParser()
_chitchat_chain_base = _chitchat_prompt | ChatMistralAI(
    model=settings.fast_model,
    temperature=0.7,
    api_key=settings.mistral_api_key,
) | StrOutputParser()

# ── Session memory ────────────────────────────────────────────────────

_session_store: dict[str, InMemoryChatMessageHistory] = {}


def _get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()
    return _session_store[session_id]


_order_chain = RunnableWithMessageHistory(
    _order_chain_base,
    _get_session_history,
    input_messages_key="message",
    history_messages_key="history",
)

_chitchat_chain = RunnableWithMessageHistory(
    _chitchat_chain_base,
    _get_session_history,
    input_messages_key="message",
    history_messages_key="history",
)

# ── Escalation message ────────────────────────────────────────────────

_ESCALATION_RESPONSE = (
    "I can see this situation is really important to you, and I want to make sure "
    "you get the best possible help. I am connecting you right now with one of our "
    "senior support specialists who will have full context of your case. "
    "You should hear from them within 5 minutes via chat or the contact method you prefer. "
    "Thank you for your patience."
)

# ── Main orchestrator ─────────────────────────────────────────────────

async def support_bot(message: str, session_id: str = "default") -> dict[str, Any]:
    """
    Full support bot pipeline:
      1. Run sentiment + intent classification in parallel.
      2. Check for escalation.
      3. Route to the correct chain.
      4. Return structured response.
    """
    # Step 1 — parallel classification (both use mistral-small-latest)
    sentiment_task = asyncio.create_task(
        _sentiment_analyser.ainvoke({"message": message})
    )
    intent_task = asyncio.create_task(
        _intent_classifier.ainvoke({"message": message})
    )
    sentiment, intent = await asyncio.gather(sentiment_task, intent_task)

    logger.info(
        "message_analysed",
        session_id=session_id,
        intent=intent.intent,
        confidence=intent.confidence,
        sentiment=sentiment.sentiment,
        frustration=sentiment.frustration_level,
        needs_escalation=sentiment.needs_escalation,
    )

    # Step 2 — escalation override
    if sentiment.needs_escalation or intent.intent == "escalation":
        reason = "sentiment" if sentiment.needs_escalation else "intent"
        logger.info("escalating", session_id=session_id, reason=reason)
        return {
            "response": _ESCALATION_RESPONSE,
            "escalated": True,
            "intent": intent.intent,
            "sentiment": sentiment.sentiment,
            "session_id": session_id,
        }

    # Step 3 — route to chain
    session_cfg = {"configurable": {"session_id": session_id}}

    try:
        match intent.intent:
            case "faq":
                response = await _get_faq_chain().ainvoke({"question": message})
            case "complaint":
                response = await _get_complaint_chain().ainvoke({"question": message})
            case "return":
                response = await _get_return_chain().ainvoke({"question": message})
            case "order_status":
                response = await _order_chain.ainvoke({"message": message}, config=session_cfg)
            case "chitchat":
                response = await _chitchat_chain.ainvoke({"message": message}, config=session_cfg)
            case _:
                response = await _get_faq_chain().ainvoke({"question": message})
    except Exception as exc:
        logger.error("chain_error", intent=intent.intent, error=str(exc))
        response = (
            "I am sorry, I ran into a technical issue processing your request. "
            "Please try again in a moment, or let me connect you with a support specialist."
        )

    logger.info("response_generated", session_id=session_id, intent=intent.intent)

    return {
        "response": response,
        "escalated": False,
        "intent": intent.intent,
        "sentiment": sentiment.sentiment,
        "session_id": session_id,
    }
