"""
app/rag.py — Knowledge base ingestion and retriever.

Loads FAQs (CSV), product manual, and return policy on startup.
Uses Chroma with MMR retrieval and persists to disk so we don't
re-embed on every restart.
"""
import asyncio
import csv
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
HASH_FILE = Path(settings.chroma_persist_dir) / ".data_hash"

_retriever = None  # module-level singleton


# ── Helpers ───────────────────────────────────────────────────────────

def _compute_data_hash() -> str:
    """Hash all data files so we can skip re-ingestion when unchanged."""
    h = hashlib.sha256()
    for p in sorted(DATA_DIR.iterdir()):
        if p.suffix in {".csv", ".txt"}:
            h.update(p.read_bytes())
    return h.hexdigest()


def _load_csv_as_documents(path: Path) -> list[Document]:
    """Load a CSV with columns question, answer, category into Documents."""
    docs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            content = f"Q: {row['question']}\nA: {row['answer']}"
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": path.name, "category": row.get("category", "general")},
                )
            )
    return docs


def _load_text_as_documents(path: Path) -> list[Document]:
    """Load a plain text file as a single Document."""
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name, "category": path.stem},
        )
    ]


def _make_embeddings() -> MistralAIEmbeddings:
    return MistralAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.mistral_api_key,
    )


def _ingest() -> Chroma:
    """Build and persist the vector store from raw data files."""
    logger.info("ingesting_knowledge_base", data_dir=str(DATA_DIR))

    all_docs: list[Document] = []
    all_docs.extend(_load_csv_as_documents(DATA_DIR / "faqs.csv"))
    all_docs.extend(_load_text_as_documents(DATA_DIR / "product_manual.txt"))
    all_docs.extend(_load_text_as_documents(DATA_DIR / "return_policy.txt"))

    logger.info("documents_loaded", count=len(all_docs))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    logger.info("chunks_created", count=len(chunks))

    vectorstore = Chroma.from_documents(
        chunks,
        _make_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_name="support_kb",
    )

    HASH_FILE.write_text(_compute_data_hash())
    logger.info("ingestion_complete", persist_dir=settings.chroma_persist_dir)
    return vectorstore


def _load_existing() -> Chroma:
    """Load an already-persisted Chroma collection."""
    return Chroma(
        persist_directory=settings.chroma_persist_dir,
        embedding_function=_make_embeddings(),
        collection_name="support_kb",
    )


def _needs_reingestion() -> bool:
    if not HASH_FILE.exists():
        return True
    return HASH_FILE.read_text().strip() != _compute_data_hash()


# ── Public API ────────────────────────────────────────────────────────

def get_retriever():
    """Return the module-level retriever (initialised once at startup)."""
    if _retriever is None:
        raise RuntimeError("RAG pipeline not initialised. Call init_rag() first.")
    return _retriever


async def init_rag():
    """
    Initialise the RAG pipeline.
    Called once at app startup (lifespan). Runs in a thread pool
    so it doesn't block the async event loop during embedding.
    """
    global _retriever

    loop = asyncio.get_event_loop()

    if _needs_reingestion():
        logger.info("data_changed_reingesting")
        vectorstore = await loop.run_in_executor(None, _ingest)
    else:
        logger.info("loading_existing_vectorstore")
        vectorstore = await loop.run_in_executor(None, _load_existing)

    _retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 15, "lambda_mult": 0.7},
    )
    logger.info("rag_ready")
