"""PDF ingestion script that chunks text and stores embeddings in PGVector."""

import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from config import get_vector_store
except ImportError:
    from src.config import get_vector_store

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "").strip()
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 15
MAX_RATE_LIMIT_RETRIES = 5
DEFAULT_RETRY_WAIT_SECONDS = 60


def _clean_documents(chunks: list[Document]) -> list[Document]:
    """Strip empty metadata values from split document chunks."""
    return [
        Document(
            page_content=chunk.page_content,
            metadata={k: v for k, v in chunk.metadata.items() if v not in ("", None)},
        )
        for chunk in chunks
    ]


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if the exception represents a transient API rate limit."""
    message = str(exc).upper()
    if "INSUFFICIENT_QUOTA" in message or "NO CREDITS REMAINING" in message:
        return False
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "RATE_LIMIT" in message


def _extract_retry_seconds(exc: Exception) -> int:
    """Extract suggested retry delay in seconds from a rate-limit error message."""
    message = str(exc)
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", message, re.IGNORECASE)
    if match:
        return max(1, int(float(match.group(1))) + 2)

    match = re.search(r"'retryDelay':\s*'(\d+)s'", message)
    if match:
        return max(1, int(match.group(1)) + 2)

    return DEFAULT_RETRY_WAIT_SECONDS


def _add_batch_with_retry(vector_store, documents: list[Document], ids: list[str]) -> None:
    """Add a document batch to PGVector, waiting and retrying on 429 rate limits."""
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            vector_store.add_documents(documents=documents, ids=ids)
            return
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            wait_seconds = _extract_retry_seconds(exc)
            print(
                f"Limite da API atingido (429). Aguardando {wait_seconds}s para continuar..."
            )
            time.sleep(wait_seconds)


def ingest_pdf() -> int:
    """Load the configured PDF, split into chunks, and store embeddings in Postgres."""
    if not PDF_PATH:
        raise ValueError("Variável de ambiente PDF_PATH não definida.")

    pdf_file = Path(PDF_PATH)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"Arquivo PDF não encontrado: {pdf_file}")

    documents = PyPDFLoader(str(pdf_file)).load()
    if not documents:
        raise ValueError(f"Nenhum conteúdo extraído do PDF: {pdf_file}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=False,
    )
    chunks = splitter.split_documents(documents)
    enriched = _clean_documents(chunks)

    vector_store = get_vector_store(pre_delete_collection=True)
    ids = [f"doc-{index}" for index in range(len(enriched))]

    for start in range(0, len(enriched), BATCH_SIZE):
        end = start + BATCH_SIZE
        _add_batch_with_retry(vector_store, enriched[start:end], ids[start:end])

    print(
        f"Ingestão concluída: {len(documents)} páginas e {len(enriched)} chunks armazenados."
    )
    return len(enriched)


if __name__ == "__main__":
    ingest_pdf()
