"""Shared configuration and LangChain provider/vector store factories."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_OPENAI_LLM_MODEL = "gpt-4o-mini"
DEFAULT_GOOGLE_EMBEDDING_MODEL = "models/embedding-001"
DEFAULT_GOOGLE_LLM_MODEL = "gemini-3.5-flash-lite"


def _get_env(name: str) -> str:
    """Return a stripped environment variable value or an empty string."""
    return os.getenv(name, "").strip()


def get_provider() -> str:
    """Resolve the active LLM/embedding provider from environment variables."""
    explicit = _get_env("LLM_PROVIDER").lower()
    if explicit:
        if explicit not in {"openai", "google"}:
            raise ValueError(
                f"LLM_PROVIDER inválido: '{explicit}'. Use 'openai' ou 'google'."
            )
        return explicit

    if _get_env("OPENAI_API_KEY"):
        return "openai"
    if _get_env("GOOGLE_API_KEY"):
        return "google"

    raise ValueError(
        "Nenhuma chave de API configurada. Defina OPENAI_API_KEY ou GOOGLE_API_KEY no arquivo .env."
    )


def get_embeddings():
    """Instantiate the embeddings model for the configured provider."""
    provider = get_provider()
    if provider == "openai":
        model = _get_env("OPENAI_EMBEDDING_MODEL") or DEFAULT_OPENAI_EMBEDDING_MODEL
        return OpenAIEmbeddings(model=model)

    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as exc:
        raise ImportError(
            "Pacote 'langchain-google-genai' não instalado para uso com GOOGLE_API_KEY."
        ) from exc

    model = _get_env("GOOGLE_EMBEDDING_MODEL") or DEFAULT_GOOGLE_EMBEDDING_MODEL
    return GoogleGenerativeAIEmbeddings(model=model)


def get_llm():
    """Instantiate the chat LLM for the configured provider."""
    provider = get_provider()
    if provider == "openai":
        model = _get_env("OPENAI_LLM_MODEL") or DEFAULT_OPENAI_LLM_MODEL
        return ChatOpenAI(model=model, temperature=0)

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError(
            "Pacote 'langchain-google-genai' não instalado para uso com GOOGLE_API_KEY."
        ) from exc

    model = _get_env("GOOGLE_LLM_MODEL") or DEFAULT_GOOGLE_LLM_MODEL
    return ChatGoogleGenerativeAI(model=model)


def get_database_config() -> tuple[str, str]:
    """Return validated (database_url, collection_name) from environment variables."""
    database_url = _get_env("DATABASE_URL")
    collection_name = _get_env("PG_VECTOR_COLLECTION_NAME")

    if not database_url:
        raise ValueError("Variável de ambiente DATABASE_URL não definida.")
    if not collection_name:
        raise ValueError("Variável de ambiente PG_VECTOR_COLLECTION_NAME não definida.")

    return database_url, collection_name


def get_vector_store(pre_delete_collection: bool = False) -> PGVector:
    """Create and return a PGVector store instance."""
    database_url, collection_name = get_database_config()
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=database_url,
        pre_delete_collection=pre_delete_collection,
        use_jsonb=True,
    )
