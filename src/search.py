"""Semantic search and RAG prompt chain backed by PGVector."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

try:
    from config import get_llm, get_vector_store
except ImportError:
    from src.config import get_llm, get_vector_store

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

TOP_K = 10


def search_prompt(question=None):
    """Build the RAG chain or execute a single question against the vector store."""
    try:
        vector_store = get_vector_store()
        llm = get_llm()
    except Exception as exc:
        print(f"Erro ao inicializar busca semântica: {exc}")
        return None

    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
    llm_chain = prompt | llm | StrOutputParser()

    def _answer_question(user_question: str) -> str:
        results = vector_store.similarity_search_with_score(user_question, k=TOP_K)
        context = "\n\n".join(doc.page_content for doc, _ in results)
        response = llm_chain.invoke({"contexto": context, "pergunta": user_question})
        return response.strip()

    chain = RunnableLambda(_answer_question)

    if question is not None:
        return chain.invoke(question)

    return chain
