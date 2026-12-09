# Desafio MBA Engenharia de Software com IA - Full Cycle

Aplicação de ingestão e busca semântica em PDF utilizando **Python**, **LangChain** e **PostgreSQL com pgVector**. Para consultar o enunciado original do desafio, veja [README_ORIGINAL.md](README_ORIGINAL.md).

## Como executar a aplicação

No diretório onde o projeto foi clonado, siga os passos abaixo:

### 1. Subir o banco de dados

```bash
docker compose up -d
```

### 2. Preparar o ambiente Python

Crie e ative o ambiente virtual:

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Instale as dependências do projeto:

```bash
pip install -r requirements.txt
```

### 3. Configurar as variáveis de ambiente

Faça uma cópia do arquivo de exemplo `.env.example` para `.env`:

```bash
cp .env.example .env
```

No arquivo `.env`, defina as variáveis de ambiente:

```env
GOOGLE_API_KEY=<sua api key do google gemini>
GOOGLE_EMBEDDING_MODEL='models/gemini-embedding-001'
OPENAI_API_KEY=<sua api key da openai>
OPENAI_EMBEDDING_MODEL='text-embedding-3-small'
DATABASE_URL=<url de conexão do banco de dados>
PG_VECTOR_COLLECTION_NAME=<collection name>
PDF_PATH=<path para o pdf. ex: './document.pdf'>
```

Exemplo de `DATABASE_URL` para o PostgreSQL rodando localmente via Docker:

```env
DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5432/rag"
PG_VECTOR_COLLECTION_NAME="document_collection"
PDF_PATH="document.pdf"
```

> **Observações sobre provedores e modelos:**
> - Essas variáveis são fundamentais para que a aplicação funcione. Você precisa preencher ao menos uma chave de API (`GOOGLE_API_KEY` ou `OPENAI_API_KEY`).
> - Caso ambas as chaves estejam configuradas, você pode escolher o provedor com `LLM_PROVIDER=google` ou `LLM_PROVIDER=openai`.
> - Modelos de LLM padrão: `gemini-3.5-flash-lite` (Google) e `gpt-4o-mini` (OpenAI). Se quiser alterar, defina `GOOGLE_LLM_MODEL` ou `OPENAI_LLM_MODEL` no `.env`.
> - Se você trocar de modelo de embeddings após uma ingestão, as dimensões dos vetores podem mudar; nesse caso, apague a collection ou recrie o volume do banco antes de ingerir novamente.

### 4. Fazer a carga do arquivo `document.pdf`

No diretório raiz do projeto, execute a ingestão do PDF para o banco de dados `rag`:

```bash
python3 src/ingest.py
```

*(No Windows, utilize `python src/ingest.py` caso o comando `python3` não esteja mapeado.)*

### 5. Rodar o chat no terminal

Após a conclusão da ingestão, interaja com o conteúdo do PDF pelo CLI:

```bash
python3 src/chat.py
```

*(No Windows, utilize `python src/chat.py`.)*

Para encerrar o chat, digite `sair`, `exit` ou `quit` (ou pressione `Ctrl+C`).

## Exemplo de uso no CLI

```text
Faça sua pergunta:

PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```
