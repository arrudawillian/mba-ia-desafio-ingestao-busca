"""Interactive CLI chat loop for querying the ingested PDF."""

try:
    from search import search_prompt
except ImportError:
    from src.search import search_prompt

EXIT_COMMANDS = {"sair", "exit", "quit"}


def main():
    """Initialize the search chain and run the interactive terminal chat."""
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta:\n")

    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue

        if question.lower() in EXIT_COMMANDS:
            break

        try:
            answer = chain.invoke(question)
        except Exception as exc:
            print(f"ERRO: Não foi possível processar a pergunta ({exc}).\n")
            continue

        print(f"RESPOSTA: {answer}\n")


if __name__ == "__main__":
    main()
