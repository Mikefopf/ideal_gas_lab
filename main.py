from agent import AgentSession


def main() -> None:
    session = AgentSession()
    print("=== ideal_gas_lab ===")
    print("Опишите состояние газа или задачу в свободной форме.")
    print("Для выхода введите 0 или выход.")

    while True:
        try:
            message = input("\nЗапрос: ").strip()
            if message.casefold() in {"0", "выход"}:
                break
            if not message:
                print("Введите запрос агенту.")
                continue
            print(session.handle_message(message))
        except (KeyboardInterrupt, EOFError):
            print()
            break


if __name__ == "__main__":
    main()
