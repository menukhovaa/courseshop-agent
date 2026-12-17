"""Local CourseShop terminal chat; only synthetic course data."""
import getpass
import os
from pathlib import Path

from src.agent import Agent
from src.config import ModelConfig
from src.database import ShopDB, normalize_email
from src.llm import LLMClient
from src.prompts import baseline_prompt, improved_prompt
from src.improved import ImprovedToolDispatcher
from src.tools import ToolDispatcher
from src.tracing import append_run

ROOT = Path(__file__).resolve().parent


def approve(name, order_id, decision):
    print("\nПодтверждение операции:", "возврат" if name == "issue_refund" else "сертификат")
    print("Заказ:", order_id)
    if "amount" in decision:
        print("Сумма:", decision["amount"], "₽")
    return input("Для подтверждения введите ДА; иначе нажмите Enter: ").strip().casefold() == "да"


def main():
    if not os.environ.get("COURSE_API_TOKEN", "").strip():
        os.environ["COURSE_API_TOKEN"] = getpass.getpass("Учебный API token (скрыт): ").strip()
    try:
        config = ModelConfig.from_env()
    except ValueError as error:
        print("Ошибка конфигурации:", error)
        return
    print("CourseShop Agent | Учебная база | /email — новая сессия; /exit — выход")
    print("Только учебные данные. HTTP не шифруется.")
    model = LLMClient(config)
    baseline = os.environ.get("COURSE_VARIANT", "improved") == "baseline"
    prompt = baseline_prompt() if baseline else improved_prompt()
    dispatcher = ToolDispatcher if baseline else ImprovedToolDispatcher
    agent = None

    def new_session():
        raw = input("Ваш email (можно оставить пустым): ").strip()
        email = normalize_email(raw)
        if raw and not email:
            print("Некорректный email; сессия без email.")
        return Agent(model, dispatcher(ShopDB(), email, approve), prompt)

    agent = new_session()
    while True:
        try:
            query = input("\nВы: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход.")
            break
        if query == "/exit":
            break
        if query == "/email":
            agent = new_session()
            continue
        if not query:
            continue
        if config.token in query:
            print("Не отправляйте API-ключ в чат.")
            continue
        result = agent.run(query)
        print("\nАгент:", result.answer)
        print(f"[{result.status}; {result.model_calls} LLM; {result.tool_calls} tools; "
              f"{result.total_tokens if result.total_tokens is not None else 'unknown'} tokens; "
              f"{result.elapsed_seconds:.2f} s]")
        append_run(ROOT / "results" / "chat_runs.jsonl", result, query=query, model=config.model)


if __name__ == "__main__":
    main()
