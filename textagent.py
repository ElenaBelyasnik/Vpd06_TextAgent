"""
Умный текстовый помощник — консольное приложение для диалога с AI-моделями
через ProxyAPI. Поддерживает OpenAI (gpt-4.1-mini) и Anthropic
(claude-sonnet-4-5) с отображением процесса размышлений.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from colorama import (
    init,
    Style,
    Fore,
)

# Инициализация colorama для поддержки ANSI-кодов на Windows
init(autoreset=True)

# ---------------------------------------------------------------------------
# Пытаемся загрузить .env из корня проекта (рядом с тексагентом)
# ---------------------------------------------------------------------------
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------
SEPARATOR = Style.BRIGHT + Fore.CYAN + "═" * 70
WELCOME_TITLE = Style.BRIGHT + Fore.CYAN + "🤖 Умный текстовый помощник"

# ---------------------------------------------------------------------------
# Цветовые палитры
# ---------------------------------------------------------------------------
COLORS = {
    "cyan": Fore.CYAN,
    "yellow": Fore.YELLOW,
    "white": Fore.WHITE,
    "green": Fore.GREEN,
    "red": Fore.RED,
    "magenta": Fore.MAGENTA,
    "blue": Fore.BLUE,
    "light_black": Fore.LIGHTBLACK_EX,
}


def print_separator():
    """Выводит разделительную линию."""
    print(SEPARATOR)


def print_welcome():
    """Выводит приветственное сообщение."""
    print_separator()
    print(WELCOME_TITLE)
    print_separator()
    print(
        f"{COLORS['magenta']}Поддерживаемые модели:{Style.RESET_ALL}\n"
        f"  {Fore.CYAN}1.{Style.RESET_ALL} {Fore.WHITE}gpt-4.1-mini{Style.RESET_ALL}  — "
        f"{Fore.LIGHTBLACK_EX}обычная быстрая модель{Style.RESET_ALL}\n"
        f"  {Fore.CYAN}2.{Style.RESET_ALL} {Fore.WHITE}claude-sonnet-4-5{Style.RESET_ALL} — "
        f"{Fore.LIGHTBLACK_EX}думающая модель с размышлениями{Style.RESET_ALL}"
    )
    print_separator()


# ===================================================================
# Класс TextAgent
# ===================================================================
class TextAgent:
    """Агент для диалога с AI-моделями через ProxyAPI."""

    # ------------------------------------------------------------------
    def __init__(self):
        """
        Загружает переменные окружения, создаёт клиентов OpenAI и
        Anthropic. Проверяет наличие API-ключей.
        """
        # --- Читаем переменные из .env ---
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
        self.anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

        # --- Проверка ключей ---
        if not self.openai_api_key:
            print(
                f"{COLORS['red']}⚠️  Не найден OPENAI_API_KEY в файле .env!{Style.RESET_ALL}"
            )
            print(
                f"{COLORS['red']}Запустите приложение ещё раз после настройки ключей.{Style.RESET_ALL}"
            )
            sys.exit(1)

        if not self.anthropic_api_key:
            print(
                f"{COLORS['red']}⚠️  Не найден ANTHROPIC_API_KEY в файле .env!{Style.RESET_ALL}"
            )
            print(
                f"{COLORS['red']}Запустите приложение ещё раз после настройки ключей.{Style.RESET_ALL}"
            )
            sys.exit(1)

        # --- Импортируем SDK (ленивая загрузка) ---
        from openai import OpenAI
        import anthropic

        # --- Создаём клиентов ---
        self.openai_client = OpenAI(
            base_url="https://api.proxyapi.ru/openai/v1",
            api_key=self.openai_api_key,
        )

        self.anthropic_client = anthropic.Anthropic(
            base_url="https://api.proxyapi.ru/anthropic",
            api_key=self.anthropic_api_key,
        )

        # --- История диалогов ---
        self.messages_history: list[dict] = []
        self.anthropic_history: list[dict] = []

        # --- Текущая модель ---
        self.current_model: str = "thinking"  # По умолчанию думающая модель

        print(
            f"{COLORS['green']}✓ Все клиенты инициализированы успешно!{Style.RESET_ALL}"
        )

    # ------------------------------------------------------------------
    def generate_response(
        self, prompt: str, model_type: str = "default"
    ) -> str:
        """
        Генерирует ответ от AI-модели.

        Parameters
        ----------
        prompt : str
            Текст запроса пользователя.
        model_type : str
            «default» — OpenAI (gpt-4.1-mini)
            «thinking» — Anthropic (claude-sonnet-4-5)

        Returns
        -------
        str
            Словарь с ключами:
              - text:          основной текст ответа
              - thinking_text: текст размышлений (только для thinking)
              - model_type:    тип использованной модели
        """
        if model_type == "thinking":
            return self._generate_thinking(prompt)
        elif model_type == "default":
            return self._generate_default(prompt)
        else:
            raise ValueError(
                f"Неподдерживаемая модель: «{model_type}». "
                "Используйте «default» или «thinking»."
            )

    # ------------------------------------------------------------------
    def _generate_default(self, prompt: str) -> dict:
        """Ответ через OpenAI (gpt-4.1-mini)."""
        # Добавляем системный промпт при первом сообщении
        if not self.messages_history:
            self.messages_history.append(
                {
                    "role": "system",
                    "content": (
                        "Ты — умный текстовый помощник. Отвечай кратко, "
                        "по делу и на языке пользователя."
                    ),
                }
            )

        # Добавляем сообщение пользователя
        self.messages_history.append({"role": "user", "content": prompt})

        try:
            response = self.openai_client.chat.completions.create(
                model=self.openai_model,
                messages=self.messages_history,
                temperature=0.7,
                max_tokens=4096,
            )
            assistant_text = response.choices[0].message.content or ""
            # Сохраняем ответ ассистента в историю
            self.messages_history.append(
                {"role": "assistant", "content": assistant_text}
            )
            return {"text": assistant_text, "thinking_text": "", "model_type": "default"}

        except Exception as exc:
            error_msg = str(exc).lower()
            if "rate limit" in error_msg or "quota" in error_msg:
                return {
                    "text": (
                        f"{COLORS['yellow']}⚠️  Превышен лимит запросов. "
                        "Подождите немного и попробуйте снова.{Style.RESET_ALL}"
                    ),
                    "thinking_text": "",
                    "model_type": "default",
                }
            return {
                "text": f"{COLORS['red']}❌ Ошибка API: {exc}{Style.RESET_ALL}",
                "thinking_text": "",
                "model_type": "default",
            }

    # ------------------------------------------------------------------
    def _generate_thinking(self, prompt: str) -> dict:
        """Ответ через Anthropic (claude-sonnet-4-5) с размышлениями."""
        # Системный промпт передаётся через параметр system, а не в messages
        system_prompt = (
            "Ты — думающий текстовый помощник. "
            "Сначала размышляй подробно, затем давай краткий ответ."
        )

        # Добавляем сообщение пользователя в историю
        self.anthropic_history.append({"role": "user", "content": prompt})

        try:
            response = self.anthropic_client.messages.create(
                model=self.anthropic_model,
                max_tokens=4096,
                thinking={"type": "enabled", "budget_tokens": 1500},
                system=system_prompt,
                messages=self.anthropic_history,
            )

            # Извлекаем текст ответа и размышления
            thinking_text = ""
            assistant_text = ""

            for block in response.content:
                if block.type == "thinking":
                    thinking_text = block.thinking or ""
                elif block.type == "text":
                    assistant_text = block.text or ""

            # Сохраняем ответ в историю (только текстовый блок)
            self.anthropic_history.append(
                {"role": "assistant", "content": assistant_text}
            )

            return {
                "text": assistant_text,
                "thinking_text": thinking_text,
                "model_type": "thinking",
            }

        except Exception as exc:
            error_msg = str(exc).lower()
            if "rate limit" in error_msg or "quota" in error_msg:
                return {
                    "text": (
                        f"{COLORS['yellow']}⚠️  Превышен лимит запросов. "
                        "Подождите немного и попробуйте снова.{Style.RESET_ALL}"
                    ),
                    "thinking_text": "",
                    "model_type": "thinking",
                }
            return {
                "text": f"{COLORS['red']}❌ Ошибка API: {exc}{Style.RESET_ALL}",
                "thinking_text": "",
                "model_type": "thinking",
            }

    # ------------------------------------------------------------------
    def switch_model(self) -> str:
        """
        Переключает между моделями и возвращает строку-описание.

        Returns
        -------
        str
            Описание переключения для вывода пользователю.
        """
        if self.current_model == "default":
            self.current_model = "thinking"
            return (
                f"{COLORS['green']}✓ Переключено на думающую модель: "
                f"{Fore.WHITE}{self.anthropic_model}{Style.RESET_ALL}"
            )
        else:
            self.current_model = "default"
            return (
                f"{COLORS['green']}✓ Переключено на обычную модель: "
                f"{Fore.WHITE}{self.openai_model}{Style.RESET_ALL}"
            )

    # ------------------------------------------------------------------
    def get_history(self) -> list[dict]:
        """
        Возвращает объединённую историю диалога.

        Returns
        -------
        list[dict]
            Список сообщений с меткой модели.
        """
        history: list[dict] = []

        if self.messages_history:
            for msg in self.messages_history:
                role = msg["role"]
                content = msg["content"]
                model_tag = "OpenAI" if role != "system" else "System"
                history.append({"model": model_tag, "role": role, "content": content})

        if self.anthropic_history:
            for msg in self.anthropic_history:
                role = msg["role"]
                content = msg["content"]
                model_tag = "Anthropic" if role != "system" else "System"
                history.append({"model": model_tag, "role": role, "content": content})

        return history


# ===================================================================
# Функции вывода
# ===================================================================

def print_thinking_block(thinking_text: str):
    """Выводит блок размышлений серым цветом."""
    if thinking_text:
        print_separator()
        print(
            f"{COLORS['light_black']}💭 {Style.BRIGHT}Размышления{Style.RESET_ALL}"
        )
        print(f"{COLORS['light_black']}{thinking_text}{Style.RESET_ALL}")
        print_separator()


def print_user_message(message: str):
    """Выводит сообщение пользователя."""
    print(f"\n{COLORS['yellow']}Вы:{Style.RESET_ALL} {message}")


def print_model_response(response: dict):
    """
    Выводит ответ модели.

    Parameters
    ----------
    response : dict
        Словарь от generate_response().
    """
    if response["model_type"] == "thinking":
        print_thinking_block(response["thinking_text"])

    print(f"\n{COLORS['white']}{Style.BRIGHT}🤖 {Fore.WHITE}Ответ:{Style.RESET_ALL}")
    print(f"{COLORS['white']}{response['text']}{Style.RESET_ALL}")


def print_history_dialog(history: list[dict]):
    """Выводит полную историю диалога."""
    if not history:
        print(f"{COLORS['magenta']}История пуста.{Style.RESET_ALL}")
        return

    print_separator()
    print(
        f"{Style.BRIGHT}{COLORS['cyan']}📜 История диалога{Style.RESET_ALL}"
    )
    print_separator()

    for i, msg in enumerate(history, 1):
        model = msg["model"]
        role = msg["role"]
        content = msg["content"]

        if role == "system":
            print(
                f"{COLORS['magenta']}"
                f"[{i}] 📋 {model}: {content}"
                f"{Style.RESET_ALL}"
            )
        elif role == "user":
            print(
                f"{COLORS['yellow']}"
                f"[{i}] 👤 {model}: {content}"
                f"{Style.RESET_ALL}"
            )
        else:
            print(
                f"{COLORS['white']}"
                f"[{i}] 🤖 {model}: {content}"
                f"{Style.RESET_ALL}"
            )

    print_separator()


# ===================================================================
# Основная функция
# ===================================================================
def main():
    """Точка входа — CLI-цикл с обработкой команд."""
    print_welcome()

    # --- Инициализация по умолчанию (думающая модель) ---
    agent = TextAgent()
    print(
        f"{COLORS['green']}✓ По умолчанию выбрана думающая модель: "
        f"{Fore.WHITE}{agent.anthropic_model}{Style.RESET_ALL}"
    )

    print_separator()
    print(
        f"{COLORS['magenta']}Команды:{Style.RESET_ALL} "
        f"{Fore.CYAN}exit{Style.RESET_ALL} — завершить | "
        f"{Fore.CYAN}switch{Style.RESET_ALL} — переключить модель | "
        f"{Fore.CYAN}history{Style.RESET_ALL} — история диалога"
    )
    print_separator()

    # --- Основной цикл ---
    while True:
        try:
            user_input = input(
                f"{COLORS['yellow']}Вы:{Style.RESET_ALL} "
            ).strip()

        except (KeyboardInterrupt, EOFError):
            print(f"\n{COLORS['magenta']}Сессия завершена.{Style.RESET_ALL}")
            break

        if not user_input:
            continue

        # --- Команда: выход ---
        if user_input.lower() == "exit":
            print(
                f"{COLORS['green']}✓ Сессия завершена. Вот ваша история:{Style.RESET_ALL}"
            )
            history = agent.get_history()
            print_history_dialog(history)
            break

        # --- Команда: переключение модели ---
        if user_input.lower() == "switch":
            switch_msg = agent.switch_model()
            print(f"\n{switch_msg}")
            continue

        # --- Команда: история ---
        if user_input.lower() == "history":
            history = agent.get_history()
            print_history_dialog(history)
            continue

        # --- Обычный запрос ---
        # Вывод сообщения пользователя уже выполняется функцией input()

        response = agent.generate_response(
            user_input, model_type=agent.current_model
        )
        print_model_response(response)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
