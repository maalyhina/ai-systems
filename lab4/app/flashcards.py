#!/usr/bin/env python3
"""Генератор карток для повторення з конспекту (локальна модель, OpenAI-сумісний API).

Запуск: див. README.md
    python flashcards.py notes.txt                # картки з файлу
    python flashcards.py notes.txt -n 8 --quiz    # 8 карток + режим самоперевірки
"""
import argparse
import json
import re
import sys
import time

from openai import APIConnectionError, APITimeoutError, BadRequestError, NotFoundError, OpenAI

SYSTEM_PROMPT = (
    "Ти — помічник студента. З конспекту, який надасть користувач, зроби картки для повторення. "
    "Правила: використовуй ЛИШЕ факти з конспекту, нічого не вигадуй і не додавай від себе; питання коротке й конкретне, "
    "на нього можна відповісти з тексту; картки не повинні повторюватися; якщо фактів менше, ніж просять карток, зроби менше; "
    "якщо фактів для карток немає зовсім — поверни порожній масив []; "
    "відповідь — одне-два речення. "
    'Поверни ТІЛЬКИ JSON-масив без пояснень і без markdown: [{"q": "питання", "a": "відповідь"}, ...]. '
    "\nПриклад формату:\n"
    '[{"q": "Що таке квантизація?", "a": "Зменшення точності ваг моделі, щоб вона займала менше памʼяті."}]'
)


def parse_args():
    p = argparse.ArgumentParser(description="Картки для повторення з конспекту за допомогою локальної моделі.")
    p.add_argument("file", help="текстовий файл із конспектом (UTF-8)")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M", help="назва моделі на сервері")
    p.add_argument("-n", "--count", type=int, default=6, help="скільки карток зробити")
    p.add_argument("--temperature", type=float, default=0.3, help="низька: потрібні точні факти й валідний JSON")
    p.add_argument("--max-tokens", type=int, default=1200, help="ліміт відповіді, захист від зациклення")
    p.add_argument("--num-ctx", type=int, default=4096, help="довжина контексту (лише Ollama)")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--max-time", type=float, default=600,
                   help="загальний ліміт часу генерації, с (--timeout діє лише на паузи без даних)")
    p.add_argument("--no-reasoning", action="store_true",
                   help="вимкнути міркування для гібридних моделей (напр. qwen3:1.7b); для Instruct-моделей не потрібно")
    p.add_argument("--out", default="cards.json")
    p.add_argument("--quiz", action="store_true", help="після генерації — самоперевірка в терміналі")
    return p.parse_args()


def extract_json(text):
    """Дістає JSON-масив із відповіді (модель може обгорнути його в ```json ... ```)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        raise ValueError("у відповіді немає JSON-масиву")
    cards = json.loads(match.group(0))
    if cards == []:
        return []  # модель свідомо відповіла, що фактів замало
    cards = [c for c in cards if isinstance(c, dict) and c.get("q") and c.get("a")]
    if not cards:
        raise ValueError("масив має неправильну структуру")
    return cards


def language_hint(notes):
    """Мову карток задаємо явно: мала модель інакше відповідає мовою системного промпту."""
    letters = [c for c in notes if c.isalpha()]
    cyrillic = sum("\u0400" <= c <= "\u04ff" for c in letters)
    if letters and cyrillic / len(letters) < 0.3:
        return " Write the cards in English."
    return " Пиши картки українською."


def generate(client, args, notes, extra_hint=""):
    # options.num_ctx — довжина контексту для Ollama; reasoning_effort=none — без міркувань (за прапорцем)
    extra = {"options": {"num_ctx": args.num_ctx}}
    if args.no_reasoning:
        extra["reasoning_effort"] = "none"
    stream = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Зроби {args.count} карток.{language_hint(notes)}{extra_hint}\n\nКонспект:\n{notes}"},
        ],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stream=True,
        extra_body=extra,
    )
    text, finish = "", None
    started = time.perf_counter()
    print("Модель генерує (стрімінг):\n", flush=True)
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            text += choice.delta.content
            print(choice.delta.content, end="", flush=True)
        if time.perf_counter() - started > args.max_time:
            stream.close()
            raise TimeoutError
        finish = choice.finish_reason or finish
    print(f"\n\n[{time.perf_counter() - started:.1f} с]")
    if finish == "length":
        print("Увага: відповідь обрізано за ліміту --max-tokens; JSON може бути неповним.")
    return text


def quiz(cards):
    score = 0
    for i, c in enumerate(cards, 1):
        input(f"\n[{i}/{len(cards)}] {c['q']}\n(Enter — показати відповідь) ")
        print("Відповідь:", c["a"])
        if input("Знали? (y/n) ").strip().lower().startswith("y"):
            score += 1
    print(f"\nРезультат: {score}/{len(cards)}")


def main():
    args = parse_args()
    try:
        notes = open(args.file, encoding="utf-8").read().strip()
    except OSError as e:
        sys.exit(f"Не вдалося прочитати файл: {e}")
    if len(notes) < 50:
        sys.exit("Конспект закороткий — потрібно хоча б кілька речень.")
    # контекст (num_ctx) ділять промпт і відповідь; українська ≈ 1,8 символа на токен
    max_chars = int((args.num_ctx - args.max_tokens - 400) * 1.8)
    if len(notes) > max_chars:
        print(f"Увага: конспект завдовгий для контексту {args.num_ctx} токенів — використано перші {max_chars} символів.")
        notes = notes[:max_chars]

    client = OpenAI(base_url=args.base_url, api_key="local", timeout=args.timeout, max_retries=0)
    cards, hint = None, ""
    for attempt in (1, 2):  # одна повторна спроба, якщо модель повернула некоректний JSON
        try:
            raw = generate(client, args, notes, hint)
        except APIConnectionError:
            sys.exit(f"Сервер недоступний за адресою {args.base_url}. Запустіть Ollama (ollama serve) і перевірте адресу.")
        except APITimeoutError:
            sys.exit(f"Таймаут {args.timeout} с. Модель завелика для цього залізa або запит надто довгий; спробуйте меншу модель.")
        except TimeoutError:
            sys.exit(f"Генерація триває довше {args.max_time:.0f} с і її перервано. Спробуйте меншу модель або менший конспект.")
        except BadRequestError as e:
            sys.exit(f"Сервер відхилив запит (імовірно, не вміщається в контекст): {e}")
        except NotFoundError:
            sys.exit(f"Модель «{args.model}» не знайдено. Завантажте її: ollama pull {args.model}")
        try:
            cards = extract_json(raw)
            break
        except (ValueError, json.JSONDecodeError) as e:
            print(f"\nМодель повернула некоректну відповідь ({e}).")
            hint = " Відповідай ЛИШЕ валідним JSON-масивом, без жодного іншого тексту."
            if attempt == 1:
                print("Повторюю запит…")
    if cards is None:
        sys.exit("Не вдалося отримати коректні картки. Спробуйте зменшити конспект або змінити модель.")

    if cards == []:
        sys.exit("У конспекті замало фактів для карток. Додайте більше тексту.")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False, indent=2)
    print(f"\nГотово: {len(cards)} карток збережено у {args.out}")
    if args.quiz:
        quiz(cards)


if __name__ == "__main__":
    main()
