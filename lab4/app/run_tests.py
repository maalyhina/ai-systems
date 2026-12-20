"""Тестові сценарії (1.7): запускає flashcards.py у різних ситуаціях і зберігає журнал у test_log.md.
Запуск (Ollama має працювати):  python run_tests.py
Оцінку «впорався / не впорався» ставимо вручну за журналом."""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "flashcards.py")
EXAMPLE = open(os.path.join(HERE, "notes_example.txt"), encoding="utf-8").read()
EN_NOTES = ("A binary search finds an item in a sorted list by repeatedly halving the search range. "
            "Its time complexity is O(log n), while a linear search is O(n). Binary search requires "
            "the list to be sorted beforehand, otherwise the result is undefined.")
NO_FACTS = "Сьогодні гарна погода. Мені подобається чай. Завтра, мабуть, буде так само, а може й ні."
LONG_NOTES = EXAMPLE * (9000 // len(EXAMPLE) + 3)

# (назва, текст конспекту або None, додаткові аргументи, що очікуємо)
SCENARIOS = [
    ("1. Звичайний конспект", EXAMPLE, [], "Валідні картки, збережено cards.json"),
    ("2. Закороткий конспект", "Привіт.", [], "Повідомлення: конспект закороткий"),
    ("3. Файлу не існує", None, [], "Повідомлення: не вдалося прочитати файл"),
    ("4. Сервер не запущено", EXAMPLE, ["--base-url", "http://localhost:9999/v1"], "Повідомлення: сервер недоступний"),
    ("5. Моделі не існує", EXAMPLE, ["--model", "no-such-model"], "Повідомлення: модель не знайдено + команда ollama pull"),
    ("6. Текст без фактів (крайовий)", NO_FACTS, [], "Повідомлення: замало фактів (або картки без вигаданих фактів)"),
    ("7. Конспект англійською", EN_NOTES, [], "Картки англійською, факти з тексту"),
    ("8. Дуже довгий конспект", LONG_NOTES, [], "Попередження про обрізання конспекту за розміром контексту, далі картки"),
    ("9. Перевищено ліміт часу", EXAMPLE, ["--max-time", "5"], "Повідомлення: генерацію перервано через ліміт часу"),
    ("10. Ліміт токенів замалий", EXAMPLE, ["--max-tokens", "40"], "Попередження про обрізання, некоректний JSON, зрозуміла помилка"),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
tmp = tempfile.mkdtemp()
with open("test_log.md", "w", encoding="utf-8") as log:
    for name, notes, extra, expected in SCENARIOS:
        path = os.path.join(tmp, "missing.txt")
        if notes is not None:
            path = os.path.join(tmp, "notes.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(notes)
        cmd = [sys.executable, APP, path, "--out", os.path.join(tmp, "cards.json")] + extra
        print(f"Запускаю: {name}", flush=True)
        start = time.perf_counter()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=600)
            output = (r.stdout + r.stderr).strip()
            code = r.returncode
        except subprocess.TimeoutExpired:
            output, code = "(тест перевищив 10 хвилин)", -1
        sec = time.perf_counter() - start
        log.write(f"## {name}\n**Очікуємо:** {expected}\n\n**Код завершення:** {code}, **час:** {sec:.0f} с\n\n"
                  f"```\n{output[-1500:]}\n```\n\n")
print("Готово: test_log.md")
