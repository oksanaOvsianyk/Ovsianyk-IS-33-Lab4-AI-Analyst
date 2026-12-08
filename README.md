# 🤖 AI-асистент продуктового аналітика

**Лабораторна робота №4** з курсу «Методи та інструменти продуктової аналітики» · Овсяник Оксана, ІС-33, КПІ

Python-інструмент, який забирає на себе рутинні 80% роботи аналітика: перевіряє якість даних, пропонує гіпотези з цифрами, відповідає на питання природною мовою готовим Pandas-кодом, пояснює просідання метрик по сегментах і пише короткий підсумок для керівника. Він поєднує **Pandas** і **LLM (Google Gemini API)** за одним правилом: **усі числа рахує Pandas, а LLM лише інтерпретує готові факти**. Кожна відповідь моделі приходить як JSON, і всі числа в ній автоматично звіряються з даними. Так непідтверджені («вигадані») значення одразу помітні.

Формат — Jupyter Notebook ([`demo.ipynb`](demo.ipynb)) з бібліотекою функцій-помічників ([`analyst_assistant.py`](analyst_assistant.py)). Ноутбук запускається в Google Colab або локально.

> **Демо з результатами:** [`demo.ipynb`](demo.ipynb). Виконаний ноутбук з усіма відповідями моделі GitHub показує прямо в браузері. Скріншоти — в [`screenshots/`](screenshots/).

## Реалізовані функції

| # | Функція | Вхід → вихід | Роль LLM |
|---|---|---|---|
| 1 | `auto_eda(df, name, llm)` | DataFrame → проблеми якості (колонка, доказ, серйозність, як виправити), ключові спостереження, готовність до аналізу | інтерпретує профіль, порахований `profile_dataframe()` |
| 2 | `suggest_hypotheses(data, llm, n)` | 3 таблиці → 7 гіпотез з посиланнями на пронумеровані факти F1…F12 і планом перевірки | формулює гіпотези; код перевіряє, що посилання на факти існують |
| 3 | `ask(question, data, llm)` | питання природною мовою → **видимий Pandas-код** → результат → пояснення | генерує код, виправляє його після помилки, пояснює результат |
| 4 | `explain_metric_change(data, llm, metric, period_a, period_b)` | метрика і два періоди → розклад зміни на *rate* і *mix* ефекти по каналах, платформах і країнах → гіпотеза причини | інтерпретує розклад, порахований `decompose_change()` |
| 5 | `executive_summary(metrics, llm, audience)` | словник метрик → заголовок, що сталося, чому важливо, наступні кроки з власниками | пише текст |
| 6 | `verify_numbers(text, facts)` — **власна функція** | текст LLM + факти → список непідтверджених чисел | — (чистий Python, захист від галюцинацій) |

### Захисні механізми
- **JSON mode** (`response_mime_type="application/json"`) і схема відповіді в кожному промпті.
- **Детектор галюцинацій** `verify_numbers`. Враховує відсотки, точність округлення, різницю, відношення й відносну зміну для пар «до/після». Чесно виміряний false accept rate є в демо (розділ 6).
- **Безпечне виконання коду** для NL→Pandas: AST-перевірка (без `import`, `open`/`exec`/`eval`, dunder-атрибутів, запису файлів), обмежені builtins, робота на копіях таблиць.
- **Self-correction:** якщо згенерований код падає, помилка повертається моделі на виправлення (до 2 спроб).
- **Крайні випадки:** порожня таблиця, порожнє питання, питання не про дані (`can_answer=false`), періоди без даних, недоступна модель (автоматичний перехід на запасну), ліміти API (повтор із паузою на 429/503).

## Датасет

Дані мобільного підписочного застосунку (з Лаби 2), 3 таблиці, **~46 тис. рядків**:

| Таблиця | Рядків | Колонки |
|---|---|---|
| `users` | ~4 000 | user_id, registration_date, country, platform, marketing_channel |
| `events` | ~42 000 | user_id, event_name (registration, open_app, view_content, start_trial, purchase, cancel_subscription), event_timestamp, event_params |
| `subscriptions` | ~320 | subscription_id, user_id, start_date, end_date, amount, currency, plan_type |

- `data/raw/` — сирі файли з реальними проблемами (змішані формати дат, `iOS`/`ios`/`IOS`, суми з комою, дублікати). На них демонструється `auto_eda`.
- `data/clean/` — очищені в Лабі 2, для аналітичних функцій.

## Приклад використання

```python
import analyst_assistant as aa

llm = aa.GeminiLLM(api_key="...")          # або змінна середовища GEMINI_API_KEY
data = aa.load_data("data/clean")

r = aa.ask("Топ-5 країн за кількістю покупців", data, llm)
print(r.llm["code"])      # згенерований Pandas-код — видно логіку
r.extra["result"]         # результат виконання (DataFrame)
print(r.llm["answer"])    # пояснення
print(r.check)            # {'checked': 3, 'unverified': [], 'ok': True}

an = aa.explain_metric_change(data, llm, "trial_conversion",
                              ("2026-03-01", "2026-05-31"), ("2026-06-01", "2026-08-05"))
an.extra["breakdown"]["marketing_channel"]   # внесок кожного каналу (rate / mix, п.п.)
an.llm["main_hypothesis"]
```

<!--RESULTS-->

## Як запустити

### Варіант A — Google Colab (рекомендовано, нічого не встановлювати)
1. Отримайте безкоштовний API-ключ Gemini: https://aistudio.google.com/apikey → **Create API key** (банківська картка не потрібна).
2. Відкрийте ноутбук у Colab: https://colab.research.google.com/github/oksanaOvsianyk/Ovsianyk-IS-33-Lab4-AI-Analyst/blob/main/demo.ipynb
3. Ліворуч натисніть 🔑 **Secrets** → **Add new secret**: Name `GEMINI_API_KEY`, Value — ваш ключ. Увімкніть «Notebook access».
4. **Runtime → Run all.** Перша клітинка сама клонує репозиторій і встановить `google-genai`. Повний прогін займає ~2–3 хвилини (≈18 викликів API, у межах безкоштовного ліміту).

### Варіант B — локально
```bash
git clone https://github.com/oksanaOvsianyk/Ovsianyk-IS-33-Lab4-AI-Analyst
cd Ovsianyk-IS-33-Lab4-AI-Analyst
pip install -r requirements.txt
export GEMINI_API_KEY="ваш_ключ"        # Windows PowerShell: $env:GEMINI_API_KEY="ваш_ключ"
jupyter notebook demo.ipynb
```
Модель за замовчуванням — `gemini-flash-latest`, далі запасні `gemini-2.5-flash` і `gemini-2.0-flash`. Іншу можна задати так: `aa.GeminiLLM(model="...")`.

### Тести (без API-ключа)
```bash
python -m pytest -q tests/
```
17 офлайн-тестів із підробленою LLM (`FakeLLM`). Вони перевіряють:
- розрахунки воронки;
- що розклад rate+mix у сумі дорівнює загальній зміні;
- виявлення проблем сирих даних;
- блокування небезпечного коду;
- self-correction;
- крайні випадки;
- що `verify_numbers` ловить вигадане число.

## Структура репозиторію
```
analyst_assistant.py   # бібліотека: LLM-клієнт, 5 AI-функцій, verify_numbers, безпечне виконання коду
prompts.py             # усі промпти
prompts.md             # документація промптів: структура, ітерації, чому так
demo.ipynb             # демонстрація на реальних даних (з виводами)
data/raw, data/clean   # датасет
tests/test_offline.py  # тести без API
screenshots/           # скріншоти роботи
requirements.txt
```

## Технології
Python 3.10+, **pandas**, **numpy**, **matplotlib**, **google-genai** (Gemini API, JSON mode), `ast` (статичний аналіз згенерованого коду), **pytest**, Jupyter / Google Colab.

## Обмеження
- `verify_numbers` — фільтр, а не гарантія. На великих наборах фактів (сотні чисел) випадкове число може збігтися з якимось фактом (~30–40% на розкладі аномалії; ~5% для executive summary). Тому критичні числа в довгих звітах варто перевіряти вручну. Детальніше — в [`prompts.md`](prompts.md).
- NL→Pandas виконує згенерований код локально. AST-перевірка блокує очевидно небезпечні конструкції, але це не повноцінна пісочниця: інструмент призначений для власних даних аналітика, а не для публічного сервісу.
- Відповіді LLM недетерміновані: повторний запуск дає інші формулювання. Числа при цьому однакові, бо їх рахує Pandas.
