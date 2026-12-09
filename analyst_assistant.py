"""
analyst_assistant.py — AI-асистент продуктового аналітика (Pandas + Gemini API).

Принцип: усі числа рахує Pandas, LLM лише інтерпретує готові факти й пише текст.
Кожна відповідь LLM — це JSON, а числа в ній програмно звіряються з фактами (verify_numbers).

Функції:
    auto_eda(df, name)                   — автоматичний EDA + інтерпретація якості даних
    suggest_hypotheses(data)             — 5–10 гіпотез, кожна з посиланнями на факти
    ask(question, data)                  — питання природною мовою -> видимий Pandas-код -> результат
    explain_metric_change(data, ...)     — розклад зміни метрики по сегментах + гіпотеза причини
    executive_summary(metrics)           — короткий текст для стейкхолдера
    verify_numbers(text, facts)          — власна функція: перевірка чисел у відповідях LLM на галюцинації
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import prompts as P

DEFAULT_MODELS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]


# ---------------------------------------------------------------------------
# 1. LLM-клієнт
# ---------------------------------------------------------------------------
class GeminiLLM:
    """Тонка обгортка над google-genai: JSON-режим, низька температура, ретраї на 429/503."""

    def __init__(self, api_key: str | None = None, model: str | None = None, temperature: float = 0.2):
        from google import genai  # імпорт тут, щоб модуль працював і без SDK (тести з FakeLLM)

        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Не задано GEMINI_API_KEY. Отримати ключ: https://aistudio.google.com/apikey")
        self.client = genai.Client(api_key=api_key)
        self.models = [model] if model else list(DEFAULT_MODELS)
        self.temperature = temperature
        self.model = None
        self.calls = 0
        self.retries = 0

    def complete_json(self, system: str, user: str, retries: int = 4) -> dict:
        from google.genai import types

        last_err = None
        for model in ([self.model] if self.model else self.models):
            for attempt in range(retries):
                try:
                    resp = self.client.models.generate_content(
                        model=model,
                        contents=user,
                        config=types.GenerateContentConfig(
                            system_instruction=system,
                            temperature=self.temperature,
                            response_mime_type="application/json",
                        ),
                    )
                    self.model = model
                    self.calls += 1
                    return parse_json(resp.text)
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    msg = str(e)
                    if "404" in msg or "not found" in msg.lower():
                        break  # модель недоступна — пробуємо наступну зі списку
                    if any(c in msg for c in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                        wait = min(60, 8 * (attempt + 1))
                        self.retries += 1
                        print(f"⏳ {model}: ліміт/перевантаження API, повтор через {wait} с")
                        time.sleep(wait)
                        continue
                    raise
        raise RuntimeError(f"LLM недоступна: {last_err}")


def parse_json(text: str) -> dict:
    """Дістає JSON навіть якщо модель обгорнула його в ```json ... ```."""
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


# ---------------------------------------------------------------------------
# 2. Дані
# ---------------------------------------------------------------------------
def load_data(folder: str = "data/clean") -> dict[str, pd.DataFrame]:
    """Завантажує очищені таблиці (users, events, subscriptions) з правильними типами дат."""
    users = pd.read_csv(f"{folder}/users.csv", parse_dates=["registration_date"])
    events = pd.read_csv(f"{folder}/events.csv", parse_dates=["event_timestamp"])
    subs = pd.read_csv(f"{folder}/subscriptions.csv", parse_dates=["start_date", "end_date"])
    events = events[events.get("user_known", True) == True].drop(columns=["user_known"], errors="ignore")  # noqa: E712
    subs = subs[subs.get("user_known", True) == True].drop(columns=["user_known"], errors="ignore")  # noqa: E712
    return {"users": users, "events": events, "subscriptions": subs}


def user_funnel(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Одна строка на користувача: сегменти + чи дійшов до trial / purchase."""
    users, events = data["users"], data["events"]
    flags = (
        events[events["event_name"].isin(["start_trial", "purchase"])]
        .assign(v=1)
        .pivot_table(index="user_id", columns="event_name", values="v", aggfunc="max")
        .reindex(columns=["start_trial", "purchase"])
    )
    f = users.merge(flags, left_on="user_id", right_index=True, how="left")
    f["trial"] = f["start_trial"].fillna(0).astype(int)
    f["purchase"] = f["purchase"].fillna(0).astype(int)
    f["reg_week"] = f["registration_date"].dt.to_period("W").dt.start_time
    f["reg_month"] = f["registration_date"].dt.to_period("M").astype(str)
    return f.drop(columns=["start_trial"])


# ---------------------------------------------------------------------------
# 3. Перевірка чисел (власна функція №6) — захист від галюцинацій
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"(?<![\w.])[-−]?\d[\d\s ]*(?:[.,]\d+)?\s?%?")
_NUM_RE_STRICT = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)?%?")


def _extract_numbers(text: str, strict: bool = False) -> list[tuple[str, float, bool]]:
    """strict=True — без пробілів усередині числа (для фактів: таблиці, де числа розділені пробілами)."""
    out = []
    for m in (_NUM_RE_STRICT if strict else _NUM_RE).finditer(text):
        raw = m.group(0).strip()
        is_pct = raw.endswith("%")
        s = raw.rstrip("%").replace(" ", "").replace(" ", "").replace(",", ".").replace("−", "-")
        try:
            out.append((raw, float(s), is_pct))
        except ValueError:
            pass
    return out


def _collect_fact_numbers(obj, acc: list[float]) -> list[float]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):  # ключі теж можуть бути даними: top_values {'8,99': 10}
                acc.extend(x for _, x, _ in _extract_numbers(k, strict=True))
            _collect_fact_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_fact_numbers(v, acc)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        if not (isinstance(obj, float) and math.isnan(obj)):
            acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(v for _, v, _ in _extract_numbers(obj, strict=True))
    return acc


_PAIR_SUFFIXES = [("_a", "_b"), ("before", "after"), ("_before", "_after")]


def _numeric_groups(obj, groups: list[list[float]]) -> list[list[float]]:
    """Пари чисел, між якими дозволені похідні (різниця/відношення): «до/після» (x_a/x_b, before/after)
    і числа маленьких словників (≤ 4 числа). Обмеження потрібне, бо попарні похідні з сотень чисел
    покривають майже будь-яке значення і детектор перестає ловити вигадки."""
    if isinstance(obj, dict):
        nums = {k: float(v) for k, v in obj.items()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                and not (isinstance(v, float) and math.isnan(v))}
        if 2 <= len(nums) <= 4:
            groups.append(list(nums.values()))
        else:
            for k, v in nums.items():
                for sa, sb in _PAIR_SUFFIXES:
                    if k.endswith(sa):
                        k2 = k[: len(k) - len(sa)] + sb
                        if k2 in nums:
                            groups.append([v, nums[k2]])
        for v in obj.values():
            _numeric_groups(v, groups)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numeric_groups(v, groups)
    return groups


def verify_numbers(text: str, facts, ignore_small_ints: int = 10) -> dict:
    """Знаходить у тексті LLM числа, яких немає у фактах.

    Число підтверджене, якщо воно збігається з числом у фактах (з точністю до округлення; частки
    0–1 також порівнюються як відсотки), або є різницею/відношенням двох чисел з ОДНОГО запису
    (наприклад, conv_a і conv_b одного сегмента: «впала на 15.3 п.п.», «у 3 рази»).
    Малі цілі (≤ ignore_small_ints) і роки не перевіряються — це нумерація, «7 днів», «2026».
    """
    if isinstance(facts, str):
        base = [v for _, v, _ in _extract_numbers(facts, strict=True)]
        groups = []
    else:
        base = _collect_fact_numbers(facts, [])
        groups = _numeric_groups(facts, [])
    cand = set(round(x, 6) for x in base)
    cand |= {round(x * 100, 6) for x in cand if abs(x) <= 1.0}
    derived = set()
    for g in groups:
        g = g[:40]
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                derived.add(round(abs(a - b), 6))
                if a and b:
                    derived.add(round(abs(a / b), 6))
                    derived.add(round(abs(b / a), 6))
                    derived.add(round(abs(b / a - 1) * 100, 6))  # відносна зміна, %
                    derived.add(round(abs(a / b - 1) * 100, 6))
    direct = np.array(sorted(cand)) if cand else np.array([])
    deriv = np.array(sorted(derived)) if derived else np.array([])

    def close(pool, v, abs_tol):
        if pool.size == 0:
            return False
        return bool(np.any(np.abs(pool - v) <= abs_tol))

    def ok(v: float, tol_of) -> bool:
        v = abs(v)
        return close(np.abs(direct), v, tol_of(v)) or close(deriv, v, tol_of(v))

    def tokens(raw, v, is_pct):
        """'1 344' може бути тисячами, а '305 207 107' — трьома окремими числами.
        Якщо злите число не підтверджується, перевіряємо частини окремо."""
        yield raw, v, is_pct
        parts = re.split(r"[\s\u00a0]+", raw.rstrip("%").strip())
        if len(parts) > 1:
            for p in parts:
                p2 = p.replace(",", ".").replace("−", "-")
                try:
                    yield p + ("%" if is_pct else ""), float(p2), is_pct
                except ValueError:
                    pass

    def check_one(raw, v, is_pct):
        digits = raw.rstrip("%").strip().replace(",", ".")
        dec = len(digits.split(".")[1]) if "." in digits else 0
        # допуск = половина останнього розряду, як записано в тексті (12.4 -> ±0.05, 12 -> ±0.5)
        tol_of = (lambda _v, d=dec: 0.5 * 10 ** (-d) + 1e-9)
        if not is_pct and float(v).is_integer() and abs(v) <= ignore_small_ints:
            return None
        if 2020 <= v <= 2030 and not is_pct:  # роки
            return None
        return ok(v, tol_of)

    checked, unverified = 0, []
    for raw, v, is_pct in _extract_numbers(text):
        toks = list(tokens(raw, v, is_pct))
        whole = check_one(*toks[0])
        if whole is None:
            continue
        if whole:
            checked += 1
            continue
        if len(toks) == 1:
            checked += 1
            unverified.append(raw)
            continue
        for t in toks[1:]:
            r = check_one(*t)
            if r is None:
                continue
            checked += 1
            if not r:
                unverified.append(t[0])
    return {"checked": checked, "unverified": unverified, "ok": not unverified}


def _flatten_text(obj) -> str:
    if isinstance(obj, dict):
        return " \n".join(_flatten_text(v) for v in obj.values())
    if isinstance(obj, list):
        return " \n".join(_flatten_text(v) for v in obj)
    return str(obj) if isinstance(obj, str) else ""


@dataclass
class AIResult:
    """Результат будь-якої AI-функції: факти (порахував Pandas) + відповідь LLM + перевірка чисел."""
    facts: dict
    llm: dict
    check: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def show(self):
        """Гарний друк для ноутбука."""
        flag = "✅ усі числа підтверджено даними" if self.check.get("ok") else \
            f"⚠️ не підтверджено: {self.check.get('unverified')}"
        print(f"[перевірка чисел: {self.check.get('checked', 0)} шт., {flag}]\n")
        print(json.dumps(self.llm, ensure_ascii=False, indent=2))


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else round(float(o), 4)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ---------------------------------------------------------------------------
# 4. Функція 1 — Auto EDA
# ---------------------------------------------------------------------------
_DATE_PATTERNS = {
    "YYYY-MM-DD": r"^\d{4}-\d{2}-\d{2}",
    "DD.MM.YYYY": r"^\d{2}\.\d{2}\.\d{4}",
    "YYYY/MM/DD": r"^\d{4}/\d{2}/\d{2}",
    "MM/DD/YYYY": r"^\d{2}/\d{2}/\d{4}",
}


def profile_dataframe(df: pd.DataFrame, max_cols: int = 40) -> dict:
    """Числовий профіль таблиці — все рахує Pandas."""
    if df is None or df.empty:
        return {"rows": 0, "columns": 0, "empty": True}
    prof = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "full_duplicate_rows": int(df.duplicated().sum()),
        "columns_profile": [],
    }
    for col in list(df.columns)[:max_cols]:
        s = df[col]
        c = {
            "name": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean()) * 100, 2),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.dropna()
            if len(d):
                q1, q3 = d.quantile([0.25, 0.75])
                iqr = q3 - q1
                out = d[(d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr)]
                c.update(min=float(d.min()), median=float(d.median()), mean=round(float(d.mean()), 4),
                         max=float(d.max()), negative=int((d < 0).sum()), zeros=int((d == 0).sum()),
                         iqr_outliers=int(len(out)))
        elif pd.api.types.is_datetime64_any_dtype(s):
            d = s.dropna()
            if len(d):
                c.update(min=d.min().strftime("%Y-%m-%d"), max=d.max().strftime("%Y-%m-%d"))
        else:
            d = s.dropna().astype(str)
            vc = d.value_counts()
            c["top_values"] = {k: int(v) for k, v in vc.head(8).items()}
            # підозра на дати у тексті: які формати змішано
            fmts = {name: int(d.str.match(p).sum()) for name, p in _DATE_PATTERNS.items()}
            fmts = {k: v for k, v in fmts.items() if v}
            if fmts:
                c["date_formats_found"] = fmts
            else:
                stripped = d.str.strip()
                lowered = stripped.str.lower()
                c["values_with_extra_spaces"] = int((d != stripped).sum())
                c["case_variants_groups"] = int((stripped.groupby(lowered).nunique() > 1).sum())
                # числа, записані як текст (наприклад '8,99')
                looks_num = stripped.str.match(r"^-?\d+([.,]\d+)?$")
                if looks_num.mean() > 0.8:
                    c["numeric_as_text"] = True
                    c["comma_decimal"] = int(stripped.str.contains(",", regex=False).sum())
        prof["columns_profile"].append(c)
    return prof


def auto_eda(df: pd.DataFrame, name: str, llm) -> AIResult:
    facts = _jsonable({"table": name, **profile_dataframe(df)})
    if facts.get("empty"):
        return AIResult(facts, {"summary": f"Таблиця «{name}» порожня — аналізувати нічого.",
                                "quality_issues": [], "key_observations": [], "next_steps": []},
                        {"checked": 0, "unverified": [], "ok": True})
    out = llm.complete_json(P.EDA_SYSTEM, P.EDA_USER.format(facts=json.dumps(facts, ensure_ascii=False)))
    return AIResult(facts, out, verify_numbers(_flatten_text(out), facts))


# ---------------------------------------------------------------------------
# 5. Функція 2 — Генерація гіпотез
# ---------------------------------------------------------------------------
def compute_fact_sheet(data: dict[str, pd.DataFrame]) -> list[dict]:
    """Набір пронумерованих фактів, на які LLM має посилатися (F1, F2, ...)."""
    f = user_funnel(data)
    ev, subs = data["events"], data["subscriptions"]
    facts: list[dict] = []

    def add(desc, value):
        facts.append({"id": f"F{len(facts) + 1}", "fact": desc, "value": _jsonable(value)})

    add("Кількість користувачів, період реєстрацій",
        {"users": len(f), "from": f.registration_date.min(), "to": f.registration_date.max()})
    add("Загальна конверсія реєстрація→trial та реєстрація→purchase, %",
        {"trial_pct": round(f.trial.mean() * 100, 1), "purchase_pct": round(f.purchase.mean() * 100, 1)})
    for dim in ["marketing_channel", "platform", "country"]:
        g = f.groupby(dim).agg(users=("user_id", "size"), trial_pct=("trial", "mean"), purchase_pct=("purchase", "mean"))
        g = g[g.users >= 50]
        g[["trial_pct", "purchase_pct"]] = (g[["trial_pct", "purchase_pct"]] * 100).round(1)
        add(f"Конверсія за сегментом {dim} (сегменти ≥50 користувачів)", g.sort_values("users", ascending=False).to_dict("index"))
    m = f.groupby("reg_month").agg(users=("user_id", "size"), trial_pct=("trial", "mean"), purchase_pct=("purchase", "mean"))
    m[["trial_pct", "purchase_pct"]] = (m[["trial_pct", "purchase_pct"]] * 100).round(1)
    add("Реєстрації та конверсія за місяцем реєстрації", m.to_dict("index"))
    mix = pd.crosstab(f.reg_month, f.marketing_channel, normalize="index").mul(100).round(1)
    add("Частка каналів у реєстраціях за місяцем, %", mix.to_dict("index"))
    # retention: частка користувачів з open_app на 1–7 день після реєстрації
    opens = ev[ev.event_name == "open_app"][["user_id", "event_timestamp"]].merge(f[["user_id", "registration_date", "reg_month"]], on="user_id")
    opens["day"] = (opens.event_timestamp.dt.normalize() - opens.registration_date).dt.days
    w1 = opens[(opens.day >= 1) & (opens.day <= 7)].groupby("reg_month").user_id.nunique()
    ret = (w1 / f.groupby("reg_month").user_id.size() * 100).round(1)
    add("Retention тижня 1 (open_app на 1–7 день), % за місяцем реєстрації", ret.dropna().to_dict())
    wd = ev.groupby(ev.event_timestamp.dt.day_name()).size()
    add("Кількість подій за днем тижня", wd.to_dict())
    vs = subs[subs.amount_valid]
    add("Підписки: кількість, виручка, частка річних, невалідні суми",
        {"subs": len(subs), "revenue_usd": round(vs.amount.sum(), 2),
         "annual_share_pct": round((vs.plan_type == "annual").mean() * 100, 1),
         "invalid_amount_rows": int((~subs.amount_valid).sum())})
    content = ev[ev.event_name == "view_content"].event_params.value_counts(normalize=True).mul(100).round(1)
    add("Структура переглядів контенту, %", content.to_dict())
    return facts


def suggest_hypotheses(data: dict[str, pd.DataFrame], llm, n: int = 7) -> AIResult:
    facts = compute_fact_sheet(data)
    out = llm.complete_json(P.HYP_SYSTEM, P.HYP_USER.format(n=n, facts=json.dumps(facts, ensure_ascii=False)))
    ids = {x["id"] for x in facts}
    bad_refs = []
    for h in out.get("hypotheses", []):
        refs = h.get("evidence_fact_ids", [])
        h["refs_valid"] = bool(refs) and all(r in ids for r in refs)
        if not h["refs_valid"]:
            bad_refs.append(h.get("title"))
    check = verify_numbers(_flatten_text(out), facts)
    check["hypotheses_without_valid_evidence"] = bad_refs
    check["ok"] = check["ok"] and not bad_refs
    return AIResult({"facts": facts}, out, check)


# ---------------------------------------------------------------------------
# 6. Функція 3 — Natural Language -> Pandas
# ---------------------------------------------------------------------------
_FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
                    "getattr", "setattr", "delattr", "vars", "breakpoint", "exit", "quit"}
_FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_json", "system", "popen", "remove", "unlink"}


def check_code_safety(code: str) -> None:
    """Статична перевірка згенерованого коду перед виконанням (без import, файлів, dunder)."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Код містить import — заборонено")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"Заборонений виклик: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _FORBIDDEN_ATTRS):
            raise ValueError(f"Заборонений атрибут: {node.attr}")


def describe_schema(data: dict[str, pd.DataFrame]) -> str:
    lines = []
    for name, df in data.items():
        cols = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
        lines.append(f"- {name} [{len(df)} рядків]: {cols}")
        lines.append(f"  приклад: {df.head(2).to_dict('records')}")
    return "\n".join(lines)


def run_code(code: str, data: dict[str, pd.DataFrame]):
    check_code_safety(code)
    safe_builtins = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                     for k in ["len", "range", "min", "max", "sum", "abs", "round", "sorted", "list", "dict",
                               "set", "tuple", "zip", "enumerate", "int", "float", "str", "bool", "print", "any", "all"]}
    ns = {"pd": pd, "np": np, **{k: v.copy() for k, v in data.items()}}
    exec(compile(code, "<llm_code>", "exec"), {"__builtins__": safe_builtins}, ns)  # noqa: S102
    if "result" not in ns:
        raise ValueError("Код не створив змінну result")
    return ns["result"]


def ask(question: str, data: dict[str, pd.DataFrame], llm, max_fix_attempts: int = 2) -> AIResult:
    """Питання природною мовою -> Pandas-код (видимий) -> виконання -> відповідь.
    Якщо код падає, помилка повертається LLM для виправлення (self-correction)."""
    if not question or not question.strip():
        return AIResult({}, {"can_answer": False, "reason": "Порожнє питання"}, {"ok": True, "checked": 0, "unverified": []})
    schema = describe_schema(data)
    msg = P.NL2PD_USER.format(schema=schema, question=question)
    out = llm.complete_json(P.NL2PD_SYSTEM, msg)
    history = []
    if not out.get("can_answer", True):
        return AIResult({"schema": schema}, out, {"ok": True, "checked": 0, "unverified": []})
    for attempt in range(max_fix_attempts + 1):
        code = out.get("code", "")
        try:
            result = run_code(code, data)
            empty = (isinstance(result, (pd.DataFrame, pd.Series)) and result.empty)
            if empty and attempt < max_fix_attempts:
                # порожній результат на непорожніх даних — найчастіше помилка фільтра, а не відповідь
                raise ValueError("Результат порожній. Найімовірніше, фільтр нічого не знайшов через "
                                 "невідповідність типів (Period/datetime проти рядка) або регістру значень. "
                                 "Перевір умови фільтрації.")
            break
        except Exception as e:  # noqa: BLE001
            history.append({"code": code, "error": f"{type(e).__name__}: {e}"})
            if attempt == max_fix_attempts:
                return AIResult({"schema": schema}, out, {"ok": False, "checked": 0, "unverified": [], "error": str(e)},
                                {"attempts": history})
            out = llm.complete_json(P.NL2PD_SYSTEM, P.NL2PD_FIX.format(schema=schema, question=question, code=code, error=history[-1]["error"]))
    if isinstance(result, pd.Series):
        result = result.to_frame()
    preview = result.head(20) if isinstance(result, pd.DataFrame) else result
    preview_txt = preview.to_string() if isinstance(preview, pd.DataFrame) else str(preview)
    answer = llm.complete_json(P.NL2PD_ANSWER_SYSTEM, P.NL2PD_ANSWER_USER.format(question=question, code=out["code"], result=preview_txt))
    llm_out = {"code": out["code"], "explanation": out.get("explanation", ""), **answer}
    return AIResult({"result": preview_txt}, llm_out, verify_numbers(answer.get("answer", ""), preview_txt),
                    {"result": result, "attempts": history})


# ---------------------------------------------------------------------------
# 7. Функція 4 — Пояснення зміни метрики
# ---------------------------------------------------------------------------
METRICS = {
    "trial_conversion": ("trial", "Конверсія реєстрація→trial"),
    "purchase_conversion": ("purchase", "Конверсія реєстрація→purchase"),
}


def decompose_change(f: pd.DataFrame, flag: str, dim: str, a_mask, b_mask) -> pd.DataFrame:
    """Розкладає зміну конверсії між періодами A і B на внески сегментів:
    rate effect = зміна конверсії всередині сегмента; mix effect = зміна частки сегмента."""
    A = f[a_mask].groupby(dim).agg(users_a=("user_id", "size"), conv_a=(flag, "mean"))
    B = f[b_mask].groupby(dim).agg(users_b=("user_id", "size"), conv_b=(flag, "mean"))
    t = A.join(B, how="outer").fillna(0)
    t["share_a"] = t.users_a / t.users_a.sum()
    t["share_b"] = t.users_b / t.users_b.sum()
    t["rate_effect_pp"] = ((t.conv_b - t.conv_a) * (t.share_a + t.share_b) / 2) * 100
    t["mix_effect_pp"] = ((t.share_b - t.share_a) * (t.conv_a + t.conv_b) / 2) * 100
    t["total_effect_pp"] = t.rate_effect_pp + t.mix_effect_pp
    t[["conv_a", "conv_b"]] = (t[["conv_a", "conv_b"]] * 100).round(2)
    t[["share_a", "share_b"]] = (t[["share_a", "share_b"]] * 100).round(1)
    t[["rate_effect_pp", "mix_effect_pp", "total_effect_pp"]] = t[["rate_effect_pp", "mix_effect_pp", "total_effect_pp"]].round(2)
    return t.sort_values("total_effect_pp")


def explain_metric_change(data, llm, metric: str = "trial_conversion",
                          period_a: tuple[str, str] = ("2026-03-01", "2026-05-31"),
                          period_b: tuple[str, str] = ("2026-06-01", "2026-08-05"),
                          dims=("marketing_channel", "platform", "country")) -> AIResult:
    if metric not in METRICS:
        raise ValueError(f"Невідома метрика {metric}. Доступні: {list(METRICS)}")
    flag, label = METRICS[metric]
    f = user_funnel(data)
    a = f.registration_date.between(*period_a)
    b = f.registration_date.between(*period_b)
    if a.sum() == 0 or b.sum() == 0:
        raise ValueError("В одному з періодів немає реєстрацій — перевірте дати")
    total_a, total_b = f[a][flag].mean() * 100, f[b][flag].mean() * 100
    breakdown = {dim: decompose_change(f, flag, dim, a, b) for dim in dims}
    facts = _jsonable({
        "metric": label, "period_a": period_a, "period_b": period_b,
        "users_a": int(a.sum()), "users_b": int(b.sum()),
        "value_a_pct": round(total_a, 2), "value_b_pct": round(total_b, 2),
        "change_pp": round(total_b - total_a, 2),
        "change_rel_pct": round((total_b / total_a - 1) * 100, 1) if total_a else None,
        "breakdown": {d: t.to_dict("index") for d, t in breakdown.items()},
        "mix_vs_rate_total_pp": {d: {"rate": round(t.rate_effect_pp.sum(), 2), "mix": round(t.mix_effect_pp.sum(), 2)}
                                 for d, t in breakdown.items()},
    })
    out = llm.complete_json(P.ANOMALY_SYSTEM, P.ANOMALY_USER.format(facts=json.dumps(facts, ensure_ascii=False)))
    return AIResult(facts, out, verify_numbers(_flatten_text(out), facts), {"breakdown": breakdown})


# ---------------------------------------------------------------------------
# 8. Функція 5 — Executive summary
# ---------------------------------------------------------------------------
def executive_summary(metrics: dict, llm, audience: str = "CEO") -> AIResult:
    if not metrics:
        return AIResult({}, {"headline": "Немає метрик для звіту"}, {"ok": True, "checked": 0, "unverified": []})
    facts = _jsonable(metrics)
    out = llm.complete_json(P.EXEC_SYSTEM, P.EXEC_USER.format(audience=audience, metrics=json.dumps(facts, ensure_ascii=False)))
    return AIResult(facts, out, verify_numbers(_flatten_text(out), facts))
