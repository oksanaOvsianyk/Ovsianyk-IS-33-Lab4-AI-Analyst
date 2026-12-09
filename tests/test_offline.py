"""Офлайн-тести без API-ключа: FakeLLM повертає заготовлені JSON-и.
Перевіряють розрахунки, захист коду, self-correction, крайні випадки і детектор галюцинацій.
Запуск: python -m pytest -q tests/   (з кореня репозиторію)"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyst_assistant as aa  # noqa: E402
import prompts as P  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete_json(self, system, user):
        self.prompts.append((system, user))
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def data():
    return aa.load_data(os.path.join(ROOT, "data/clean"))


def test_funnel_counts(data):
    f = aa.user_funnel(data)
    assert f.user_id.is_unique
    assert 0 < f.trial.mean() < 1 and f.purchase.mean() <= f.trial.mean() + 0.05


def test_profile_detects_raw_issues():
    raw = pd.read_csv(os.path.join(ROOT, "data/raw/users.csv"))
    p = aa.profile_dataframe(raw)
    cols = {c["name"]: c for c in p["columns_profile"]}
    assert len(cols["registration_date"]["date_formats_found"]) >= 2  # змішані формати
    assert p["full_duplicate_rows"] > 0
    assert cols["country"]["missing"] > 0


def test_eda_empty_table():
    r = aa.auto_eda(pd.DataFrame(), "empty", FakeLLM([]))
    assert "порожня" in r.llm["summary"]


def test_verify_numbers_catches_hallucination():
    facts = {"trial_pct": 16.1, "users": 3994}
    assert aa.verify_numbers("Конверсія 16.1% серед 3994 користувачів", facts)["ok"]
    bad = aa.verify_numbers("Конверсія 23.7% серед 3994 користувачів", facts)
    assert not bad["ok"] and bad["unverified"] == ["23.7%"]


def test_hypotheses_flag_missing_evidence(data):
    llm = FakeLLM([{"hypotheses": [
        {"title": "ok", "statement": "x", "evidence_fact_ids": ["F2"]},
        {"title": "no evidence", "statement": "y", "evidence_fact_ids": ["F999"]}]}])
    r = aa.suggest_hypotheses(data, llm)
    assert r.check["hypotheses_without_valid_evidence"] == ["no evidence"]
    assert not r.check["ok"]


def test_ask_runs_code(data):
    code = "result = users.groupby('country').size().sort_values(ascending=False).head(3).rename('users')"
    llm = FakeLLM([{"can_answer": True, "code": code, "explanation": "e"},
                   {"answer": "Топ — UA з 1274 користувачами", "caveats": ""}])
    r = aa.ask("топ-3 країни", data, llm)
    assert r.extra["result"].index[0] == "UA"
    assert r.check["ok"]


def test_ask_self_correction(data):
    llm = FakeLLM([{"can_answer": True, "code": "result = users['no_such_col'].sum()"},
                   {"can_answer": True, "code": "result = len(users)"},
                   {"answer": "Усього 3994 користувачі", "caveats": ""}])
    r = aa.ask("скільки користувачів", data, llm)
    assert r.extra["result"] == len(data["users"]) and len(r.extra["attempts"]) == 1
    assert "KeyError" in llm.prompts[1][1]  # помилку передано LLM


@pytest.mark.parametrize("code", ["import os\nresult=1", "result = open('x').read()",
                                  "result = users.__class__", "users.to_csv('x.csv'); result=1"])
def test_unsafe_code_blocked(code):
    with pytest.raises(ValueError):
        aa.check_code_safety(code)


def test_ask_irrelevant_question(data):
    r = aa.ask("яка погода в Києві?", data, FakeLLM([{"can_answer": False, "reason": "немає даних про погоду"}]))
    assert r.llm["can_answer"] is False


def test_ask_empty_question(data):
    assert aa.ask("   ", data, FakeLLM([])).llm["can_answer"] is False


def test_decomposition_sums_to_total(data):
    f = aa.user_funnel(data)
    a = f.registration_date.between("2026-03-01", "2026-05-31")
    b = f.registration_date.between("2026-06-01", "2026-08-05")
    t = aa.decompose_change(f, "trial", "marketing_channel", a, b)
    total = (f[b].trial.mean() - f[a].trial.mean()) * 100
    assert abs(t.total_effect_pp.sum() - total) < 0.1


def test_explain_bad_period(data):
    with pytest.raises(ValueError):
        aa.explain_metric_change(data, FakeLLM([]), period_a=("2030-01-01", "2030-02-01"))


def test_parse_json_fenced():
    assert aa.parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_prompts_format():
    P.EDA_USER.format(facts="{}")
    P.HYP_USER.format(n=5, facts="[]")
    P.ANOMALY_USER.format(facts="{}")
    P.EXEC_USER.format(audience="CEO", metrics="{}")


def test_verify_numbers_table_string_and_keys():
    table = "   country  purchasers\n9       UA         114\n8       PL          43"
    assert aa.verify_numbers("UA — 114, PL — 43", table)["ok"]
    assert aa.verify_numbers("UA — 115", table)["unverified"] == ["115"]
    # числа в ключах словника (top_values) теж є фактами
    assert aa.verify_numbers("значення '8,99' трапляється 10 разів", {"top_values": {"8,99": 10}})["ok"]


def test_ask_empty_result_triggers_fix(data):
    bad = "result = users[users.registration_date.dt.to_period('M').isin(['2026-06'])]"
    llm = FakeLLM([{"can_answer": True, "code": bad},
                   {"can_answer": True, "code": "result = users[users.registration_date.dt.strftime('%Y-%m') == '2026-06']"},
                   {"answer": "ok", "caveats": ""}])
    r = aa.ask("реєстрації червня", data, llm)
    assert len(r.extra["result"]) > 0 and "порожній" in r.extra["attempts"][0]["error"]
