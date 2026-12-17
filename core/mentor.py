import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import yaml
import re

import sqlite3

from core import db, llm, prompts, rag
from core.schemas import Evaluation, OpenAnswerScore, Profile, SKILLS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FACTS_PATH = PROJECT_ROOT / "data" / "facts.yaml"
DB_PATH = PROJECT_ROOT / "data" / "app.db"

NO_KB_ANSWER = "В базе знаний нет, уточните у наставника"
db.init_db()

def _facts_text() -> str:
    with FACTS_PATH.open(encoding="utf-8") as facts_file:
        facts = yaml.safe_load(facts_file)
    return yaml.safe_dump(facts, allow_unicode=True, sort_keys=False)


def _profile_for(user_id: int) -> str:
    user = db.get_user(user_id)
    if not user or not user.get("profile_json"):
        return "{}"
    try:
        profile = json.loads(user["profile_json"])
    except (TypeError, json.JSONDecodeError):
        profile = user["profile_json"]
    return json.dumps(profile, ensure_ascii=False) if isinstance(profile, dict) else str(profile)


def _answer_value(answers: Any, question_id: int) -> Any:
    if isinstance(answers, Mapping):
        value = answers.get(question_id, answers.get(str(question_id)))
    elif isinstance(answers, list):
        value = next((item for item in answers
                      if isinstance(item, Mapping)
                      and item.get("id", item.get("question_id")) == question_id), None)
        if isinstance(value, Mapping):
            value = value.get("answer", value.get("value", value.get("text")))
    else:
        value = None
    if isinstance(value, Mapping):
        return value.get("answer", value.get("value", value.get("text")))
    return value


def _format_sources(sources: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{source['source_id']}] {source['title']}\n{source['text']}"
        for source in sources
    )


def _search_sources(query: str, source_ids: list[str] | None = None,
                    k: int = 4) -> list[dict[str, Any]]:
    if not source_ids:
        return rag.search(query, k=k)
    found = [s for s in rag.search(query, k=20) if s["source_id"] in source_ids]
    return found[:k] or rag.search(query, k=k)


def _history_messages(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    messages = []
    role_map = {
        "assistant": "assistant",
        "client": "assistant",
        "user": "user",
        "manager": "user",
    }
    for item in history:
        role = role_map.get(str(item.get("role", "")).lower())
        content = item.get("content", item.get("text", ""))
        if role and content:
            messages.append({"role": role, "content": str(content)})
    return messages


def onboard(name: str, role: str, years: int, skills_checked: list[str],
            fears: str) -> tuple[int, Profile]:
    db.init_db()
    answers = {
        "name": name,
        "role": role,
        "years_of_experience": years,
        "skills_checked": skills_checked,
        "fears": fears,
    }
    profile = llm.chat_json(
        [
            {"role": "system", "content": prompts.PROFILE_SYSTEM},
            {"role": "user", "content": json.dumps(answers, ensure_ascii=False)},
        ],
        Profile,
    )
    user_id = db.create_user(name, role, profile.model_dump())
    return user_id, profile


def diagnose(user_id: int, answers: Any) -> dict[str, float]:
    db.init_db()
    scores_by_skill: dict[str, list[float]] = defaultdict(list)
    facts = None
    for question in prompts.DIAG_QUESTIONS:
        answer = _answer_value(answers, question["id"])
        if answer is None or answer == "":
            continue
        skill = question["skill"]
        if question["type"] == "choice":
            expected_index = question["answer"]
            options = question["options"]
            correct = answer == options[expected_index]
            if not correct:
                try:
                    correct = int(answer) == expected_index
                except (TypeError, ValueError):
                    correct = False
            scores_by_skill[skill].append(5.0 if correct else 2.0)
            continue

        if facts is None:
            facts = _facts_text()
        result = llm.chat_json(
            [
                {"role": "system", "content": prompts.OPEN_ANSWER_SYSTEM.format(
                    skill=skill, facts=facts
                )},
                {"role": "user", "content": f"Вопрос: {question['q']}\nОтвет: {answer}"},
            ],
            OpenAnswerScore,
        )
        scores_by_skill[skill].append(float(result.score))

    existing = db.get_skills(user_id)
    scores = {
        skill: round(sum(scores_by_skill[skill]) / len(scores_by_skill[skill]), 1)
        if scores_by_skill[skill] else float(existing.get(skill, 3.0))
        for skill in SKILLS
    }
    for skill, score in scores.items():
        db.set_skill(user_id, skill, score)
    return scores


def build_plan(user_id: int) -> list[dict[str, Any]]:
    db.init_db()
    scores = db.get_skills(user_id)
    ordered_modules = sorted(
        db.MODULES,
        key=lambda module: (scores.get(module[2], 3.0), module[0]),
    )
    for item in db.get_plan_items(user_id):
        db.delete_plan_item(user_id, item["module_id"])
    for order_idx, (module_id, _title, _skill, _sources) in enumerate(ordered_modules):
        db.create_plan_item(user_id, module_id, order_idx)
    return db.get_plan_items(user_id)


def teach(user_id: int, module_id: str) -> tuple[str, list[dict[str, Any]]]:
    db.init_db()
    module = next((module for module in db.get_plan_items(user_id)
                   if module["module_id"] == module_id), None)
    if module is None:
        module_def = next((item for item in db.MODULES if item[0] == module_id), None)
        if module_def is None:
            raise ValueError(f"Неизвестный модуль: {module_id}")
        module_id, title, skill, source_ids = module_def
    else:
        title = module["title"]
        skill = module["skill"]
        content = json.loads(module["content_json"])
        source_ids = content.get("sources", [])
    if module is None:
        content = {"sources": source_ids}

    sources = _search_sources(f"{title} {skill}", source_ids)
    if not sources:
        return NO_KB_ANSWER, []
    system_prompt = prompts.MENTOR_SYSTEM.format(profile=_profile_for(user_id))
    user_prompt = prompts.TEACH_USER.format(
        title=title,
        context=_format_sources(sources),
    )
    text = llm.chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    text = re.sub(r"\n\s*(\[[a-z_]+\]\s*)+$", "", text).strip()
    return text, sources


def ask(user_id: int, question: str) -> tuple[str, list[dict[str, Any]]]:
    sources = rag.search(question, k=5)
    if not sources:
        return NO_KB_ANSWER, []
    system_prompt = prompts.MENTOR_SYSTEM.format(profile=_profile_for(user_id))
    user_prompt = prompts.ASK_USER.format(
        question=question,
        context=_format_sources(sources),
    )
    text = llm.chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    return text, sources


def roleplay_turn(history: list[dict[str, Any]], persona: str,
                  difficulty: str) -> tuple[str, bool]:
    persona_data = prompts.PERSONAS.get(persona)
    if persona_data is None:
        raise ValueError(f"Неизвестная персона: {persona}")
    difficulty_text = prompts.DIFFICULTY.get(difficulty)
    if difficulty_text is None:
        raise ValueError(f"Неизвестная сложность: {difficulty}")
    system_prompt = prompts.CLIENT_SYSTEM.format(
        name=persona_data["name"],
        desc=persona_data["desc"],
        objections=", ".join(persona_data["objections"]),
        difficulty=difficulty_text,
    )
    reply = llm.chat([
        {"role": "system", "content": system_prompt},
        *_history_messages(history),
    ])
    first_name = persona_data["name"].split(",")[0].strip()
    reply = re.sub(rf"^\s*{re.escape(first_name)}\s*:\s*", "", reply)   # убрать «Ольга:»
    n_manager = sum(1 for m in history if str(m.get("role")).lower() in ("user", "manager"))
    finished = "[КОНЕЦ]" in reply and n_manager >= 3
    return reply.replace("[КОНЕЦ]", "").strip(), finished


def _manager_lines(history: list[dict[str, Any]]) -> list[str]:
    return [
        str(item.get("content", item.get("text", "")))
        for item in history
        if str(item.get("role", "")).lower() in {"user", "manager"}
        and item.get("content", item.get("text", ""))
    ]


def evaluate(user_id: int, history: list[dict[str, Any]], persona: str,
             difficulty: str) -> Evaluation:
    db.init_db()
    manager_lines = _manager_lines(history)
    sources_by_text: dict[str, dict[str, Any]] = {}
    for line in manager_lines:
        for source in rag.search(line, k=3):
            sources_by_text[source["text"]] = source
    sources = sorted(sources_by_text.values(), key=lambda source: source["score"], reverse=True)[:8]
    role_names = {"user": "Менеджер", "manager": "Менеджер", "assistant": "Клиент", "client": "Клиент"}
    transcript = "\n".join(
        f"{role_names.get(str(item.get('role','')).lower(), 'unknown')}: {item.get('content', item.get('text', ''))}"
        for item in history
    )
    persona_name = prompts.PERSONAS.get(persona, {}).get("name", persona)
    eval_context = (
        f"Персона клиента: {persona_name}. Сложность: {difficulty}.\n\n"
        f"{transcript}"
    )
    evaluation = llm.chat_json(
        [
            {"role": "system", "content": prompts.EVAL_SYSTEM.format(
                facts=_facts_text(), context=_format_sources(sources)
            )},
            {"role": "user", "content": prompts.EVAL_USER.format(transcript=eval_context)},
        ],
        Evaluation,
        strong=True,
    )

    session_id = db.create_session(user_id, "roleplay", persona, difficulty)
    for item in history:
        role = str(item.get("role", "unknown"))
        content = item.get("content", item.get("text", ""))
        if content:
            db.create_message(session_id, role, str(content))
    db.finish_session(session_id)
    db.create_evaluation(
        session_id,
        evaluation.scores,
        [mistake.model_dump() for mistake in evaluation.mistakes],
        evaluation.next_steps,
    )
    _save_full_eval(session_id, evaluation)

    for skill in SKILLS:
        old_score = db.get_skills(user_id).get(skill, 3.0)
        new_score = round(0.5 * old_score + 0.5 * evaluation.scores[skill], 1)
        db.set_skill(user_id, skill, new_score)
    return evaluation


def create_demo_user() -> int:
    db.init_db()
    profile = Profile(
        summary="Демо-сотрудник отдела продаж, готовый к обучению и тренировке диалогов.",
        strengths=["Знаком с базовым сценарием продаж"],
        gaps=["Нужно отработать возражения и закрытие сделки"],
        advice="Начните с модулей по работе с возражениями и закрытию сделки.",
    )
    user_id = db.create_user("Алексей (демо)", "Менеджер по продажам", profile.model_dump())
    for skill, score in {"product": 3, "needs": 4, "objections": 2, "closing": 2}.items():
        db.set_skill(user_id, skill, score)
    build_plan(user_id)
    return user_id

def generate_module(doc_text: str, on_step=None) -> dict[str, str]:
    doc = doc_text[:8000]
    steps = {}
    for key, tmpl, src in (("course", prompts.GEN_COURSE, "doc"),
                           ("quiz", prompts.GEN_QUIZ, "course"),
                           ("roleplay", prompts.GEN_ROLEPLAY, "course")):
        if on_step:
            on_step(key)
        text = doc if src == "doc" else steps["course"]
        steps[key] = llm.chat([{"role": "user", "content": tmpl.format(**{src: text})}],
                              strong=True)
    return steps

def _ensure_full_json(con):
    try:
        con.execute("ALTER TABLE evaluations ADD COLUMN full_json TEXT")
    except sqlite3.OperationalError:
        pass  # колонка уже есть


def _save_full_eval(session_id: int, evaluation: Evaluation) -> None:
    con = sqlite3.connect(DB_PATH)
    _ensure_full_json(con)
    con.execute("UPDATE evaluations SET full_json=? WHERE session_id=?",
                (evaluation.model_dump_json(), session_id))
    con.commit()
    con.close()


def get_evaluations(user_id: int) -> list[dict[str, Any]]:
    """Все оценки сотрудника, от новых к старым."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    _ensure_full_json(con)
    rows = con.execute("""
        SELECT e.session_id, s.persona, s.difficulty,
               COALESCE(s.finished_at, s.started_at) AS ts,
               e.scores_json, e.mistakes_json, e.next_steps_json, e.full_json
        FROM evaluations e JOIN sessions s ON s.id = e.session_id
        WHERE s.user_id = ? ORDER BY e.session_id DESC""", (user_id,)).fetchall()
    result = []
    for r in rows:
        if r["full_json"]:
            ev = Evaluation.model_validate_json(r["full_json"])
        else:  # старые записи без полной оценки
            ev = Evaluation(scores=json.loads(r["scores_json"] or "{}"),
                            mistakes=json.loads(r["mistakes_json"] or "[]"),
                            next_steps=json.loads(r["next_steps_json"] or "[]"))
        dialog = con.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
                             (r["session_id"],)).fetchall()
        result.append({"session_id": r["session_id"], "persona": r["persona"],
                       "difficulty": r["difficulty"], "ts": r["ts"], "eval": ev,
                       "dialog": [dict(d) for d in dialog]})
    con.close()
    return result
