import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from core import db, llm, mentor, prompts, rag

st.set_page_config(page_title="ИИ-наставник: Онлайн Гимназия", page_icon="🎓", layout="wide")
db.init_db()

SKILL_NAMES = {"product": "Продукт", "needs": "Потребности", "objections": "Возражения",
               "closing": "Закрытие", "tone": "Тон", "compliance": "Правила"}
DIFF_NAMES = {"easy": "Лёгкая", "medium": "Средняя", "hard": "Сложная"}
ss = st.session_state
ss.setdefault("user_id", None)
ss.setdefault("rp_history", [])
ss.setdefault("rp_done", False)
ss.setdefault("last_eval", None)
ss.setdefault("teach", None)
ss.setdefault("qa", [])

DB_PATH = Path(__file__).parent / "data" / "app.db"


def list_users():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT id, name FROM users ORDER BY id").fetchall()
    con.close()
    return rows


def switch_user(uid):
    ss.user_id = uid
    ss.rp_history, ss.rp_done, ss.last_eval, ss.teach, ss.qa = [], False, None, None, []
    ss.pop("profile", None)
    ss.pop("gen_module", None)


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        st.error(f"Не удалось получить ответ модели: {e}")
        return None


@st.cache_resource(show_spinner="Загружаю базу знаний…")
def warm_up():
    rag.search("тарифы")
    return rag.MODE


# ---------- Сайдбар ----------
with st.sidebar:
    st.title("🎓 ИИ-наставник")
    provider = st.selectbox("Модель", ["gigachat", "ollama"],
                            index=0 if llm.get_provider() == "gigachat" else 1,
                            format_func=lambda p: "GigaChat (API)" if p == "gigachat" else "Qwen 4B (локально, Ollama)")
    llm.set_provider(provider)
    st.caption(f"Поиск по базе знаний: {warm_up()}")

    users = list_users()
    ids = [None] + [u[0] for u in users]
    names = {u[0]: f"{u[1]} (id {u[0]})" for u in users}
    picked = st.selectbox("Сотрудник", ids,
                          index=ids.index(ss.user_id) if ss.user_id in ids else 0,
                          format_func=lambda i: "— новый сотрудник —" if i is None else names[i])
    if picked != ss.user_id:
        switch_user(picked)
        st.rerun()

    if st.button("👤 Демо-сотрудник", use_container_width=True):
        switch_user(mentor.create_demo_user())
        st.rerun()

    uid = ss.user_id
    if uid:
        user = db.get_user(uid)
        st.subheader(user["name"])
        for skill, score in db.get_skills(uid).items():
            st.write(f"{SKILL_NAMES.get(skill, skill)}: **{score}** / 5")
            st.progress(min(float(score) / 5, 1.0))
    else:
        st.info("Пройдите знакомство или нажмите «Демо-сотрудник».")

tabs = st.tabs(["1. Знакомство", "2. План", "3. Обучение", "4. Тренировка",
                "5. Результаты", "6. Руководитель", "7. Новый модуль (бета)"])

# ---------- 1. Знакомство + диагностика ----------
with tabs[0]:
    if not ss.user_id:
        st.header("Знакомство с наставником")
        with st.form("onboard"):
            name = st.text_input("Как вас зовут?", "Мария")
            role = st.selectbox("Должность", ["Менеджер по продажам"])
            years = st.number_input("Опыт в продажах, лет", 0, 30, 1)
            skills_checked = st.multiselect("Что уже умеете?", ["Холодные звонки", "Работа с CRM",
                                            "Работа с возражениями", "Презентация продукта", "Переписка с клиентами"])
            fears = st.text_area("Что кажется самым сложным?", "Боюсь, что не смогу ответить на возражение «дорого»")
            if st.form_submit_button("Познакомиться"):
                with st.spinner("Наставник составляет ваш профиль…"):
                    res = safe(mentor.onboard, name, role, int(years), skills_checked, fears)
                if res:
                    switch_user(res[0])
                    st.rerun()
    else:
        user = db.get_user(ss.user_id)
        st.header(f"Профиль: {user['name']}")
        raw = user.get("profile_json") or "{}"
        try:
            p = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            p = {}
        if p:
            st.success(p.get("summary", ""))
            c1, c2 = st.columns(2)
            c1.markdown("**Сильные стороны**\n" + "\n".join(f"- {s}" for s in p.get("strengths", [])))
            c2.markdown("**Зоны роста**\n" + "\n".join(f"- {s}" for s in p.get("gaps", [])))
            if p.get("advice"):
                st.info(f"💡 {p['advice']}")
        if st.button("➕ Новый сотрудник"):
            switch_user(None)
            st.rerun()
    
    if ss.user_id:
        done = bool(db.get_skills(ss.user_id))
        if done:
            st.success("✅ Диагностика пройдена, персональный план во вкладке «План».")
        box = st.expander("🔁 Пройти диагностику заново") if done else st.container()
        with box:
            st.subheader("Мини-диагностика")
            with st.form("diag"):
                answers = {}
                for q in prompts.DIAG_QUESTIONS:
                    if q["type"] == "choice":
                        answers[q["id"]] = st.radio(q["q"], q["options"], index=None, key=f"q{q['id']}")
                    else:
                        answers[q["id"]] = st.text_area(q["q"], key=f"q{q['id']}")
                if st.form_submit_button("Проверить знания"):
                    with st.spinner("Наставник оценивает ответы…"):
                        scores = safe(mentor.diagnose, ss.user_id, answers)
                    if scores:
                        mentor.build_plan(ss.user_id)
                        st.success("Готово! Карта навыков обновлена, персональный план — во вкладке «План».")
                        st.bar_chart(pd.Series({SKILL_NAMES[k]: v for k, v in scores.items()}))

# ---------- 2. План ----------
with tabs[1]:
    st.header("Персональный план обучения")
    if not ss.user_id:
        st.info("Сначала знакомство.")
    else:
        skills = db.get_skills(ss.user_id)
        items = db.get_plan_items(ss.user_id) or mentor.build_plan(ss.user_id)
        st.caption("Модули упорядочены от самого слабого навыка к сильному.")
        for i, it in enumerate(items, 1):
            sc = skills.get(it["skill"], 3)
            icon = "🔴" if sc < 3 else "🟡" if sc < 4 else "🟢"
            st.markdown(f"{icon} **{i}. {it['title']}** — навык «{SKILL_NAMES[it['skill']]}»: {sc}/5")

# ---------- 3. Обучение ----------
with tabs[2]:
    st.header("Обучение с наставником")
    if not ss.user_id:
        st.info("Сначала знакомство.")
    else:
        mods = {m[0]: m[1] for m in db.MODULES}
        mid = st.selectbox("Модуль", list(mods), format_func=lambda m: mods[m])
        if st.button("📖 Объясни тему"):
            with st.spinner("Наставник ищет в базе знаний…"):
                ss.teach = safe(mentor.teach, ss.user_id, mid)
        if ss.teach:
            text, sources = ss.teach
            st.markdown(text)
            with st.expander(f"📚 Источники ({len(sources)})"):
                for s in sources:
                    st.markdown(f"**[{s['source_id']}] {s['title']}** · релевантность {s['score']:.2f}")
                    st.caption(s["text"][:600])

        st.subheader("Спросить наставника")
        q = st.text_input("Ваш вопрос", placeholder="Например: какие условия возврата денег?")
        if st.button("Спросить") and q:
            with st.spinner("Ищу ответ…"):
                res = safe(mentor.ask, ss.user_id, q)
            if res:
                ss.qa.insert(0, (q, *res))
        for question, answer, sources in ss.qa:
            st.markdown(f"**❓ {question}**")
            st.markdown(answer)
            with st.expander("📚 Источники"):
                for s in sources:
                    st.markdown(f"**[{s['source_id']}]** {s['title']}")
                    st.caption(s["text"][:400])

# ---------- 4. Тренировка ----------
with tabs[3]:
    st.header("Тренировка с виртуальным клиентом")
    if not ss.user_id:
        st.info("Сначала знакомство.")
    else:
        c1, c2 = st.columns(2)
        persona = c1.selectbox("Клиент", list(prompts.PERSONAS),
                               format_func=lambda k: prompts.PERSONAS[k]["name"])
        difficulty = c2.radio("Сложность", list(DIFF_NAMES), index=1,
                              format_func=DIFF_NAMES.get, horizontal=True)
        st.caption(prompts.PERSONAS[persona]["desc"])
        if st.button("🔄 Новая тренировка"):
            ss.rp_history, ss.rp_done = [], False
            st.rerun()
        st.info("**Как проходит тренировка:** вы — менеджер, ИИ играет клиента. Начните разговор первым "
                "(«Здравствуйте! Это Онлайн Гимназия, вы оставляли заявку»), выясните потребности, "
                "ответьте на возражения и предложите следующий шаг. После 3 реплик нажмите «Завершить и оценить».")

        for m in ss.rp_history:
            with st.chat_message("user" if m["role"] == "user" else "assistant",
                                 avatar="🧑‍💼" if m["role"] == "user" else "👤"):
                st.write(m["content"])

        if ss.rp_done:
            st.success("Клиен и оценить».")
        else:
            msg = st.chat_input("Ваша реплика менеджера…")
            if msg:
                ss.rp_history.append({"role": "user", "content": msg})
                with st.spinner("Клиент печатает…"):
                    res = safe(mentor.roleplay_turn, ss.rp_history, persona, difficulty)
                if res:
                    reply, finished = res
                    ss.rp_history.append({"role": "assistant", "content": reply})
                    ss.rp_done = finished
                st.rerun()

        n_manager = sum(1 for m in ss.rp_history if m["role"] == "user")
        if st.button("✅ Завершить и оценить", disabled=n_manager < 3 and not ss.rp_done,
                     help="Доступно после 3 реплик"):
            with st.spinner("ИИ-наставник оценивает диалог по рубрике…"):
                ev = safe(mentor.evaluate, ss.user_id, ss.rp_history, persona, difficulty)
            if ev:
                ss.last_eval = ev
                st.success("Оценка готова — вкладка «Результаты».")

# ---------- 5. Результаты ----------
def render_eval(ev):
    avg = sum(ev.scores.values()) / len(ev.scores)
    st.metric("Средний балл", f"{avg:.1f} / 5")
    st.bar_chart(pd.Series({SKILL_NAMES.get(k, k): v for k, v in ev.scores.items()}))
    for e in ev.fact_errors:
        st.error(f"⚠️ Нарушение / фактическая ошибка: {e}")
    if ev.strengths:
        st.markdown("**👍 Что получилось**\n" + "\n".join(f"- {s}" for s in ev.strengths))
    if ev.mistakes:
        st.markdown("**🛠 Что улучшить**")
        for mk in ev.mistakes:
            with st.expander(f"«{mk.quote}»"):
                st.markdown(f"**Почему плохо:** {mk.why}\n\n**Лучше сказать:** {mk.better}")
    if ev.next_steps:
        st.markdown("**➡️ Следующие шаги**\n" + "\n".join(f"- {s}" for s in ev.next_steps))
    if ev.read_next:
        st.markdown("**📚 Что почитать:** " + ", ".join(f"`{s}`" for s in ev.read_next))


with tabs[4]:
    st.header("Результаты тренировок")
    if not ss.user_id:
        st.info("Выберите сотрудника или пройдите знакомство.")
    else:
        history = mentor.get_evaluations(ss.user_id)
        if not history:
            st.info("У этого сотрудника пока нет оценённых тренировок.")
        else:
            if len(history) > 1:
                st.subheader("Динамика")
                prog = pd.DataFrame(
                    [{SKILL_NAMES.get(k, k): v for k, v in h["eval"].scores.items()}
                     for h in reversed(history)],
                    index=[f"#{i}" for i in range(1, len(history) + 1)])
                st.line_chart(prog)

            labels = {h["session_id"]: (
                f"{h['ts'] or ''} · {prompts.PERSONAS.get(h['persona'], {}).get('name', h['persona'])}"
                f" · {DIFF_NAMES.get(h['difficulty'], h['difficulty'])}") for h in history}
            sid = st.selectbox("Тренировка", list(labels), format_func=labels.get)  # по умолчанию последняя
            h = next(x for x in history if x["session_id"] == sid)
            render_eval(h["eval"])
            with st.expander("💬 Диалог"):
                for m in h["dialog"]:
                    who = "🧑‍💼 Менеджер" if m["role"] in ("user", "manager") else "👤 Клиент"
                    st.markdown(f"**{who}:** {m['content']}")
            st.caption("Навыки в боковой панели обновлены с учётом тренировок.")


# ---------- 6. Руководитель ----------
with tabs[5]:
    st.header("Дашборд руководителя")
    try:
        con = sqlite3.connect(Path(__file__).parent / "data" / "app.db")
        users = pd.read_sql("SELECT u.name, s.skill, s.score FROM users u JOIN skills s ON s.user_id=u.id", con)
        evals = pd.read_sql("SELECT scores_json FROM evaluations", con)
        n_sessions = pd.read_sql("SELECT COUNT(*) n FROM sessions WHERE finished_at IS NOT NULL", con)["n"][0]
        con.close()
        c1, c2 = st.columns(2)
        c1.metric("Сотрудников", users["name"].nunique() if len(users) else 0)
        c2.metric("Завершённых тренировок", int(n_sessions))
        if len(users):
            st.subheader("Навыки сотрудников")
            pivot = users.pivot_table(index="name", columns="skill", values="score").rename(columns=SKILL_NAMES)
            st.dataframe(pivot.style.background_gradient(cmap="RdYlGn", vmin=1, vmax=5), use_container_width=True)
        if len(evals):
            st.subheader("Типичные провалы (средний балл по критериям)")
            df = pd.DataFrame([json.loads(x) for x in evals["scores_json"]]).mean().sort_values()
            st.bar_chart(df.rename(index=SKILL_NAMES))
            st.warning(f"Слабее всего: «{SKILL_NAMES.get(df.index[0], df.index[0])}». Стоит провести групповой разбор.")
    except Exception as e:
        st.info(f"Пока нет данных: {e}")

# ---------- 7. Генерация модуля ----------
with tabs[6]:
    st.header("Конструктор модуля из документа")
    st.caption("Методист загружает регламент — ИИ делает курс, квиз и сценарий тренировки за 3 шага.")
    up = st.file_uploader("Документ (.md / .txt)", type=["md", "txt"])
    sample = st.selectbox("…или пример из базы знаний",
                          ["—"] + [p.name for p in sorted((Path(__file__).parent / "data" / "kb").glob("[!_]*.md"))])
    if st.button("⚙️ Сгенерировать модуль"):
        doc = up.read().decode("utf-8", "ignore") if up else (
            (Path(__file__).parent / "data" / "kb" / sample).read_text(encoding="utf-8") if sample != "—" else "")
        if not doc:
            st.warning("Загрузите файл или выберите пример.")
        else:
            names = {"course": "1/3 Пишу курс…", "quiz": "2/3 Составляю квиз…", "roleplay": "3/3 Готовлю сценарий ролевой…"}
            with st.status("Генерация модуля", expanded=True) as status:
                res = safe(mentor.generate_module, doc, on_step=lambda k: status.write(names[k]))
                status.update(label="Модуль готов" if res else "Ошибка", state="complete" if res else "error")
            if res:
                ss.gen_module = res
    if ss.get("gen_module"):
        g = ss.gen_module
        t1, t2, t3 = st.tabs(["📘 Курс", "❓ Квиз", "🎭 Сценарий тренировки"])
        t1.markdown(g["course"]); t2.markdown(g["quiz"]); t3.markdown(g["roleplay"])
        st.download_button("💾 Скачать модуль (.md)",
                           f"# Курс\n{g['course']}\n\n# Квиз\n{g['quiz']}\n\n# Сценарий\n{g['roleplay']}",
                           file_name="module.md")

