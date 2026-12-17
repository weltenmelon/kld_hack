import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


DB_PATH = Path(__file__).resolve().parents[1] / "data" / "app.db"

MODULES = (
    ("m_product", "Продукты и тарифы", "product", ["products_tariffs", "discounts_refunds", "faq_parents"]),
    ("m_needs", "Выявление потребностей", "needs", ["sales_script", "customer_personas"]),
    ("m_objections", "Работа с возражениями", "objections", ["objections_playbook", "rules_dos_donts"]),
    ("m_closing", "Закрытие сделки", "closing", ["sales_script", "discounts_refunds"]),
)


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def init_db() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL,
                profile_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS skills (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                skill TEXT NOT NULL,
                score REAL NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, skill)
            );
            CREATE TABLE IF NOT EXISTS modules (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                skill TEXT NOT NULL,
                kind TEXT NOT NULL CHECK (kind IN ('base', 'generated')),
                content_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS plan_items (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                module_id TEXT NOT NULL REFERENCES modules(id),
                status TEXT NOT NULL DEFAULT 'todo' CHECK (status IN ('todo', 'done')),
                order_idx INTEGER NOT NULL,
                PRIMARY KEY (user_id, module_id)
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                type TEXT NOT NULL CHECK (type IN ('learn', 'roleplay')),
                persona TEXT,
                difficulty TEXT,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY,
                session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT,
                ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                session_id INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                scores_json TEXT NOT NULL,
                mistakes_json TEXT NOT NULL,
                next_steps_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        connection.executemany(
            """
            INSERT INTO modules (id, title, skill, kind, content_json)
            VALUES (?, ?, ?, 'base', ?)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                skill = excluded.skill,
                kind = 'base',
                content_json = excluded.content_json
            """,
            [(module_id, title, skill, _json({"sources": sources}))
             for module_id, title, skill, sources in MODULES],
        )


def create_user(name: str, role: str, profile: Any = None) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO users (name, role, profile_json) VALUES (?, ?, ?)",
            (name, role, _json(profile) if profile is not None else None),
        )
        return int(cursor.lastrowid)


def get_user(user_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        return _dict(connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def list_users() -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute("SELECT * FROM users ORDER BY id").fetchall()
        return [dict(row) for row in rows]


def update_user(user_id: int, *, name: str | None = None, role: str | None = None,
                profile: Any = None) -> bool:
    updates: dict[str, Any] = {}
    if name is not None:
        updates["name"] = name
    if role is not None:
        updates["role"] = role
    if profile is not None:
        updates["profile_json"] = _json(profile)
    if not updates:
        return get_user(user_id) is not None
    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connection() as connection:
        cursor = connection.execute(
            f"UPDATE users SET {assignments} WHERE id = ?",
            (*updates.values(), user_id),
        )
        return cursor.rowcount > 0


def delete_user(user_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cursor.rowcount > 0


def get_skill(user_id: int, skill: str) -> dict[str, Any] | None:
    with _connection() as connection:
        return _dict(connection.execute(
            "SELECT * FROM skills WHERE user_id = ? AND skill = ?", (user_id, skill)
        ).fetchone())


def get_skills(user_id: int) -> dict[str, float]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT skill, score FROM skills WHERE user_id = ? ORDER BY skill", (user_id,)
        ).fetchall()
        return {row["skill"]: row["score"] for row in rows}


def set_skill(user_id: int, skill: str, score: float) -> None:
    with _connection() as connection:
        connection.execute(
            """INSERT INTO skills (user_id, skill, score) VALUES (?, ?, ?)
               ON CONFLICT(user_id, skill) DO UPDATE SET
                   score = excluded.score, updated_at = CURRENT_TIMESTAMP""",
            (user_id, skill, score),
        )


def delete_skill(user_id: int, skill: str) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM skills WHERE user_id = ? AND skill = ?", (user_id, skill)
        )
        return cursor.rowcount > 0


def create_plan_item(user_id: int, module_id: str, order_idx: int,
                     status: str = "todo") -> None:
    with _connection() as connection:
        connection.execute(
            "INSERT INTO plan_items (user_id, module_id, status, order_idx) VALUES (?, ?, ?, ?)",
            (user_id, module_id, status, order_idx),
        )


def get_plan_items(user_id: int) -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute(
            """SELECT p.*, m.title, m.skill, m.kind, m.content_json
               FROM plan_items AS p JOIN modules AS m ON m.id = p.module_id
               WHERE p.user_id = ? ORDER BY p.order_idx""",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def update_plan_item(user_id: int, module_id: str, *, status: str | None = None,
                     order_idx: int | None = None) -> bool:
    updates = {key: value for key, value in
               (("status", status), ("order_idx", order_idx)) if value is not None}
    if not updates:
        return any(item["module_id"] == module_id for item in get_plan_items(user_id))
    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connection() as connection:
        cursor = connection.execute(
            f"UPDATE plan_items SET {assignments} WHERE user_id = ? AND module_id = ?",
            (*updates.values(), user_id, module_id),
        )
        return cursor.rowcount > 0


def delete_plan_item(user_id: int, module_id: str) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM plan_items WHERE user_id = ? AND module_id = ?", (user_id, module_id)
        )
        return cursor.rowcount > 0


def create_session(user_id: int, session_type: str, persona: str | None = None,
                   difficulty: str | None = None) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO sessions (user_id, type, persona, difficulty) VALUES (?, ?, ?, ?)",
            (user_id, session_type, persona, difficulty),
        )
        return int(cursor.lastrowid)


def get_session(session_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        return _dict(connection.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone())


def list_sessions(user_id: int) -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY started_at, id", (user_id,)
        ).fetchall()
        return [dict(row) for row in rows]


def update_session(session_id: int, *, persona: str | None = None,
                   difficulty: str | None = None, finished_at: str | None = None) -> bool:
    updates = {key: value for key, value in
               (("persona", persona), ("difficulty", difficulty),
                ("finished_at", finished_at)) if value is not None}
    if not updates:
        return get_session(session_id) is not None
    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connection() as connection:
        cursor = connection.execute(
            f"UPDATE sessions SET {assignments} WHERE id = ?",
            (*updates.values(), session_id),
        )
        return cursor.rowcount > 0


def finish_session(session_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "UPDATE sessions SET finished_at = CURRENT_TIMESTAMP WHERE id = ?", (session_id,)
        )
        return cursor.rowcount > 0


def delete_session(session_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cursor.rowcount > 0


def create_message(session_id: int, role: str, content: str, sources: Any = None) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            "INSERT INTO messages (session_id, role, content, sources_json) VALUES (?, ?, ?, ?)",
            (session_id, role, content, _json(sources) if sources is not None else None),
        )
        return int(cursor.lastrowid)


def get_message(message_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        return _dict(connection.execute(
            "SELECT * FROM messages WHERE id = ?", (message_id,)
        ).fetchone())


def get_messages(session_id: int) -> list[dict[str, Any]]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY ts, id", (session_id,)
        ).fetchall()
        return [dict(row) for row in rows]


def update_message(message_id: int, *, role: str | None = None,
                   content: str | None = None, sources: Any = None) -> bool:
    updates: dict[str, Any] = {}
    if role is not None:
        updates["role"] = role
    if content is not None:
        updates["content"] = content
    if sources is not None:
        updates["sources_json"] = _json(sources)
    if not updates:
        return get_message(message_id) is not None
    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connection() as connection:
        cursor = connection.execute(
            f"UPDATE messages SET {assignments} WHERE id = ?",
            (*updates.values(), message_id),
        )
        return cursor.rowcount > 0


def delete_message(message_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        return cursor.rowcount > 0


def create_evaluation(session_id: int, scores: Any, mistakes: Any = None,
                      next_steps: Any = None) -> None:
    with _connection() as connection:
        connection.execute(
            """INSERT INTO evaluations
               (session_id, scores_json, mistakes_json, next_steps_json)
               VALUES (?, ?, ?, ?)""",
            (session_id, _json(scores), _json(mistakes or []), _json(next_steps or [])),
        )


def get_evaluation(session_id: int) -> dict[str, Any] | None:
    with _connection() as connection:
        return _dict(connection.execute(
            "SELECT * FROM evaluations WHERE session_id = ?", (session_id,)
        ).fetchone())


def update_evaluation(session_id: int, *, scores: Any = None, mistakes: Any = None,
                      next_steps: Any = None) -> bool:
    updates: dict[str, Any] = {}
    if scores is not None:
        updates["scores_json"] = _json(scores)
    if mistakes is not None:
        updates["mistakes_json"] = _json(mistakes)
    if next_steps is not None:
        updates["next_steps_json"] = _json(next_steps)
    if not updates:
        return get_evaluation(session_id) is not None
    assignments = ", ".join(f"{column} = ?" for column in updates)
    with _connection() as connection:
        cursor = connection.execute(
            f"UPDATE evaluations SET {assignments} WHERE session_id = ?",
            (*updates.values(), session_id),
        )
        return cursor.rowcount > 0


def delete_evaluation(session_id: int) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM evaluations WHERE session_id = ?", (session_id,)
        )
        return cursor.rowcount > 0