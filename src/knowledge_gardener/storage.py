import sqlite3
from pathlib import Path


class ProgressStore:
    def __init__(self, notes_dir: str):
        app_dir = Path(notes_dir) / ".knowledge-gardener"
        app_dir.mkdir(exist_ok=True)
        self.path = app_dir / "tutor.sqlite3"
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS concepts (
                    session_id TEXT NOT NULL,
                    concept TEXT NOT NULL,
                    mastery REAL NOT NULL,
                    evidence TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (session_id, concept)
                );
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    concept TEXT NOT NULL,
                    target_topic TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def _connect(self):
        return sqlite3.connect(self.path)

    def mastery(self, session_id: str) -> dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute("SELECT concept, mastery FROM concepts WHERE session_id = ?", (session_id,))
            return {topic: score for topic, score in rows}

    def record_interaction(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute("INSERT INTO interactions(session_id, role, content) VALUES (?, ?, ?)", (session_id, role, content))

    def update_concept(self, session_id: str, concept: str, score: float, evidence: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO concepts(session_id, concept, mastery, evidence)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(session_id, concept) DO UPDATE SET
                     mastery = (concepts.mastery + excluded.mastery) / 2,
                     evidence = excluded.evidence, updated_at = CURRENT_TIMESTAMP""",
                (session_id, concept, score, evidence),
            )

    def save_session(self, session_id: str, concept: str, target_topic: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sessions(session_id, concept, target_topic) VALUES (?, ?, ?)",
                (session_id, concept, target_topic),
            )

    def session(self, session_id: str) -> tuple[str, str]:
        with self._connect() as conn:
            row = conn.execute("SELECT concept, target_topic FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown session_id: {session_id}. Run `learn` first.")
        return row

    def concept_map(self, session_id: str) -> list[tuple[str, float, str]]:
        with self._connect() as conn:
            return list(conn.execute("SELECT concept, mastery, evidence FROM concepts WHERE session_id = ? ORDER BY mastery DESC", (session_id,)))
