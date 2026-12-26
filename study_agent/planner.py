"""Study tasks saved in SQLite, so the agent remembers them between runs."""

import sqlite3
from datetime import date


class Planner:
    def __init__(self, database: str = "study.db"):
        self.connection = sqlite3.connect(database)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS tasks ("
            "id INTEGER PRIMARY KEY, title TEXT NOT NULL, due TEXT NOT NULL)"
        )

    def add(self, title: str, due: str) -> int:
        if not title.strip():
            raise ValueError("Title cannot be empty")
        due = date.fromisoformat(due).isoformat()  # raises ValueError on a bad date
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO tasks (title, due) VALUES (?, ?)", (title.strip(), due)
            )
        return cursor.lastrowid

    def list(self) -> list[tuple[int, str, str]]:
        return self.connection.execute("SELECT id, title, due FROM tasks ORDER BY due").fetchall()

    def close(self) -> None:
        self.connection.close()
