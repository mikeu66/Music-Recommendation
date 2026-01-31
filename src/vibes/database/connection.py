"""Database connection management."""

import sqlite3
from pathlib import Path
from typing import Optional

# Default database path (connection.py -> database -> vibes -> src -> project_root)
_DEFAULT_DB_PATH = Path(__file__).parent.parent.parent.parent / "data" / "vibes.db"


def get_db_path() -> Path:
    """Get the database file path."""
    return _DEFAULT_DB_PATH


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Get a database connection.

    Args:
        db_path: Optional path to the database file

    Returns:
        SQLite connection with row factory enabled
    """
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn
