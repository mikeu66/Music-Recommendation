"""SQLite schema definitions."""

import sqlite3

SCHEMA = """
-- Tracks with metadata features
CREATE TABLE IF NOT EXISTS tracks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    artist TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    -- Alternative metadata (available in development mode)
    popularity INTEGER DEFAULT 0,
    genres TEXT DEFAULT '[]',  -- JSON array of genre strings (from Spotify)
    lastfm_tags TEXT DEFAULT '[]',  -- JSON array of tag strings (from Last.fm)
    release_year INTEGER DEFAULT 0,
    explicit BOOLEAN DEFAULT 0,
    -- Legacy audio features (kept for backward compatibility)
    energy REAL DEFAULT 0.0,
    danceability REAL DEFAULT 0.0,
    valence REAL DEFAULT 0.0,
    tempo REAL DEFAULT 0.0,
    acousticness REAL DEFAULT 0.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Listening history with labels
CREATE TABLE IF NOT EXISTS listening_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id TEXT NOT NULL,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    progress_percent REAL NOT NULL,
    was_skipped BOOLEAN NOT NULL,
    -- Mood state using new metadata
    mood_popularity REAL,
    mood_release_year REAL,
    mood_explicit REAL,
    mood_genre_count REAL,
    mood_time_of_day REAL,
    mood_genres TEXT DEFAULT '[]',  -- JSON array of genre strings
    -- Legacy mood features (kept for backward compatibility)
    mood_energy REAL,
    mood_danceability REAL,
    mood_valence REAL,
    mood_tempo REAL,
    mood_acousticness REAL,
    FOREIGN KEY (track_id) REFERENCES tracks(id)
);

-- Model state persistence (single row)
CREATE TABLE IF NOT EXISTS model_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    state_dict BLOB,
    training_samples INTEGER DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for faster history queries
CREATE INDEX IF NOT EXISTS idx_history_track ON listening_history(track_id);
CREATE INDEX IF NOT EXISTS idx_history_time ON listening_history(started_at DESC);
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """Initialize the database schema.

    Args:
        conn: SQLite connection
    """
    conn.executescript(SCHEMA)
    conn.commit()
