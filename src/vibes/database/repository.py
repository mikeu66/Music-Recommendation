"""Repository classes for database operations."""

import json
import sqlite3
from datetime import datetime
from typing import Optional, Union

from vibes.spotify.models import Track


class TrackRepository:
    """Repository for track operations."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert(self, track: Track) -> None:
        """Insert or update a track."""
        self.conn.execute(
            """
            INSERT INTO tracks (id, name, artist, duration_ms, popularity, genres,
                               lastfm_tags, release_year, explicit, energy, danceability,
                               valence, tempo, acousticness)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                artist = excluded.artist,
                duration_ms = excluded.duration_ms,
                popularity = excluded.popularity,
                genres = excluded.genres,
                lastfm_tags = COALESCE(excluded.lastfm_tags, tracks.lastfm_tags),
                release_year = excluded.release_year,
                explicit = excluded.explicit,
                energy = excluded.energy,
                danceability = excluded.danceability,
                valence = excluded.valence,
                tempo = excluded.tempo,
                acousticness = excluded.acousticness
            """,
            (
                track.id,
                track.name,
                track.artist,
                track.duration_ms,
                track.popularity,
                json.dumps(track.genres),  # Serialize genres as JSON
                json.dumps(track.lastfm_tags) if track.lastfm_tags else None,
                track.release_year,
                track.explicit,
                track.energy,
                track.danceability,
                track.valence,
                track.tempo,
                track.acousticness,
            ),
        )
        self.conn.commit()

    def upsert_many(self, tracks: list[Track]) -> None:
        """Insert or update multiple tracks."""
        for track in tracks:
            self.upsert(track)

    def get_by_id(self, track_id: str) -> Optional[Track]:
        """Get a track by ID."""
        row = self.conn.execute(
            "SELECT * FROM tracks WHERE id = ?", (track_id,)
        ).fetchone()

        if not row:
            return None

        # Deserialize genres and lastfm_tags from JSON
        row_dict = dict(row)
        genres = json.loads(row_dict.get("genres", "[]"))
        lastfm_tags = json.loads(row_dict.get("lastfm_tags") or "[]")

        return Track(
            id=row["id"],
            name=row["name"],
            artist=row["artist"],
            duration_ms=row["duration_ms"],
            popularity=row_dict.get("popularity", 0),
            genres=genres,
            lastfm_tags=lastfm_tags,
            release_year=row_dict.get("release_year", 0),
            explicit=bool(row_dict.get("explicit", False)),
            energy=row["energy"],
            danceability=row["danceability"],
            valence=row["valence"],
            tempo=row["tempo"],
            acousticness=row["acousticness"],
        )

    def get_all(self) -> list[Track]:
        """Get all tracks."""
        rows = self.conn.execute("SELECT * FROM tracks").fetchall()
        tracks = []
        for row in rows:
            # Convert Row to dict for .get() support
            row_dict = dict(row)
            # Deserialize genres and lastfm_tags from JSON
            genres = json.loads(row_dict.get("genres", "[]"))
            lastfm_tags = json.loads(row_dict.get("lastfm_tags") or "[]")
            tracks.append(
                Track(
                    id=row["id"],
                    name=row["name"],
                    artist=row["artist"],
                    duration_ms=row["duration_ms"],
                    popularity=row_dict.get("popularity", 0),
                    genres=genres,
                    lastfm_tags=lastfm_tags,
                    release_year=row_dict.get("release_year", 0),
                    explicit=bool(row_dict.get("explicit", False)),
                    energy=row["energy"],
                    danceability=row["danceability"],
                    valence=row["valence"],
                    tempo=row["tempo"],
                    acousticness=row["acousticness"],
                )
            )
        return tracks

    def update_lastfm_tags(self, track_id: str, tags: list[str]) -> None:
        """Update Last.fm tags for a track."""
        self.conn.execute(
            "UPDATE tracks SET lastfm_tags = ? WHERE id = ?",
            (json.dumps(tags), track_id),
        )
        self.conn.commit()

    def get_tracks_without_lastfm_tags(self, limit: int = 100) -> list[Track]:
        """Get tracks that don't have Last.fm tags yet."""
        rows = self.conn.execute(
            """
            SELECT * FROM tracks
            WHERE lastfm_tags IS NULL OR lastfm_tags = '[]'
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        tracks = []
        for row in rows:
            row_dict = dict(row)
            genres = json.loads(row_dict.get("genres", "[]"))
            tracks.append(
                Track(
                    id=row["id"],
                    name=row["name"],
                    artist=row["artist"],
                    duration_ms=row["duration_ms"],
                    popularity=row_dict.get("popularity", 0),
                    genres=genres,
                    lastfm_tags=[],
                    release_year=row_dict.get("release_year", 0),
                    explicit=bool(row_dict.get("explicit", False)),
                    energy=row["energy"],
                    danceability=row["danceability"],
                    valence=row["valence"],
                    tempo=row["tempo"],
                    acousticness=row["acousticness"],
                )
            )
        return tracks

    def count(self) -> int:
        """Get the total number of tracks."""
        row = self.conn.execute("SELECT COUNT(*) as cnt FROM tracks").fetchone()
        return row["cnt"]

    def count_with_lastfm_tags(self) -> int:
        """Get the number of tracks with Last.fm tags."""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM tracks WHERE lastfm_tags IS NOT NULL AND lastfm_tags != '[]'"
        ).fetchone()
        return row["cnt"]


class HistoryRepository:
    """Repository for listening history operations."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def add(
        self,
        track_id: str,
        progress_percent: float,
        was_skipped: bool,
        mood_popularity: Optional[float] = None,
        mood_release_year: Optional[float] = None,
        mood_explicit: Optional[float] = None,
        mood_genre_count: Optional[float] = None,
        mood_time_of_day: Optional[float] = None,
        mood_genres: Optional[Union[list[str], set[str]]] = None,
        # Legacy mood parameters (kept for backward compatibility)
        mood_energy: Optional[float] = None,
        mood_danceability: Optional[float] = None,
        mood_valence: Optional[float] = None,
        mood_tempo: Optional[float] = None,
        mood_acousticness: Optional[float] = None,
    ) -> int:
        """Add a listening history entry."""
        # Serialize mood_genres as JSON
        genres_json = json.dumps(list(mood_genres)) if mood_genres else "[]"

        cursor = self.conn.execute(
            """
            INSERT INTO listening_history
            (track_id, progress_percent, was_skipped, mood_popularity, mood_release_year,
             mood_explicit, mood_genre_count, mood_time_of_day, mood_genres,
             mood_energy, mood_danceability, mood_valence, mood_tempo, mood_acousticness)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                track_id,
                progress_percent,
                was_skipped,
                mood_popularity,
                mood_release_year,
                mood_explicit,
                mood_genre_count,
                mood_time_of_day,
                genres_json,
                mood_energy,
                mood_danceability,
                mood_valence,
                mood_tempo,
                mood_acousticness,
            ),
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_recent(self, limit: int = 10) -> list[dict]:
        """Get recent listening history."""
        rows = self.conn.execute(
            """
            SELECT h.*, t.name, t.artist, t.energy, t.danceability, t.valence,
                   t.tempo, t.acousticness
            FROM listening_history h
            JOIN tracks t ON h.track_id = t.id
            ORDER BY h.started_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        return [dict(row) for row in rows]

    def get_training_data(self) -> list[dict]:
        """Get all history entries with mood data for training."""
        rows = self.conn.execute(
            """
            SELECT h.*, t.energy, t.danceability, t.valence, t.tempo, t.acousticness,
                   t.popularity, t.genres, t.lastfm_tags, t.release_year, t.explicit
            FROM listening_history h
            JOIN tracks t ON h.track_id = t.id
            WHERE h.mood_popularity IS NOT NULL
            ORDER BY h.started_at ASC
            """
        ).fetchall()

        result = []
        for row in rows:
            row_dict = dict(row)
            # Deserialize mood_genres, track genres, and lastfm_tags from JSON
            row_dict["mood_genres"] = json.loads(row_dict.get("mood_genres") or "[]")
            track_genres = json.loads(row_dict.get("genres") or "[]")
            lastfm_tags = json.loads(row_dict.get("lastfm_tags") or "[]")
            # Combine genres and lastfm_tags for richer tag matching
            row_dict["track_genres"] = list(dict.fromkeys(track_genres + lastfm_tags))
            result.append(row_dict)

        return result

    def count(self) -> int:
        """Get the total number of history entries."""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM listening_history"
        ).fetchone()
        return row["cnt"]

    def count_skips(self) -> int:
        """Get the number of skipped tracks."""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM listening_history WHERE was_skipped = 1"
        ).fetchone()
        return row["cnt"]

    def count_listens(self) -> int:
        """Get the number of fully listened tracks."""
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM listening_history WHERE was_skipped = 0"
        ).fetchone()
        return row["cnt"]


class ModelRepository:
    """Repository for model state persistence."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save_state(self, state_dict: bytes, training_samples: int) -> None:
        """Save the model state."""
        self.conn.execute(
            """
            INSERT INTO model_state (id, state_dict, training_samples, updated_at)
            VALUES (1, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                state_dict = excluded.state_dict,
                training_samples = excluded.training_samples,
                updated_at = CURRENT_TIMESTAMP
            """,
            (state_dict, training_samples),
        )
        self.conn.commit()

    def load_state(self) -> Optional[tuple[bytes, int]]:
        """Load the model state.

        Returns:
            Tuple of (state_dict bytes, training_samples) or None if not saved
        """
        row = self.conn.execute(
            "SELECT state_dict, training_samples FROM model_state WHERE id = 1"
        ).fetchone()

        if not row or not row["state_dict"]:
            return None

        return row["state_dict"], row["training_samples"]

    def get_training_samples(self) -> int:
        """Get the number of training samples."""
        row = self.conn.execute(
            "SELECT training_samples FROM model_state WHERE id = 1"
        ).fetchone()
        return row["training_samples"] if row else 0
