"""Mood tracking based on listening history."""

from typing import Optional

from vibes.spotify.models import Track
from vibes.ml.features import MoodState
from vibes.database.repository import TrackRepository, HistoryRepository


class MoodTracker:
    """Tracks and computes the user's current mood state."""

    def __init__(
        self,
        track_repo: TrackRepository,
        history_repo: HistoryRepository,
        window_size: int = 10,
    ):
        """Initialize the mood tracker.

        Args:
            track_repo: Repository for track data
            history_repo: Repository for listening history
            window_size: Number of recent tracks to consider
        """
        self.track_repo = track_repo
        self.history_repo = history_repo
        self.window_size = window_size
        self._mood = MoodState()
        self._recent_tracks: list[Track] = []

    def update(self, track: Track) -> None:
        """Update mood with a newly played track.

        Args:
            track: Track that was just played
        """
        self._recent_tracks.insert(0, track)
        self._recent_tracks = self._recent_tracks[: self.window_size]
        self._mood.update_from_tracks(self._recent_tracks, self.window_size)

    def get_mood(self) -> MoodState:
        """Get the current mood state."""
        return self._mood

    def load_from_history(self) -> None:
        """Load mood from recent listening history."""
        history = self.history_repo.get_recent(self.window_size)

        if not history:
            return

        tracks = []
        for entry in history:
            track = self.track_repo.get_by_id(entry["track_id"])
            if track:
                tracks.append(track)

        if tracks:
            self._recent_tracks = tracks
            self._mood.update_from_tracks(tracks, self.window_size)

    def get_mood_dict(self) -> dict:
        """Get mood as a dictionary for database storage."""
        return {
            "mood_popularity": self._mood.popularity,
            "mood_release_year": self._mood.release_year,
            "mood_explicit": self._mood.explicit,
            "mood_genre_count": self._mood.genre_count,
            "mood_time_of_day": self._mood.time_of_day,
            "mood_genres": self._mood.genres,
        }
