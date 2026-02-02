"""Feature normalization for the ML model."""

import numpy as np
from datetime import datetime
from typing import Optional

from vibes.spotify.models import Track


class FeatureNormalizer:
    """Normalizes track metadata features for the neural network.

    Uses alternative metadata instead of audio features:
    - Popularity (0-100)
    - Release year recency (years since release)
    - Explicit flag (0 or 1)
    - Genre diversity (number of genres)
    - Genre overlap (Jaccard similarity with mood genres)
    - Time of day (hour normalized to [0, 1])
    """

    # Normalization parameters
    POPULARITY_MAX = 100.0
    YEAR_RECENCY_MAX = 50.0  # Max years back to consider
    GENRE_COUNT_MAX = 10.0  # Max genres to consider
    CURRENT_YEAR = datetime.now().year

    def normalize_popularity(self, popularity: int) -> float:
        """Normalize popularity to [0, 1] range."""
        return min(popularity / self.POPULARITY_MAX, 1.0)

    def normalize_year_recency(self, release_year: int) -> float:
        """Normalize year recency to [0, 1] range.

        0 = very old (50+ years), 1 = brand new
        """
        if release_year == 0:
            return 0.5  # Unknown year defaults to middle

        years_ago = self.CURRENT_YEAR - release_year
        # Clamp to max range and invert (newer = higher value)
        normalized = 1.0 - min(years_ago / self.YEAR_RECENCY_MAX, 1.0)
        return max(0.0, normalized)

    def normalize_genre_count(self, genre_count: int) -> float:
        """Normalize genre count to [0, 1] range."""
        return min(genre_count / self.GENRE_COUNT_MAX, 1.0)

    def normalize_time_of_day(self, hour: int) -> float:
        """Normalize hour to [0, 1] range.

        Maps 0-23 hours to 0.0-1.0 cyclically.
        """
        return hour / 24.0

    def calculate_genre_overlap(
        self, mood_genres: set[str], track_genres: list[str]
    ) -> float:
        """Calculate Jaccard similarity between mood and track genres.

        Args:
            mood_genres: Set of genre strings from recent listening
            track_genres: List of genres for the track

        Returns:
            Jaccard similarity [0, 1], or 0.5 if no genres available
        """
        if not mood_genres or not track_genres:
            return 0.5  # Neutral score when no genre data

        track_set = set(track_genres)
        intersection = len(mood_genres & track_set)
        union = len(mood_genres | track_set)

        if union == 0:
            return 0.5

        return intersection / union

    def extract_features(self, track: Track, mood_genres: Optional[set[str]] = None) -> np.ndarray:
        """Extract normalized features from a track.

        Args:
            track: Track with metadata
            mood_genres: Optional set of genres/tags from current mood for overlap calculation

        Returns:
            Array of 6 normalized features:
            [popularity, year_recency, explicit, tag_count, tag_overlap, time_of_day]
        """
        current_hour = datetime.now().hour
        # Use all_tags (genres + lastfm_tags) for richer matching
        all_tags = track.all_tags
        tag_overlap = self.calculate_genre_overlap(
            mood_genres or set(), all_tags
        )

        return np.array(
            [
                self.normalize_popularity(track.popularity),
                self.normalize_year_recency(track.release_year),
                float(track.explicit),
                self.normalize_genre_count(len(all_tags)),
                tag_overlap,
                self.normalize_time_of_day(current_hour),
            ],
            dtype=np.float32,
        )

    def extract_features_from_dict(
        self, features: dict, prefix: str = "", mood_genres: Optional[set[str]] = None,
        track_genres: Optional[list[str]] = None
    ) -> np.ndarray:
        """Extract normalized features from a dictionary.

        Args:
            features: Dictionary with feature values
            prefix: Optional prefix for keys (e.g., "mood_")
            mood_genres: Optional set of mood genres for overlap calculation
            track_genres: Optional list of track genres for overlap calculation

        Returns:
            Array of 6 normalized features
        """
        p = prefix

        # Calculate genre overlap if both are provided
        genre_overlap = 0.5  # Default neutral
        if mood_genres is not None and track_genres is not None:
            genre_overlap = self.calculate_genre_overlap(mood_genres, track_genres)
        elif f"{p}genre_overlap" in features:
            genre_overlap = features.get(f"{p}genre_overlap", 0.5)

        # Get time of day from features or use current time
        time_of_day = features.get(f"{p}time_of_day", datetime.now().hour / 24.0)

        return np.array(
            [
                features.get(f"{p}popularity", 50.0) / self.POPULARITY_MAX,
                self.normalize_year_recency(int(features.get(f"{p}release_year", 0))),
                float(features.get(f"{p}explicit", 0)),
                features.get(f"{p}genre_count", 0.5),  # Genre count normalized
                genre_overlap,
                time_of_day,
            ],
            dtype=np.float32,
        )

    def combine_features(
        self, mood_features: np.ndarray, track_features: np.ndarray
    ) -> np.ndarray:
        """Combine mood and track features into a single input vector.

        Args:
            mood_features: Array of 6 mood features
            track_features: Array of 6 track features

        Returns:
            Combined array of 12 features
        """
        return np.concatenate([mood_features, track_features])


class MoodState:
    """Represents the user's current mood based on listening history metadata."""

    def __init__(self):
        self.popularity: float = 50.0  # Default middle popularity
        self.release_year: int = FeatureNormalizer.CURRENT_YEAR - 5  # Default to 5 years ago
        self.explicit: float = 0.0  # Default non-explicit
        self.genre_count: float = 2.0  # Default moderate genre diversity
        self.genres: set[str] = set()  # Accumulated genres from recent tracks
        self.time_of_day: float = datetime.now().hour / 24.0  # Current time normalized

    def to_array(self, normalizer: FeatureNormalizer) -> np.ndarray:
        """Convert mood state to normalized feature array."""
        return np.array(
            [
                normalizer.normalize_popularity(int(self.popularity)),
                normalizer.normalize_year_recency(self.release_year),
                self.explicit,
                normalizer.normalize_genre_count(int(self.genre_count)),
                0.5,  # Genre overlap is track-specific, use neutral for mood baseline
                self.time_of_day,
            ],
            dtype=np.float32,
        )

    def get_genres(self) -> set[str]:
        """Get the accumulated mood genres for overlap calculation."""
        return self.genres

    def update_from_tracks(
        self, tracks: list[Track], window_size: int = 10
    ) -> None:
        """Update mood from recent tracks with exponential weighting.

        More recent tracks have higher weight.

        Args:
            tracks: List of recent tracks (most recent first)
            window_size: Maximum number of tracks to consider
        """
        if not tracks:
            return

        tracks = tracks[:window_size]
        n = len(tracks)

        # Exponential weights: more recent = higher weight
        weights = np.array([0.9**i for i in range(n)], dtype=np.float32)
        weights /= weights.sum()

        # Compute weighted averages (use all_tags for tag count)
        self.popularity = sum(w * t.popularity for w, t in zip(weights, tracks))
        self.release_year = int(sum(w * t.release_year for w, t in zip(weights, tracks)))
        self.explicit = sum(w * float(t.explicit) for w, t in zip(weights, tracks))
        self.genre_count = sum(w * len(t.all_tags) for w, t in zip(weights, tracks))

        # Accumulate all tags (genres + lastfm_tags) from recent tracks
        self.genres = set()
        for track in tracks:
            self.genres.update(track.all_tags)

        # Update time of day to current
        self.time_of_day = datetime.now().hour / 24.0

    def __repr__(self) -> str:
        hour = int(self.time_of_day * 24)
        return (
            f"MoodState(popularity={self.popularity:.0f}, release_year={self.release_year}, "
            f"explicit={self.explicit:.2f}, genre_count={self.genre_count:.1f}, "
            f"genres={len(self.genres)}, hour={hour})"
        )
