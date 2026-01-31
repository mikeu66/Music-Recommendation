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

    def extract_features(self, track: Track) -> np.ndarray:
        """Extract normalized features from a track.

        Args:
            track: Track with metadata

        Returns:
            Array of 4 normalized features:
            [popularity, year_recency, explicit, genre_count]
        """
        return np.array(
            [
                self.normalize_popularity(track.popularity),
                self.normalize_year_recency(track.release_year),
                float(track.explicit),
                self.normalize_genre_count(len(track.genres)),
            ],
            dtype=np.float32,
        )

    def extract_features_from_dict(
        self, features: dict, prefix: str = ""
    ) -> np.ndarray:
        """Extract normalized features from a dictionary.

        Args:
            features: Dictionary with feature values
            prefix: Optional prefix for keys (e.g., "mood_")

        Returns:
            Array of 4 normalized features
        """
        p = prefix
        return np.array(
            [
                features.get(f"{p}popularity", 50.0) / self.POPULARITY_MAX,
                self.normalize_year_recency(int(features.get(f"{p}release_year", 0))),
                float(features.get(f"{p}explicit", 0)),
                0.5,  # Genre count not stored in mood, use neutral value
            ],
            dtype=np.float32,
        )

    def combine_features(
        self, mood_features: np.ndarray, track_features: np.ndarray
    ) -> np.ndarray:
        """Combine mood and track features into a single input vector.

        Args:
            mood_features: Array of 4 mood features
            track_features: Array of 4 track features

        Returns:
            Combined array of 8 features
        """
        return np.concatenate([mood_features, track_features])


class MoodState:
    """Represents the user's current mood based on listening history metadata."""

    def __init__(self):
        self.popularity: float = 50.0  # Default middle popularity
        self.release_year: int = FeatureNormalizer.CURRENT_YEAR - 5  # Default to 5 years ago
        self.explicit: float = 0.0  # Default non-explicit
        self.genre_count: float = 2.0  # Default moderate genre diversity

    def to_array(self, normalizer: FeatureNormalizer) -> np.ndarray:
        """Convert mood state to normalized feature array."""
        return np.array(
            [
                normalizer.normalize_popularity(int(self.popularity)),
                normalizer.normalize_year_recency(self.release_year),
                self.explicit,
                normalizer.normalize_genre_count(int(self.genre_count)),
            ],
            dtype=np.float32,
        )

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

        # Compute weighted averages
        self.popularity = sum(w * t.popularity for w, t in zip(weights, tracks))
        self.release_year = int(sum(w * t.release_year for w, t in zip(weights, tracks)))
        self.explicit = sum(w * float(t.explicit) for w, t in zip(weights, tracks))
        self.genre_count = sum(w * len(t.genres) for w, t in zip(weights, tracks))

    def __repr__(self) -> str:
        return (
            f"MoodState(popularity={self.popularity:.0f}, release_year={self.release_year}, "
            f"explicit={self.explicit:.2f}, genre_count={self.genre_count:.1f})"
        )
