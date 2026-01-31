"""Skip and listen detection logic."""

from dataclasses import dataclass
from typing import Optional

from vibes.spotify.models import PlaybackState, Track


@dataclass
class ListeningEvent:
    """Represents a completed listening event."""

    track: Track
    progress_percent: float
    was_skipped: bool


class SkipDetector:
    """Detects whether a song was skipped or fully listened to.

    Uses a threshold-based approach:
    - If progress < 75% when track changes → skip
    - If progress >= 75% when track changes → listen
    """

    SKIP_THRESHOLD = 75.0  # percentage

    def __init__(self, skip_threshold: float = 75.0):
        """Initialize the detector.

        Args:
            skip_threshold: Percentage threshold for skip detection
        """
        self.skip_threshold = skip_threshold

    def detect(
        self, previous_state: PlaybackState, new_state: PlaybackState
    ) -> Optional[ListeningEvent]:
        """Detect if the previous track was skipped.

        Args:
            previous_state: State before track change
            new_state: State after track change

        Returns:
            ListeningEvent if a track was completed, None otherwise
        """
        if not previous_state.track:
            return None

        # Different track means the previous one ended
        if not new_state.track or previous_state.track.id == new_state.track.id:
            return None

        progress = previous_state.progress_percent
        was_skipped = progress < self.skip_threshold

        return ListeningEvent(
            track=previous_state.track,
            progress_percent=progress,
            was_skipped=was_skipped,
        )

    def is_skip(self, progress_percent: float) -> bool:
        """Determine if a given progress percentage indicates a skip."""
        return progress_percent < self.skip_threshold
