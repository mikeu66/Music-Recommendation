"""Playback polling for real-time monitoring."""

import time
from typing import Callable, Optional

from vibes.spotify.client import SpotifyClient
from vibes.spotify.models import PlaybackState


class PlaybackPoller:
    """Polls Spotify for playback state changes."""

    def __init__(
        self,
        client: SpotifyClient,
        poll_interval: float = 5.0,
        on_track_change: Optional[Callable[[PlaybackState, PlaybackState], None]] = None,
        on_playback_update: Optional[Callable[[PlaybackState], None]] = None,
    ):
        """Initialize the poller.

        Args:
            client: Spotify client instance
            poll_interval: Seconds between polls
            on_track_change: Callback when track changes (prev_state, new_state)
            on_playback_update: Callback on each poll with playback state
        """
        self.client = client
        self.poll_interval = poll_interval
        self.on_track_change = on_track_change
        self.on_playback_update = on_playback_update

        self._running = False
        self._last_state: Optional[PlaybackState] = None

    def start(self) -> None:
        """Start the polling loop."""
        self._running = True

        while self._running:
            try:
                current_state = self.client.get_current_playback()

                if current_state:
                    # Check for track change
                    if self._last_state and current_state.track:
                        if (
                            self._last_state.track
                            and self._last_state.track.id != current_state.track.id
                        ):
                            if self.on_track_change:
                                self.on_track_change(self._last_state, current_state)

                    # Call update callback
                    if self.on_playback_update:
                        self.on_playback_update(current_state)

                    self._last_state = current_state

            except Exception as e:
                # Log error but continue polling
                print(f"Polling error: {e}")

            time.sleep(self.poll_interval)

    def stop(self) -> None:
        """Stop the polling loop."""
        self._running = False

    @property
    def last_state(self) -> Optional[PlaybackState]:
        """Get the last observed playback state."""
        return self._last_state
