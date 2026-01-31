"""Spotify API client wrapper."""

import time
from typing import Iterator, Optional

import spotipy

from vibes.spotify.models import Track, PlaybackState


class SpotifyClient:
    """High-level wrapper around the Spotify API."""

    def __init__(self, spotify: spotipy.Spotify):
        """Initialize the client with an authenticated Spotipy instance."""
        self._sp = spotify

    def get_current_playback(self) -> Optional[PlaybackState]:
        """Get the current playback state.

        Returns:
            PlaybackState if something is playing, None otherwise
        """
        playback = self._sp.current_playback()
        if not playback or not playback.get("item"):
            return None

        track_data = playback["item"]
        track = Track.from_spotify_data(track_data)

        return PlaybackState(
            is_playing=playback.get("is_playing", False),
            track=track,
            progress_ms=playback.get("progress_ms", 0),
            timestamp=time.time(),
        )

    def get_saved_tracks(self, limit: int = 50) -> Iterator[Track]:
        """Iterate over all saved tracks in the user's library with metadata.

        Args:
            limit: Number of tracks to fetch per API call

        Yields:
            Track objects from the library with metadata
        """
        offset = 0
        while True:
            results = self._sp.current_user_saved_tracks(limit=limit, offset=offset)
            items = results.get("items", [])

            if not items:
                break

            for item in items:
                track_data = item.get("track")
                if track_data:
                    # Fetch artist genres for each track
                    if track_data.get("artists") and len(track_data["artists"]) > 0:
                        artist_id = track_data["artists"][0]["id"]
                        try:
                            artist_data = self._sp.artist(artist_id)
                            track_data["artists"][0]["genres"] = artist_data.get("genres", [])
                        except Exception:
                            track_data["artists"][0]["genres"] = []

                    yield Track.from_spotify_data(track_data)

            offset += limit

            if offset >= results.get("total", 0):
                break

    def get_audio_features(self, track_ids: list[str]) -> dict[str, dict]:
        """Get audio features for multiple tracks.

        Args:
            track_ids: List of Spotify track IDs

        Returns:
            Dict mapping track IDs to their audio features
        """
        features = {}

        # Spotify API allows max 100 tracks per request
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i : i + 100]
            results = self._sp.audio_features(batch)

            for feature_data in results:
                if feature_data:
                    features[feature_data["id"]] = feature_data

        return features

    def get_track_with_features(self, track_id: str) -> Optional[Track]:
        """Get a single track with metadata features.

        Args:
            track_id: Spotify track ID

        Returns:
            Track with metadata populated, or None if not found
        """
        try:
            track_data = self._sp.track(track_id)

            # Fetch artist genres from the artist endpoint
            if track_data.get("artists") and len(track_data["artists"]) > 0:
                artist_id = track_data["artists"][0]["id"]
                try:
                    artist_data = self._sp.artist(artist_id)
                    # Inject genres into the artist object for Track.from_spotify_data
                    track_data["artists"][0]["genres"] = artist_data.get("genres", [])
                except Exception:
                    # If artist fetch fails, continue without genres
                    track_data["artists"][0]["genres"] = []

            return Track.from_spotify_data(track_data, None)
        except Exception:
            # Silently fail - error handling is done at the call site
            return None

    def get_user_profile(self) -> dict:
        """Get the current user's profile."""
        return self._sp.current_user()
