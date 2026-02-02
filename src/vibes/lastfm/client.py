"""Last.fm API client for fetching track tags."""

import os
import time
import hashlib
import urllib.parse
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# Last.fm API base URL
LASTFM_API_URL = "https://ws.audioscrobbler.com/2.0/"

# Rate limiting: Last.fm allows 5 requests/second
RATE_LIMIT_DELAY = 0.2  # 200ms between requests


class LastFmClient:
    """Client for fetching tag data from Last.fm API."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Last.fm client.

        Args:
            api_key: Last.fm API key. If not provided, reads from LASTFM_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("LASTFM_API_KEY")
        self._last_request_time = 0.0

        if not self.api_key:
            raise ValueError(
                "Last.fm API key not found. Set LASTFM_API_KEY in your .env file. "
                "Get a free API key at: https://www.last.fm/api/account/create"
            )

    def _rate_limit(self) -> None:
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < RATE_LIMIT_DELAY:
            time.sleep(RATE_LIMIT_DELAY - elapsed)
        self._last_request_time = time.time()

    def _make_request(self, method: str, **params) -> Optional[dict]:
        """Make a request to the Last.fm API.

        Args:
            method: API method name (e.g., 'track.getTopTags')
            **params: Additional parameters for the request

        Returns:
            JSON response dict, or None if request failed
        """
        self._rate_limit()

        params.update({
            "method": method,
            "api_key": self.api_key,
            "format": "json",
        })

        try:
            response = requests.get(LASTFM_API_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            # Check for Last.fm API errors
            if "error" in data:
                return None

            return data
        except (requests.RequestException, ValueError):
            return None

    def get_track_tags(
        self, artist: str, track: str, limit: int = 10
    ) -> list[dict]:
        """Get top tags for a track.

        Args:
            artist: Artist name
            track: Track name
            limit: Maximum number of tags to return

        Returns:
            List of tag dicts with 'name' and 'count' keys, sorted by count descending.
            Returns empty list if track not found or request failed.
        """
        data = self._make_request(
            "track.getTopTags",
            artist=artist,
            track=track,
        )

        if not data or "toptags" not in data:
            return []

        tags = data["toptags"].get("tag", [])

        # Handle case where single tag is returned as dict instead of list
        if isinstance(tags, dict):
            tags = [tags]

        # Sort by count and limit
        sorted_tags = sorted(
            tags,
            key=lambda t: int(t.get("count", 0)),
            reverse=True
        )[:limit]

        return [
            {"name": tag["name"].lower(), "count": int(tag.get("count", 0))}
            for tag in sorted_tags
            if tag.get("name")
        ]

    def get_track_tag_names(
        self, artist: str, track: str, limit: int = 10
    ) -> list[str]:
        """Get top tag names for a track.

        Convenience method that returns just tag names as strings.

        Args:
            artist: Artist name
            track: Track name
            limit: Maximum number of tags to return

        Returns:
            List of tag name strings, sorted by popularity
        """
        tags = self.get_track_tags(artist, track, limit)
        return [tag["name"] for tag in tags]

    def get_artist_tags(
        self, artist: str, limit: int = 10
    ) -> list[dict]:
        """Get top tags for an artist.

        Useful as a fallback when track-level tags aren't available.

        Args:
            artist: Artist name
            limit: Maximum number of tags to return

        Returns:
            List of tag dicts with 'name' and 'count' keys
        """
        data = self._make_request(
            "artist.getTopTags",
            artist=artist,
        )

        if not data or "toptags" not in data:
            return []

        tags = data["toptags"].get("tag", [])

        if isinstance(tags, dict):
            tags = [tags]

        sorted_tags = sorted(
            tags,
            key=lambda t: int(t.get("count", 0)),
            reverse=True
        )[:limit]

        return [
            {"name": tag["name"].lower(), "count": int(tag.get("count", 0))}
            for tag in sorted_tags
            if tag.get("name")
        ]

    def get_similar_tracks(
        self, artist: str, track: str, limit: int = 10
    ) -> list[dict]:
        """Get similar tracks.

        Args:
            artist: Artist name
            track: Track name
            limit: Maximum number of similar tracks to return

        Returns:
            List of similar track dicts with 'name', 'artist', and 'match' keys
        """
        data = self._make_request(
            "track.getSimilar",
            artist=artist,
            track=track,
            limit=limit,
        )

        if not data or "similartracks" not in data:
            return []

        tracks = data["similartracks"].get("track", [])

        if isinstance(tracks, dict):
            tracks = [tracks]

        return [
            {
                "name": t["name"],
                "artist": t["artist"]["name"] if isinstance(t.get("artist"), dict) else t.get("artist", ""),
                "match": float(t.get("match", 0)),
            }
            for t in tracks[:limit]
            if t.get("name")
        ]

    def is_configured(self) -> bool:
        """Check if the client has a valid API key configured."""
        return bool(self.api_key)


def get_lastfm_client() -> Optional[LastFmClient]:
    """Get a Last.fm client if API key is configured.

    Returns:
        LastFmClient instance, or None if not configured
    """
    try:
        return LastFmClient()
    except ValueError:
        return None
