"""Spotify integration module."""

from vibes.spotify.auth import SpotifyAuth
from vibes.spotify.client import SpotifyClient
from vibes.spotify.models import Track, PlaybackState

__all__ = ["SpotifyAuth", "SpotifyClient", "Track", "PlaybackState"]
