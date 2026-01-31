"""Spotify OAuth authentication handling."""

import os
from pathlib import Path
from typing import Optional

import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Required Spotify scopes for the application
SCOPES = [
    "user-library-read",
    "user-read-playback-state",
    "user-read-currently-playing",
    "user-read-recently-played",
]


class SpotifyAuth:
    """Handles Spotify OAuth authentication."""

    def __init__(self, cache_path: Optional[Path] = None):
        """Initialize the auth handler.

        Args:
            cache_path: Path to store the token cache. Defaults to ~/.vibes_token
        """
        self.cache_path = cache_path or Path.home() / ".vibes_token"
        self._validate_credentials()

    def _validate_credentials(self) -> None:
        """Validate that required environment variables are set."""
        required = ["SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "SPOTIPY_REDIRECT_URI"]
        missing = [var for var in required if not os.getenv(var)]

        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}. "
                "Please set them in your .env file."
            )

    def _create_oauth(self) -> SpotifyOAuth:
        """Create a SpotifyOAuth instance."""
        return SpotifyOAuth(
            client_id=os.getenv("SPOTIPY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIPY_CLIENT_SECRET"),
            redirect_uri=os.getenv("SPOTIPY_REDIRECT_URI"),
            scope=" ".join(SCOPES),
            cache_path=str(self.cache_path),
            open_browser=True,
        )

    def authenticate(self) -> spotipy.Spotify:
        """Authenticate with Spotify and return a client instance.

        This will open a browser for OAuth if needed.

        Returns:
            An authenticated Spotipy client
        """
        oauth = self._create_oauth()
        return spotipy.Spotify(auth_manager=oauth)

    def get_client(self) -> spotipy.Spotify:
        """Get an authenticated Spotify client.

        Uses cached token if available, otherwise authenticates.

        Returns:
            An authenticated Spotipy client
        """
        return self.authenticate()

    def is_authenticated(self) -> bool:
        """Check if we have a valid cached token."""
        if not self.cache_path.exists():
            return False

        oauth = self._create_oauth()
        token_info = oauth.get_cached_token()
        return token_info is not None

    def clear_cache(self) -> None:
        """Clear the cached token."""
        if self.cache_path.exists():
            self.cache_path.unlink()
