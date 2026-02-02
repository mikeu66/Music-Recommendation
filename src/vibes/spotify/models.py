"""Data models for Spotify entities."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Track:
    """Represents a Spotify track with metadata features."""

    id: str
    name: str
    artist: str
    duration_ms: int
    # Alternative metadata (available in development mode)
    popularity: int = 0  # 0-100 popularity score
    genres: list[str] = None  # Artist genres (from Spotify)
    lastfm_tags: list[str] = None  # Track tags (from Last.fm)
    release_year: int = 0  # Year of release
    explicit: bool = False  # Explicit content flag
    # Legacy audio features (kept for backward compatibility, will be 0.0)
    energy: float = 0.0
    danceability: float = 0.0
    valence: float = 0.0
    tempo: float = 0.0
    acousticness: float = 0.0

    def __post_init__(self):
        """Initialize mutable default values."""
        if self.genres is None:
            self.genres = []
        if self.lastfm_tags is None:
            self.lastfm_tags = []

    @property
    def all_tags(self) -> list[str]:
        """Get combined genres and Last.fm tags (deduplicated)."""
        return list(dict.fromkeys(self.genres + self.lastfm_tags))

    @classmethod
    def from_spotify_data(
        cls, track_data: dict, audio_features: Optional[dict] = None
    ) -> "Track":
        """Create a Track from Spotify API response data."""
        artists = track_data.get("artists", [])
        artist_name = artists[0]["name"] if artists else "Unknown Artist"

        # Extract artist genres (from first artist)
        artist_genres = []
        if artists and len(artists) > 0:
            artist_genres = artists[0].get("genres", [])

        # Extract release year from album release date
        release_year = 0
        album = track_data.get("album", {})
        release_date = album.get("release_date", "")
        if release_date:
            try:
                release_year = int(release_date.split("-")[0])
            except (ValueError, IndexError):
                release_year = 0

        track = cls(
            id=track_data["id"],
            name=track_data["name"],
            artist=artist_name,
            duration_ms=track_data.get("duration_ms", 0),
            popularity=track_data.get("popularity", 0),
            genres=artist_genres,
            release_year=release_year,
            explicit=track_data.get("explicit", False),
        )

        # Keep audio features support for backward compatibility
        # (will be 0.0 since endpoint is blocked)
        if audio_features:
            track.energy = audio_features.get("energy", 0.0)
            track.danceability = audio_features.get("danceability", 0.0)
            track.valence = audio_features.get("valence", 0.0)
            track.tempo = audio_features.get("tempo", 0.0)
            track.acousticness = audio_features.get("acousticness", 0.0)

        return track


@dataclass
class PlaybackState:
    """Represents the current Spotify playback state."""

    is_playing: bool
    track: Optional[Track]
    progress_ms: int
    timestamp: float

    @property
    def progress_percent(self) -> float:
        """Calculate progress as a percentage of track duration."""
        if not self.track or self.track.duration_ms == 0:
            return 0.0
        return (self.progress_ms / self.track.duration_ms) * 100
