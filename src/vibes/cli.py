"""CLI commands for Vibes."""

import sys
import signal
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.text import Text

from vibes.spotify.auth import SpotifyAuth
from vibes.spotify.client import SpotifyClient
from vibes.spotify.models import PlaybackState, Track
from vibes.database.connection import get_connection
from vibes.database.schema import init_schema
from vibes.database.repository import TrackRepository, HistoryRepository, ModelRepository
from vibes.database.migrate import migrate_to_metadata_features
from vibes.ml.model import PreferenceModel
from vibes.ml.features import FeatureNormalizer
from vibes.ml.trainer import OnlineTrainer
from vibes.core.poller import PlaybackPoller
from vibes.core.detector import SkipDetector, ListeningEvent
from vibes.core.mood import MoodTracker
from vibes.core.recommender import Recommender
from vibes.lastfm.client import get_lastfm_client

console = Console()


def get_spotify_client() -> SpotifyClient:
    """Get an authenticated Spotify client."""
    auth = SpotifyAuth()
    sp = auth.get_client()
    return SpotifyClient(sp)


def init_database():
    """Initialize database and return connection with repositories."""
    conn = get_connection()
    init_schema(conn)
    # Auto-migrate existing databases to new schema
    migrate_to_metadata_features(conn)
    return conn


@click.group()
def cli():
    """Vibes - Learn your music preferences in real-time."""
    pass


@cli.command()
def auth():
    """Authenticate with Spotify."""
    console.print("\n[bold blue]🎵 Vibes - Spotify Authentication[/bold blue]\n")

    try:
        auth = SpotifyAuth()

        if auth.is_authenticated():
            console.print("[green]✓[/green] Already authenticated!")
            client = SpotifyClient(auth.get_client())
            profile = client.get_user_profile()
            console.print(f"  Logged in as: [cyan]{profile['display_name']}[/cyan]")
        else:
            console.print("Opening browser for Spotify login...")
            client = SpotifyClient(auth.get_client())
            profile = client.get_user_profile()
            console.print(f"\n[green]✓[/green] Successfully authenticated!")
            console.print(f"  Logged in as: [cyan]{profile['display_name']}[/cyan]")

    except ValueError as e:
        console.print(f"\n[red]Error:[/red] {e}")
        console.print("\nPlease create a .env file with your Spotify credentials.")
        console.print("See .env.example for the required format.")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
def sync():
    """Sync library and fetch audio features."""
    console.print("\n[bold blue]🎵 Vibes - Library Sync[/bold blue]\n")

    try:
        client = get_spotify_client()
        conn = init_database()
        track_repo = TrackRepository(conn)

        # Fetch saved tracks
        console.print("Fetching saved tracks from Spotify...")

        tracks = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Loading library...", total=None)

            for track in client.get_saved_tracks():
                tracks.append(track)
                progress.update(task, description=f"Loaded {len(tracks)} tracks...")

        console.print(f"\n[green]✓[/green] Found {len(tracks)} tracks in your library")

        # Save tracks with metadata to database
        console.print("\nSaving tracks to database...")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Saving tracks...", total=len(tracks))

            for track in tracks:
                track_repo.upsert(track)
                progress.advance(task)

        console.print(f"\n[green]✓[/green] Synced {len(tracks)} tracks to database")

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
def monitor():
    """Start real-time playback monitoring."""
    console.print("\n[bold blue]🎵 Vibes - Playback Monitor[/bold blue]\n")
    console.print("Monitoring your Spotify playback. Press Ctrl+C to stop.\n")

    try:
        client = get_spotify_client()
        conn = init_database()

        track_repo = TrackRepository(conn)
        history_repo = HistoryRepository(conn)
        model_repo = ModelRepository(conn)

        model = PreferenceModel()
        trainer = OnlineTrainer(model, model_repo, history_repo)
        detector = SkipDetector()
        mood_tracker = MoodTracker(track_repo, history_repo)
        normalizer = FeatureNormalizer()

        # Load existing mood from history
        mood_tracker.load_from_history()

        def on_track_change(prev: PlaybackState, current: PlaybackState):
            event = detector.detect(prev, current)
            if not event:
                return

            # Ensure track is in database
            if prev.track:
                full_track = client.get_track_with_features(prev.track.id)
                if full_track:
                    track_repo.upsert(full_track)
                    event = ListeningEvent(
                        track=full_track,
                        progress_percent=event.progress_percent,
                        was_skipped=event.was_skipped,
                    )
                else:
                    # If we can't get audio features, use the basic track data
                    # This prevents FOREIGN KEY constraint failures
                    console.print(
                        f"[yellow]Warning: Could not fetch audio features for {prev.track.name}. Using defaults.[/yellow]"
                    )
                    track_repo.upsert(prev.track)

            # Get current mood
            mood = mood_tracker.get_mood()
            mood_dict = mood_tracker.get_mood_dict()

            # Record to database
            history_repo.add(
                track_id=event.track.id,
                progress_percent=event.progress_percent,
                was_skipped=event.was_skipped,
                **mood_dict,
            )

            # Update mood with the new track
            mood_tracker.update(event.track)

            # Record for training (pass mood genres for genre overlap calculation)
            track_features = normalizer.extract_features(event.track, mood_genres=mood.get_genres())
            mood_features = mood.to_array(normalizer)
            trainer.record_event(track_features, mood_features, not event.was_skipped)

            # Display event
            status = "[red]⏭ Skipped[/red]" if event.was_skipped else "[green]✓ Listened[/green]"
            console.print(
                f"{status} {event.track.name} by {event.track.artist} "
                f"({event.progress_percent:.0f}%)"
            )

        def on_playback_update(state: PlaybackState):
            pass  # Could add live progress display here

        poller = PlaybackPoller(
            client,
            poll_interval=5.0,
            on_track_change=on_track_change,
            on_playback_update=on_playback_update,
        )

        # Handle Ctrl+C gracefully
        def signal_handler(sig, frame):
            console.print("\n\n[yellow]Stopping monitor...[/yellow]")
            poller.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        # Start polling
        poller.start()

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
def status():
    """Show current mood state."""
    console.print("\n[bold blue]🎵 Vibes - Current Status[/bold blue]\n")

    try:
        conn = init_database()
        track_repo = TrackRepository(conn)
        history_repo = HistoryRepository(conn)
        model_repo = ModelRepository(conn)

        mood_tracker = MoodTracker(track_repo, history_repo)
        mood_tracker.load_from_history()
        mood = mood_tracker.get_mood()

        # Create mood panel
        mood_text = Text()
        mood_text.append(f"Popularity:   ", style="dim")
        mood_text.append(f"{mood.popularity:.0f}/100\n", style="cyan")
        mood_text.append(f"Release Year: ", style="dim")
        mood_text.append(f"{mood.release_year}\n", style="cyan")
        mood_text.append(f"Explicit:     ", style="dim")
        mood_text.append(f"{mood.explicit:.1%}\n", style="cyan")
        mood_text.append(f"Genre Count:  ", style="dim")
        mood_text.append(f"{mood.genre_count:.1f}\n", style="cyan")
        mood_text.append(f"Mood Genres:  ", style="dim")
        genres_preview = ", ".join(list(mood.genres)[:5]) if mood.genres else "(none)"
        if len(mood.genres) > 5:
            genres_preview += f" (+{len(mood.genres) - 5} more)"
        mood_text.append(f"{genres_preview}\n", style="cyan")
        mood_text.append(f"Time of Day:  ", style="dim")
        hour = int(mood.time_of_day * 24)
        mood_text.append(f"{hour}:00", style="cyan")

        panel = Panel(mood_text, title="Current Mood", border_style="blue")
        console.print(panel)

        # Show model info
        samples = model_repo.get_training_samples()
        model = PreferenceModel()
        recommender = Recommender(track_repo, model_repo, model)
        recommender.update_training_samples(samples)

        console.print(f"\n[dim]Training samples:[/dim] {samples}")
        console.print(f"[dim]Strategy:[/dim] {recommender.get_strategy_name()}")

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.option("-n", "--count", default=5, help="Number of recommendations")
def recommend(count: int):
    """Get song recommendations based on current mood."""
    console.print("\n[bold blue]🎵 Vibes - Recommendations[/bold blue]\n")

    try:
        conn = init_database()
        track_repo = TrackRepository(conn)
        history_repo = HistoryRepository(conn)
        model_repo = ModelRepository(conn)

        if track_repo.count() == 0:
            console.print("[yellow]No tracks in database. Run 'vibes sync' first.[/yellow]")
            sys.exit(1)

        # Load mood and model
        mood_tracker = MoodTracker(track_repo, history_repo)
        mood_tracker.load_from_history()
        mood = mood_tracker.get_mood()

        model = PreferenceModel()
        samples = model_repo.get_training_samples()

        # Try to load saved model state
        state = model_repo.load_state()
        if state:
            import io
            import torch
            state_bytes, _ = state
            buffer = io.BytesIO(state_bytes)
            state_dict = torch.load(buffer, weights_only=True)
            model.load_state_dict(state_dict)

        recommender = Recommender(track_repo, model_repo, model)
        recommender.update_training_samples(samples)

        # Get recently played to exclude
        recent = history_repo.get_recent(20)
        exclude_ids = {entry["track_id"] for entry in recent}

        # Get recommendations
        recommendations = recommender.recommend(mood, n=count, exclude_ids=exclude_ids)

        if not recommendations:
            console.print("[yellow]No recommendations available.[/yellow]")
            sys.exit(0)

        # Display as table
        table = Table(title=f"Top {len(recommendations)} Recommendations")
        table.add_column("#", style="dim", width=3)
        table.add_column("Track", style="cyan")
        table.add_column("Artist", style="green")
        table.add_column("Score", justify="right", style="magenta")

        for i, (track, score) in enumerate(recommendations, 1):
            table.add_row(str(i), track.name, track.artist, f"{score:.2%}")

        console.print(table)
        console.print(f"\n[dim]Strategy: {recommender.get_strategy_name()}[/dim]")

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
def stats():
    """View listening statistics."""
    console.print("\n[bold blue]🎵 Vibes - Statistics[/bold blue]\n")

    try:
        conn = init_database()
        track_repo = TrackRepository(conn)
        history_repo = HistoryRepository(conn)
        model_repo = ModelRepository(conn)

        total_tracks = track_repo.count()
        total_history = history_repo.count()
        total_skips = history_repo.count_skips()
        total_listens = history_repo.count_listens()
        training_samples = model_repo.get_training_samples()

        # Stats table
        table = Table(title="Library & Listening Stats")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right", style="green")

        table.add_row("Tracks in Library", str(total_tracks))
        table.add_row("Listening Events", str(total_history))
        table.add_row("Songs Skipped", str(total_skips))
        table.add_row("Songs Listened", str(total_listens))

        if total_history > 0:
            skip_rate = (total_skips / total_history) * 100
            table.add_row("Skip Rate", f"{skip_rate:.1f}%")

        table.add_row("Training Samples", str(training_samples))

        console.print(table)

        # Recent history
        if total_history > 0:
            console.print("\n[bold]Recent Listening History[/bold]\n")

            recent = history_repo.get_recent(10)
            history_table = Table()
            history_table.add_column("Track", style="cyan")
            history_table.add_column("Artist", style="green")
            history_table.add_column("Status", justify="center")

            for entry in recent:
                status = "[red]Skipped[/red]" if entry["was_skipped"] else "[green]Listened[/green]"
                history_table.add_row(entry["name"], entry["artist"], status)

            console.print(history_table)

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.option("-n", "--count", default=100, help="Number of tracks to enrich per run")
def enrich(count: int):
    """Enrich tracks with Last.fm tags for better recommendations."""
    console.print("\n[bold blue]🎵 Vibes - Last.fm Tag Enrichment[/bold blue]\n")

    try:
        lastfm = get_lastfm_client()
        if not lastfm:
            console.print(
                "[yellow]Last.fm API key not configured.[/yellow]\n"
                "To enable tag enrichment:\n"
                "1. Get a free API key at: https://www.last.fm/api/account/create\n"
                "2. Add to your .env file: LASTFM_API_KEY=your_key_here"
            )
            sys.exit(1)

        conn = init_database()
        track_repo = TrackRepository(conn)

        # Get tracks without Last.fm tags
        tracks = track_repo.get_tracks_without_lastfm_tags(limit=count)

        if not tracks:
            console.print("[green]✓[/green] All tracks already have Last.fm tags!")
            total = track_repo.count()
            enriched = track_repo.count_with_lastfm_tags()
            console.print(f"  {enriched}/{total} tracks enriched")
            return

        console.print(f"Fetching Last.fm tags for {len(tracks)} tracks...")
        console.print("[dim]This may take a while due to API rate limiting.[/dim]\n")

        enriched_count = 0
        failed_count = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Enriching...", total=len(tracks))

            for track in tracks:
                try:
                    tags = lastfm.get_track_tag_names(track.artist, track.name, limit=10)

                    if not tags:
                        # Fallback to artist tags if track tags not found
                        tags = [t["name"] for t in lastfm.get_artist_tags(track.artist, limit=5)]

                    if tags:
                        track_repo.update_lastfm_tags(track.id, tags)
                        enriched_count += 1
                    else:
                        failed_count += 1

                except Exception:
                    failed_count += 1

                progress.update(
                    task,
                    advance=1,
                    description=f"Enriched {enriched_count} tracks..."
                )

        console.print(f"\n[green]✓[/green] Enrichment complete!")
        console.print(f"  Tags added: {enriched_count}")
        console.print(f"  Not found: {failed_count}")

        total = track_repo.count()
        total_enriched = track_repo.count_with_lastfm_tags()
        console.print(f"  Total enriched: {total_enriched}/{total} tracks")

    except Exception as e:
        console.print(f"\n[red]Error:[/red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    cli()
