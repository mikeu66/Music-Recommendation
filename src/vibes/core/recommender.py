"""Recommendation engine combining all components."""

from typing import Optional

from vibes.spotify.models import Track
from vibes.ml.model import PreferenceModel
from vibes.ml.features import MoodState
from vibes.ml.predictor import Predictor
from vibes.database.repository import TrackRepository, ModelRepository


class Recommender:
    """High-level recommendation engine."""

    def __init__(
        self,
        track_repo: TrackRepository,
        model_repo: ModelRepository,
        model: PreferenceModel,
    ):
        """Initialize the recommender.

        Args:
            track_repo: Repository for track data
            model_repo: Repository for model state
            model: Trained preference model
        """
        self.track_repo = track_repo
        self.model_repo = model_repo
        self.model = model

        training_samples = model_repo.get_training_samples()
        self.predictor = Predictor(model, training_samples)

    def recommend(
        self,
        mood: MoodState,
        n: int = 5,
        exclude_ids: Optional[set[str]] = None,
    ) -> list[tuple[Track, float]]:
        """Get top-N recommendations for the current mood.

        Args:
            mood: Current mood state
            n: Number of recommendations to return
            exclude_ids: Track IDs to exclude (e.g., recently played)

        Returns:
            List of (track, score) tuples, sorted by score descending
        """
        all_tracks = self.track_repo.get_all()

        if exclude_ids:
            all_tracks = [t for t in all_tracks if t.id not in exclude_ids]

        if not all_tracks:
            return []

        scored = self.predictor.score_tracks(mood, all_tracks)
        return scored[:n]

    def get_strategy_name(self) -> str:
        """Get the name of the current recommendation strategy."""
        samples = self.predictor.training_samples

        if samples < Predictor.COLD_START_THRESHOLD:
            return "heuristic (cold start)"
        elif samples < Predictor.BLEND_THRESHOLD:
            blend = (samples - Predictor.COLD_START_THRESHOLD) / (
                Predictor.BLEND_THRESHOLD - Predictor.COLD_START_THRESHOLD
            )
            return f"blended ({blend:.0%} ML)"
        else:
            return "ML-driven"

    def update_training_samples(self, count: int) -> None:
        """Update the predictor's training sample count."""
        self.predictor.training_samples = count
