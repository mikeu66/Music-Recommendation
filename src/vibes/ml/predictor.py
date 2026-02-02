"""Inference engine for making predictions."""

import numpy as np
import torch

from vibes.ml.model import PreferenceModel
from vibes.ml.features import FeatureNormalizer, MoodState
from vibes.spotify.models import Track


class Predictor:
    """Handles prediction and scoring of tracks."""

    # Bootstrap thresholds
    COLD_START_THRESHOLD = 20
    BLEND_THRESHOLD = 50

    def __init__(self, model: PreferenceModel, training_samples: int = 0):
        """Initialize the predictor.

        Args:
            model: Trained preference model
            training_samples: Number of samples model was trained on
        """
        self.model = model
        self.normalizer = FeatureNormalizer()
        self.training_samples = training_samples

    def predict(self, mood: MoodState, track: Track) -> float:
        """Predict how much the user will enjoy a track.

        Uses bootstrap strategy:
        - < 20 samples: pure heuristic (cosine similarity)
        - 20-50 samples: blend heuristic and ML
        - > 50 samples: pure ML

        Args:
            mood: Current mood state
            track: Track to score

        Returns:
            Score between 0 and 1 (probability of enjoyment)
        """
        heuristic_score = self._heuristic_score(mood, track)

        if self.training_samples < self.COLD_START_THRESHOLD:
            return heuristic_score

        ml_score = self._ml_score(mood, track)

        if self.training_samples < self.BLEND_THRESHOLD:
            # Linear blend from heuristic to ML
            blend_factor = (
                self.training_samples - self.COLD_START_THRESHOLD
            ) / (self.BLEND_THRESHOLD - self.COLD_START_THRESHOLD)
            return (1 - blend_factor) * heuristic_score + blend_factor * ml_score

        return ml_score

    def _heuristic_score(self, mood: MoodState, track: Track) -> float:
        """Score a track using cosine similarity to mood.

        Args:
            mood: Current mood state
            track: Track to score

        Returns:
            Similarity score between 0 and 1
        """
        mood_features = mood.to_array(self.normalizer)
        track_features = self.normalizer.extract_features(track, mood_genres=mood.get_genres())

        # Cosine similarity
        dot_product = np.dot(mood_features, track_features)
        norm_mood = np.linalg.norm(mood_features)
        norm_track = np.linalg.norm(track_features)

        if norm_mood == 0 or norm_track == 0:
            return 0.5

        similarity = dot_product / (norm_mood * norm_track)

        # Convert from [-1, 1] to [0, 1]
        return (similarity + 1) / 2

    def _ml_score(self, mood: MoodState, track: Track) -> float:
        """Score a track using the neural network.

        Args:
            mood: Current mood state
            track: Track to score

        Returns:
            Predicted probability of enjoyment
        """
        mood_features = mood.to_array(self.normalizer)
        track_features = self.normalizer.extract_features(track, mood_genres=mood.get_genres())
        combined = self.normalizer.combine_features(mood_features, track_features)

        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(combined, dtype=torch.float32).unsqueeze(0)
            prediction = self.model(x)

        return prediction.item()

    def score_tracks(
        self, mood: MoodState, tracks: list[Track]
    ) -> list[tuple[Track, float]]:
        """Score multiple tracks and return sorted by score.

        Args:
            mood: Current mood state
            tracks: List of tracks to score

        Returns:
            List of (track, score) tuples, sorted by score descending
        """
        scored = [(track, self.predict(mood, track)) for track in tracks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
