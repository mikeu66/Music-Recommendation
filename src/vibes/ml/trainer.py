"""Online learning trainer for the preference model."""

import io
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from vibes.ml.model import PreferenceModel
from vibes.ml.features import FeatureNormalizer
from vibes.database.repository import ModelRepository, HistoryRepository


class OnlineTrainer:
    """Handles online learning for the preference model.

    Retrains the model incrementally as new data arrives.
    """

    def __init__(
        self,
        model: PreferenceModel,
        model_repo: ModelRepository,
        history_repo: HistoryRepository,
        retrain_interval: int = 10,
        learning_rate: float = 0.001,
        epochs_per_retrain: int = 10,
    ):
        """Initialize the trainer.

        Args:
            model: The preference model to train
            model_repo: Repository for saving model state
            history_repo: Repository for training data
            retrain_interval: Retrain after this many new samples
            learning_rate: Learning rate for optimizer
            epochs_per_retrain: Number of epochs per retraining session
        """
        self.model = model
        self.model_repo = model_repo
        self.history_repo = history_repo
        self.retrain_interval = retrain_interval
        self.learning_rate = learning_rate
        self.epochs_per_retrain = epochs_per_retrain

        self.normalizer = FeatureNormalizer()
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        self._samples_since_retrain = 0
        self._load_model_state()

    def _load_model_state(self) -> None:
        """Load saved model state if available."""
        state = self.model_repo.load_state()
        if state:
            state_bytes, training_samples = state
            buffer = io.BytesIO(state_bytes)
            state_dict = torch.load(buffer, weights_only=True)
            self.model.load_state_dict(state_dict)
            self._total_samples = training_samples
        else:
            self._total_samples = 0

    def _save_model_state(self) -> None:
        """Save current model state."""
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        self.model_repo.save_state(buffer.getvalue(), self._total_samples)

    def record_event(
        self,
        track_features: np.ndarray,
        mood_features: np.ndarray,
        enjoyed: bool,
    ) -> None:
        """Record a listening event and potentially trigger retraining.

        Args:
            track_features: Normalized track features
            mood_features: Normalized mood features
            enjoyed: Whether the user enjoyed the song (not skipped)
        """
        self._samples_since_retrain += 1
        self._total_samples += 1

        if self._samples_since_retrain >= self.retrain_interval:
            self.retrain()
            self._samples_since_retrain = 0

    def retrain(self) -> float:
        """Retrain the model on all accumulated data.

        Returns:
            Final training loss
        """
        training_data = self.history_repo.get_training_data()

        if len(training_data) < 5:
            return 0.0

        # Prepare training tensors
        X, y = self._prepare_training_data(training_data)

        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

        self.model.train()
        final_loss = 0.0

        for epoch in range(self.epochs_per_retrain):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            final_loss = epoch_loss / len(dataloader)

        self._save_model_state()
        return final_loss

    def _prepare_training_data(
        self, data: list[dict]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert training data to tensors.

        Args:
            data: List of history entries with mood and track features

        Returns:
            Tuple of (features tensor, labels tensor)
        """
        X_list = []
        y_list = []

        for entry in data:
            # Get mood genres and track genres for overlap calculation
            mood_genres = set(entry.get("mood_genres", []))
            track_genres = entry.get("track_genres", [])

            mood_features = self.normalizer.extract_features_from_dict(
                entry, prefix="mood_", mood_genres=mood_genres, track_genres=track_genres
            )
            track_features = self.normalizer.extract_features_from_dict(
                entry, mood_genres=mood_genres, track_genres=track_genres
            )
            combined = self.normalizer.combine_features(mood_features, track_features)

            X_list.append(combined)
            y_list.append(0.0 if entry["was_skipped"] else 1.0)

        X = torch.tensor(np.array(X_list), dtype=torch.float32)
        y = torch.tensor(np.array(y_list), dtype=torch.float32).unsqueeze(1)

        return X, y

    @property
    def total_samples(self) -> int:
        """Get the total number of training samples."""
        return self._total_samples
