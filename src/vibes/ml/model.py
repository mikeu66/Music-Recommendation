"""Neural network model for preference prediction."""

import torch
import torch.nn as nn


class PreferenceModel(nn.Module):
    """Feedforward neural network for predicting song preference.

    Input (12 features):
        - Mood state: [popularity, year_recency, explicit, genre_count, genre_overlap, time_of_day]
        - Song features: [popularity, year_recency, explicit, genre_count, genre_overlap, time_of_day]

    Output:
        - Probability user will enjoy the song (0-1)
    """

    def __init__(self, input_size: int = 12, hidden1: int = 32, hidden2: int = 16):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 12)

        Returns:
            Output tensor of shape (batch_size, 1) with probabilities
        """
        return self.network(x)


def create_model() -> PreferenceModel:
    """Create a new PreferenceModel instance."""
    return PreferenceModel()
