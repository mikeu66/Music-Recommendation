# Vibes - Music Recommendation System

A local CLI application that learns your music preferences by monitoring your Spotify playback in real-time. Vibes combines listening behavior tracking with machine learning to provide personalized song recommendations based on your current mood.

## Features

- **Real-Time Monitoring**: Tracks your Spotify playback to detect which songs you skip vs. complete
- **Dynamic Mood Tracking**: Analyzes your recent listening patterns to understand your current musical preferences
- **Adaptive ML Recommendations**: Uses a neural network that improves as it learns from your listening behavior
- **Intelligent Bootstrap**: Gracefully transitions from heuristic-based to ML-driven recommendations as it collects more data
- **Personalized Insights**: View your listening statistics, mood state, and training progress

## How It Works

Vibes monitors your Spotify playback in real-time and learns from your behavior:

1. **Listening Detection**: Tracks whether you skip a song (<75% played) or listen to completion (≥75%)
2. **Mood State**: Captures your current musical preferences across 6 dimensions:
   - Popularity preference (popular vs. obscure)
   - Era preference (new releases vs. older music)
   - Explicit content tolerance
   - Tag diversity (genres + Last.fm tags)
   - Tag overlap (match between your mood and track tags)
   - Time of day (temporal listening patterns)
3. **Online Learning**: Every 10 listening events, the neural network retrains to improve recommendations
4. **Smart Recommendations**: Combines your current mood with the trained model to suggest songs you'll enjoy

### Recommendation Strategy

Vibes adapts its recommendation approach based on available training data:
- **Cold Start** (<20 samples): Uses cosine similarity heuristics
- **Bootstrap** (20-50 samples): Blends heuristics with ML predictions
- **Mature** (>50 samples): Relies primarily on neural network predictions

## Prerequisites

- Python 3.10 or higher
- A Spotify account
- Spotify API credentials ([Create an app](https://developer.spotify.com/dashboard))

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Music-Recommendation.git
cd Music-Recommendation
```

2. Install dependencies:
```bash
pip install -e .
```

3. Create a `.env` file in the project root with your Spotify API credentials:
```env
SPOTIPY_CLIENT_ID=your_client_id_here
SPOTIPY_CLIENT_SECRET=your_client_secret_here
SPOTIPY_REDIRECT_URI=http://localhost:8888/callback

# Optional: Last.fm API key for enhanced tag data (free at https://www.last.fm/api/account/create)
LASTFM_API_KEY=your_lastfm_api_key_here
```

## Setup

1. Authenticate with Spotify:
```bash
vibes auth
```
This will open your browser to log in to Spotify and grant permissions.

2. Sync your library:
```bash
vibes sync
```
This downloads your saved tracks and their metadata to the local database.

## Usage

### Monitor Your Listening (Main Feature)

Start real-time playback monitoring to train the recommendation system:
```bash
vibes monitor
```
Leave this running while you listen to Spotify. Press `Ctrl+C` to stop.

### Get Recommendations

Request personalized song recommendations:
```bash
vibes recommend          # Get 5 recommendations (default)
vibes recommend -n 10    # Get 10 recommendations
```

### View Your Status

Check your current mood state and training progress:
```bash
vibes status
```

### View Statistics

See your listening history and statistics:
```bash
vibes stats
```

### Enrich with Last.fm Tags (Optional)

Enhance recommendations with rich tag data from Last.fm:
```bash
vibes enrich           # Enrich up to 100 tracks (default)
vibes enrich -n 500    # Enrich up to 500 tracks
```
This fetches crowd-sourced tags like "dreamy", "melancholic", "upbeat" that go beyond Spotify's basic genre data.

## Technical Architecture

### Project Structure

```
src/vibes/
├── cli.py              # CLI commands and interface
├── core/               # Core recommendation logic
│   ├── detector.py     # Skip detection
│   ├── mood.py         # Mood state tracking
│   ├── poller.py       # Playback monitoring
│   └── recommender.py  # Recommendation engine
├── spotify/            # Spotify API integration
│   ├── auth.py         # OAuth authentication
│   ├── client.py       # API client wrapper
│   └── models.py       # Data models
├── ml/                 # Machine learning components
│   ├── features.py     # Feature normalization
│   ├── model.py        # Neural network architecture
│   ├── predictor.py    # Inference engine
│   └── trainer.py      # Online training system
└── database/           # Data persistence
    ├── connection.py   # Database management
    ├── schema.py       # Table definitions
    ├── repository.py   # Data access layer
    └── migration.py    # Schema migrations
```

### Tech Stack

- **CLI Framework**: Click + Rich (for beautiful terminal output)
- **Machine Learning**: PyTorch (feedforward neural network)
- **Spotify Integration**: Spotipy (OAuth 2.0 authentication)
- **Database**: SQLite (tracks, listening history, model state)
- **Numerical Computing**: NumPy

### Neural Network Architecture

The preference prediction model is a feedforward neural network:
- **Input Layer**: 12 features (6 mood dimensions + 6 track features)
- **Hidden Layers**: 32 → 16 neurons with ReLU activation and dropout
- **Output Layer**: 1 neuron (probability of enjoying the song)

### Data Storage

All data is stored locally in `data/vibes.db`:
- **tracks**: Song metadata (popularity, genres, release year, explicit flag)
- **listening_history**: Your listening events with mood context
- **model_state**: Persisted neural network weights

## Development

### Dependencies

Core dependencies (see `pyproject.toml` for full list):
- spotipy ≥ 2.23.0
- click ≥ 8.1.0
- rich ≥ 13.0.0
- torch ≥ 2.0.0
- numpy ≥ 1.24.0
- python-dotenv ≥ 1.0.0

### Known Issues

- The `sync` command needs improved error handling for region-restricted tracks (tracked in CLAUDE.md)

## Privacy

All data is stored locally on your machine. Vibes never sends your listening history or preferences to any server other than Spotify's official API for playback monitoring.

## License

[Add your license here]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
