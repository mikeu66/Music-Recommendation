"""
Phase 1: Music Feature Predictor
Generate synthetic music dataset with realistic correlations
"""

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def generate_music_dataset(n_songs=10000):
    """
    Generate realistic music dataset with correlations between features.
    
    Creates synthetic data that mimics real music feature relationships:
    - Energy correlates with loudness
    - Acousticness negatively correlates with energy
    - Danceability peaks around 100-130 BPM
    
    Args:
        n_songs: Number of songs to generate (default: 10000)
    
    Returns:
        pd.DataFrame with all audio features and metadata
    """
    np.random.seed(42)
    
    # Generate base features
    # Tempo: Normal distribution around 120 BPM, range 60-180
    tempo = np.clip(np.random.normal(120, 25, n_songs), 60, 180)
    
    # Energy: Beta distribution (skewed toward higher energy)
    energy = np.random.beta(5, 2, n_songs)
    
    # Loudness: Correlated with energy, in dB (-60 to 0)
    # Higher energy = louder (less negative dB)
    loudness = -60 + (energy * 55) + np.random.normal(0, 5, n_songs)
    loudness = np.clip(loudness, -60, 0)
    
    # Acousticness: Negatively correlated with energy
    # More acoustic = less energy, but with noise
    acousticness = 1 - energy + np.random.beta(2, 5, n_songs) * 0.3
    acousticness = np.clip(acousticness, 0, 1)
    
    # Danceability: Related to tempo (peaks around 100-130 BPM)
    # Create a curve that peaks in danceable tempo range
    tempo_normalized = (tempo - 60) / 120  # Normalize to 0-1
    danceability_base = 1 - np.abs(tempo_normalized - 0.5) * 1.5
    danceability = np.clip(danceability_base + np.random.beta(3, 3, n_songs) * 0.4, 0, 1)
    
    # Valence: Musical positivity, slight correlation with energy
    valence = energy * 0.3 + np.random.beta(3, 3, n_songs) * 0.7
    valence = np.clip(valence, 0, 1)
    
    # Instrumentalness: Beta distribution (most songs have vocals)
    instrumentalness = np.random.beta(1.5, 8, n_songs)
    
    # Duration: Log-normal distribution (most songs 3-4 min, some longer)
    # Mean around 210 seconds (3.5 minutes)
    duration_ms = np.random.lognormal(12.25, 0.4, n_songs) * 1000
    duration_ms = np.clip(duration_ms, 60000, 600000)  # 1 min to 10 min
    
    # Release year: Uniform distribution, slight skew toward recent
    release_year = np.random.choice(
        range(1960, 2025), 
        n_songs, 
        p=create_year_distribution()
    )
    
    # Popularity: Correlated with recent years and danceability
    # Recent songs and danceable songs tend to be more popular
    year_factor = (release_year - 1960) / 64  # Normalize to 0-1
    popularity_base = year_factor * 40 + danceability * 30 + energy * 20
    popularity = np.clip(
        popularity_base + np.random.normal(0, 15, n_songs),
        0, 100
    ).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'tempo': tempo,
        'energy': energy,
        'danceability': danceability,
        'valence': valence,
        'acousticness': acousticness,
        'instrumentalness': instrumentalness,
        'loudness': loudness,
        'duration_ms': duration_ms,
        'release_year': release_year,
        'popularity': popularity
    })
    
    return df


def create_year_distribution():
    """Create distribution favoring recent years."""
    years = range(1960, 2025)
    # Exponential growth - more recent songs
    weights = np.exp(np.linspace(0, 2, len(years)))
    weights = weights / weights.sum()
    return weights


def analyze_dataset(df):
    """
    Create visualizations to understand the data:
    1. Distribution of each feature
    2. Correlation matrix
    3. Scatter plots of key relationships
    """
    
    # 1. Feature distributions
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, col in enumerate(df.columns):
        axes[idx].hist(df[col], bins=50, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col} Distribution')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')
    
    # Remove extra subplot
    if len(df.columns) < len(axes):
        for idx in range(len(df.columns), len(axes)):
            fig.delaxes(axes[idx])
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Key relationships
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Energy vs Loudness
    axes[0, 0].scatter(df['energy'], df['loudness'], alpha=0.3)
    axes[0, 0].set_xlabel('Energy')
    axes[0, 0].set_ylabel('Loudness (dB)')
    axes[0, 0].set_title('Energy vs Loudness')
    
    # Tempo vs Danceability
    axes[0, 1].scatter(df['tempo'], df['danceability'], alpha=0.3)
    axes[0, 1].set_xlabel('Tempo (BPM)')
    axes[0, 1].set_ylabel('Danceability')
    axes[0, 1].set_title('Tempo vs Danceability')
    
    # Energy vs Acousticness
    axes[0, 2].scatter(df['energy'], df['acousticness'], alpha=0.3)
    axes[0, 2].set_xlabel('Energy')
    axes[0, 2].set_ylabel('Acousticness')
    axes[0, 2].set_title('Energy vs Acousticness')
    
    # Release Year vs Popularity
    axes[1, 0].scatter(df['release_year'], df['popularity'], alpha=0.3)
    axes[1, 0].set_xlabel('Release Year')
    axes[1, 0].set_ylabel('Popularity')
    axes[1, 0].set_title('Release Year vs Popularity')
    
    # Valence vs Energy
    axes[1, 1].scatter(df['valence'], df['energy'], alpha=0.3)
    axes[1, 1].set_xlabel('Valence')
    axes[1, 1].set_ylabel('Energy')
    axes[1, 1].set_title('Valence vs Energy')
    
    # Duration distribution
    axes[1, 2].hist(df['duration_ms'] / 1000 / 60, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 2].set_xlabel('Duration (minutes)')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Song Duration Distribution')
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✓ Visualizations saved to /mnt/user-data/outputs/")


if __name__ == "__main__":
    # Generate dataset
    print("Generating music dataset...")
    df = generate_music_dataset(10000)
    
    # Display basic info
    print("\n" + "="*60)
    print("DATASET GENERATED")
    print("="*60)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    print(f"\n\nDataset statistics:")
    print(df.describe())
    
    # Check for missing values
    print(f"\n\nMissing values:")
    print(df.isnull().sum())
    
    # Save dataset
    df.to_csv('music_dataset.csv', index=False)
    print(f"\n✓ Dataset saved to: music_dataset.csv")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    analyze_dataset(df)
    
    print("\n" + "="*60)
    print("KEY INSIGHTS:")
    print("="*60)
    
    # Print key correlations
    corr = df.corr()
    print("\nStrongest positive correlations:")
    corr_flat = corr.abs().unstack()
    corr_flat = corr_flat[corr_flat < 1.0]  # Remove self-correlations
    print(corr_flat.nlargest(5))
    
    print("\nStrongest negative correlations:")
    corr_flat_signed = corr.unstack()
    corr_flat_signed = corr_flat_signed[corr_flat_signed < 1.0]
    print(corr_flat_signed.nsmallest(5))
    
    print("\n✓ Task 1.1 Complete: Dataset generated with realistic correlations")
    print("✓ Task 1.2 Complete: Exploratory Data Analysis")
    print("\nNext step: Implement data preprocessing (Task 1.3)")