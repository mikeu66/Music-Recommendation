"""Database migration utilities."""

import sqlite3
from pathlib import Path


def migrate_to_metadata_features(conn: sqlite3.Connection) -> None:
    """Migrate database from audio features to metadata features.

    Adds new columns to tracks and listening_history tables without
    losing existing data.

    Args:
        conn: SQLite database connection
    """
    cursor = conn.cursor()

    # Check if migration is needed by checking if new columns exist
    cursor.execute("PRAGMA table_info(tracks)")
    columns = [row[1] for row in cursor.fetchall()]

    if "popularity" in columns:
        # Already migrated, silently return
        return

    print("Migrating database to use metadata features...")

    # Add new columns to tracks table
    try:
        cursor.execute("ALTER TABLE tracks ADD COLUMN popularity INTEGER DEFAULT 0")
        cursor.execute("ALTER TABLE tracks ADD COLUMN genres TEXT DEFAULT '[]'")
        cursor.execute("ALTER TABLE tracks ADD COLUMN release_year INTEGER DEFAULT 0")
        cursor.execute("ALTER TABLE tracks ADD COLUMN explicit BOOLEAN DEFAULT 0")
        print("✓ Added new columns to tracks table")
    except sqlite3.OperationalError as e:
        # Columns might already exist
        print(f"Note: {e}")

    # Add new columns to listening_history table
    try:
        cursor.execute(
            "ALTER TABLE listening_history ADD COLUMN mood_popularity REAL"
        )
        cursor.execute(
            "ALTER TABLE listening_history ADD COLUMN mood_release_year REAL"
        )
        cursor.execute("ALTER TABLE listening_history ADD COLUMN mood_explicit REAL")
        print("✓ Added new mood columns to listening_history table")
    except sqlite3.OperationalError as e:
        # Columns might already exist
        print(f"Note: {e}")

    # Add enhanced feature columns (genre overlap and time-of-day support)
    try:
        cursor.execute(
            "ALTER TABLE listening_history ADD COLUMN mood_genre_count REAL"
        )
        cursor.execute(
            "ALTER TABLE listening_history ADD COLUMN mood_time_of_day REAL"
        )
        cursor.execute(
            "ALTER TABLE listening_history ADD COLUMN mood_genres TEXT DEFAULT '[]'"
        )
        print("✓ Added enhanced feature columns to listening_history table")
    except sqlite3.OperationalError as e:
        # Columns might already exist
        print(f"Note: {e}")

    # Add Last.fm tags column to tracks table
    try:
        cursor.execute(
            "ALTER TABLE tracks ADD COLUMN lastfm_tags TEXT DEFAULT '[]'"
        )
        print("✓ Added Last.fm tags column to tracks table")
    except sqlite3.OperationalError as e:
        # Column might already exist
        print(f"Note: {e}")

    conn.commit()
    print("✓ Migration complete!")


def run_migration(db_path: Path = None) -> None:
    """Run database migration.

    Args:
        db_path: Path to database file. If None, uses default location.
    """
    if db_path is None:
        # Use default database location
        db_path = Path.home() / "data" / "vibes.db"

    if not db_path.exists():
        print(f"Database not found at {db_path}")
        print("No migration needed - new database will use latest schema.")
        return

    print(f"Running migration on {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    try:
        migrate_to_metadata_features(conn)
    finally:
        conn.close()

    print("\nMigration complete! Your database is ready to use.")


if __name__ == "__main__":
    run_migration()
