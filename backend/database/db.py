import sqlite3
from pathlib import Path
from typing import Dict, List, Optional
from backend.config import settings

DB_PATH = Path(settings.ROOT_DIR) / "backend" / "database" / "voxlingo.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize SQLite tables for consented voice profiles and translation logs."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS voice_profiles (
                profile_id TEXT PRIMARY KEY,
                speaker_name TEXT NOT NULL,
                gender TEXT NOT NULL DEFAULT 'male',
                primary_language TEXT NOT NULL DEFAULT 'en',
                reference_audio_path TEXT NOT NULL,
                embedding_path TEXT NOT NULL,
                median_pitch_hz REAL NOT NULL,
                spectral_centroid_hz REAL NOT NULL,
                consent_verified INTEGER NOT NULL CHECK (consent_verified = 1),
                consent_note TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translation_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL,
                source_lang TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                detected_emotion TEXT DEFAULT 'neutral',
                emotion_confidence REAL DEFAULT 0.0,
                speaker_id TEXT,
                speaker_similarity REAL,
                latency_ms REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def upsert_voice_profile(record: Dict) -> None:
    if not record.get("consent_verified"):
        raise PermissionError("Explicit speaker consent (consent_verified=True) is required to store a voice profile.")

    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO voice_profiles (
                profile_id, speaker_name, gender, primary_language,
                reference_audio_path, embedding_path, median_pitch_hz,
                spectral_centroid_hz, consent_verified, consent_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(profile_id) DO UPDATE SET
                speaker_name=excluded.speaker_name,
                gender=excluded.gender,
                primary_language=excluded.primary_language,
                reference_audio_path=excluded.reference_audio_path,
                embedding_path=excluded.embedding_path,
                median_pitch_hz=excluded.median_pitch_hz,
                spectral_centroid_hz=excluded.spectral_centroid_hz,
                consent_note=excluded.consent_note
            """,
            (
                record["profile_id"],
                record["speaker_name"],
                record["gender"],
                record["primary_language"],
                record["reference_audio_path"],
                record["embedding_path"],
                float(record["median_pitch_hz"]),
                float(record["spectral_centroid_hz"]),
                record["consent_note"],
            ),
        )
        conn.commit()


def list_voice_profiles() -> List[Dict]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM voice_profiles ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def get_voice_profile(profile_id: str) -> Optional[Dict]:
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM voice_profiles WHERE profile_id = ?", (profile_id,)
        ).fetchone()
        return dict(row) if row else None


def delete_voice_profile(profile_id: str) -> bool:
    init_db()
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM voice_profiles WHERE profile_id = ?", (profile_id,))
        conn.commit()
        return cur.rowcount > 0
