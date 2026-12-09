from pathlib import Path
from typing import Dict, Optional, Tuple
import uuid
import librosa
import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from loguru import logger
from backend.config import settings
from backend.database.db import (
    upsert_voice_profile,
    list_voice_profiles,
    get_voice_profile,
    delete_voice_profile,
)


class VoiceProfileService:
    """
    Manages consent-verified speaker voice profiles using SpeechBrain ECAPA-TDNN
    192-dimensional speaker embeddings and energy-gated vocal biometrics (F0 pitch & timbre).
    """

    EMBEDDING_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(self):
        self._encoder: Optional[EncoderClassifier] = None

    def _get_encoder(self) -> EncoderClassifier:
        if self._encoder is None:
            logger.info("Loading SpeechBrain ECAPA-TDNN speaker encoder (~83MB)...")
            save_dir = settings.MODELS_CACHE_DIR / "ecapa_tdnn"
            self._encoder = EncoderClassifier.from_hparams(
                source=self.EMBEDDING_MODEL_ID,
                savedir=str(save_dir),
                run_opts={"device": "cpu"},
            )
            logger.info("SpeechBrain ECAPA-TDNN loaded.")
        return self._encoder

    @staticmethod
    def extract_acoustic_biometrics(
        audio: np.ndarray, sr: int = 16000, gender: str = "male"
    ) -> Tuple[float, float]:
        """Extract energy-gated fundamental pitch F0 (Hz) and spectral centroid (Hz)."""
        trimmed, _ = librosa.effects.trim(audio, top_db=25)
        if trimmed.size < int(0.3 * sr):
            default_f0 = 125.0 if gender == "male" else 205.0
            return default_f0, 1800.0

        fmin = 75.0 if gender == "male" else 135.0
        fmax = 215.0 if gender == "male" else 320.0

        f0 = librosa.yin(trimmed, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024, hop_length=256)
        rms = librosa.feature.rms(y=trimmed, frame_length=1024, hop_length=256)[0]
        min_len = min(len(f0), len(rms))
        f0 = f0[:min_len]
        rms = rms[:min_len]

        # Keep only active voiced frames above 40th percentile energy and away from ceiling
        energy_thresh = np.percentile(rms, 40)
        valid_mask = (rms >= energy_thresh) & (f0 > fmin + 2.0) & (f0 < fmax - 5.0) & np.isfinite(f0)
        voiced_f0 = f0[valid_mask]

        default_f0 = 125.0 if gender == "male" else 205.0
        median_f0 = float(np.median(voiced_f0)) if voiced_f0.size > 0 else default_f0

        centroid = librosa.feature.spectral_centroid(y=trimmed, sr=sr)[0]
        valid_centroid = centroid[np.isfinite(centroid)]
        median_centroid = float(np.median(valid_centroid)) if valid_centroid.size > 0 else 1800.0
        return round(median_f0, 2), round(median_centroid, 2)

    @torch.inference_mode()
    def extract_embedding(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        trimmed, _ = librosa.effects.trim(audio, top_db=25)
        if trimmed.size < int(0.4 * 16000):
            trimmed = audio

        encoder = self._get_encoder()
        wav_tensor = torch.from_numpy(trimmed.astype(np.float32)).unsqueeze(0)
        emb = encoder.encode_batch(wav_tensor).squeeze().cpu().numpy()
        norm = np.linalg.norm(emb)
        if norm > 1e-8:
            emb = emb / norm
        return emb.astype(np.float32)

    @staticmethod
    def compute_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        denom = (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)) + 1e-8
        return round(float(np.dot(emb_a, emb_b) / denom), 4)

    def enroll_voice_profile(
        self,
        speaker_name: str,
        audio: np.ndarray,
        sample_rate: int,
        consent_verified: bool,
        consent_note: str,
        gender: str = "male",
        primary_language: str = "en",
        profile_id: Optional[str] = None,
    ) -> Dict:
        if not consent_verified:
            raise PermissionError(
                "Unauthorized voice cloning blocked: speaker must provide explicit consent."
            )

        if sample_rate != 16000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000

        duration = len(audio) / float(sample_rate)
        if duration < 2.0:
            raise ValueError(f"Reference audio too short ({duration:.2f}s). Provide at least 2.5s of clean speech.")

        peak = np.max(np.abs(audio))
        if peak > 1e-6:
            audio = (audio / peak * 0.92).astype(np.float32)

        pid = profile_id or f"spk_{uuid.uuid4().hex[:8]}"
        wav_path = settings.VOICE_PROFILES_DIR / f"{pid}.wav"
        emb_path = settings.VOICE_PROFILES_DIR / f"{pid}.npy"

        sf.write(str(wav_path), audio, sample_rate)
        embedding = self.extract_embedding(audio, sample_rate)
        np.save(str(emb_path), embedding)

        median_f0, median_centroid = self.extract_acoustic_biometrics(
            audio, sample_rate, gender=gender.lower()
        )

        record = {
            "profile_id": pid,
            "speaker_name": speaker_name.strip(),
            "gender": gender.lower(),
            "primary_language": primary_language,
            "reference_audio_path": str(wav_path),
            "embedding_path": str(emb_path),
            "median_pitch_hz": median_f0,
            "spectral_centroid_hz": median_centroid,
            "consent_verified": True,
            "consent_note": consent_note.strip(),
        }
        upsert_voice_profile(record)
        logger.info(
            f"Enrolled consented voice profile '{speaker_name}' (id={pid}, F0={median_f0}Hz, centroid={median_centroid}Hz)"
        )
        return record

    def identify_speaker(self, audio: np.ndarray, sr: int = 16000, threshold: float = 0.45) -> Tuple[Optional[Dict], float]:
        profiles = list_voice_profiles()
        if not profiles:
            return None, 0.0

        query_emb = self.extract_embedding(audio, sr)
        best_profile = None
        best_score = -1.0

        for prof in profiles:
            emb_file = Path(prof["embedding_path"])
            if not emb_file.exists():
                continue
            ref_emb = np.load(str(emb_file))
            score = self.compute_similarity(query_emb, ref_emb)
            if score > best_score:
                best_score = score
                best_profile = prof

        if best_profile and best_score >= threshold:
            return best_profile, best_score
        return None, round(max(best_score, 0.0), 4)

    def remove_profile(self, profile_id: str) -> bool:
        prof = get_voice_profile(profile_id)
        if prof:
            for p in (prof["reference_audio_path"], prof["embedding_path"]):
                fp = Path(p)
                if fp.exists():
                    fp.unlink()
        return delete_voice_profile(profile_id)
