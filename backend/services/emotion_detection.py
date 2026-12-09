from dataclasses import dataclass
import time
from typing import Dict, Optional
import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from loguru import logger
from backend.config import settings


@dataclass
class AcousticFeatures:
    mean_pitch_hz: float
    pitch_std_hz: float
    pitch_range_hz: float
    speaking_rate_syllables_sec: float
    pause_ratio: float
    mean_intensity_db: float
    intensity_std_db: float
    spectral_centroid_hz: float
    pitch_jitter: float


@dataclass
class EmotionDetectionResult:
    primary_emotion: str
    confidence: float
    is_uncertain_or_mixed: bool
    secondary_emotion: Optional[str]
    emotion_scores: Dict[str, float]
    acoustics: AcousticFeatures
    tts_delivery_emotion: str
    inference_time_ms: float
    disclaimer: str = (
        "Vocal emotion reflects acoustic prosody and delivery style, not internal psychological state."
    )


class VoiceEmotionDetectionService:
    """
    Hybrid Neural + Acoustic Speech Emotion Recognition (SER) Engine.
    Extracts raw intensity & prosody metrics first, then peak-normalizes audio
    before wav2vec2-base-superb-er inference so low mic gain never biases toward 'sad'.
    """

    SER_MODEL_ID = "superb/wav2vec2-base-superb-er"

    def __init__(self):
        self.device = settings.DEVICE
        logger.info(f"Loading Speech Emotion Recognition model '{self.SER_MODEL_ID}' on {self.device}...")
        t0 = time.perf_counter()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.SER_MODEL_ID, cache_dir=str(settings.MODELS_CACHE_DIR)
        )
        self.model = AutoModelForAudioClassification.from_pretrained(
            self.SER_MODEL_ID, cache_dir=str(settings.MODELS_CACHE_DIR)
        ).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label
        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.info(f"SER model loaded in {elapsed:.1f} ms (labels={self.id2label}).")

    @staticmethod
    def extract_acoustic_features(audio: np.ndarray, sr: int = 16000) -> AcousticFeatures:
        if audio.size < int(0.25 * sr):
            return AcousticFeatures(140.0, 10.0, 20.0, 3.0, 0.2, -30.0, 3.0, 1800.0, 0.01)

        trimmed, _ = librosa.effects.trim(audio, top_db=28)
        target_wav = trimmed if trimmed.size >= int(0.25 * sr) else audio

        f0 = librosa.yin(target_wav, fmin=75.0, fmax=340.0, sr=sr, frame_length=1024, hop_length=256)
        rms = librosa.feature.rms(y=target_wav, frame_length=1024, hop_length=256)[0]
        min_len = min(len(f0), len(rms))
        f0, rms = f0[:min_len], rms[:min_len]

        energy_gate = np.percentile(rms, 35)
        voiced_mask = (rms >= energy_gate) & (f0 > 77.0) & (f0 < 335.0) & np.isfinite(f0)
        voiced_f0 = f0[voiced_mask]

        if voiced_f0.size >= 3:
            mean_pitch = float(np.mean(voiced_f0))
            pitch_std = float(np.std(voiced_f0))
            pitch_range = float(np.percentile(voiced_f0, 90) - np.percentile(voiced_f0, 10))
            diffs = np.abs(np.diff(voiced_f0))
            jitter = float(np.mean(diffs) / (mean_pitch + 1e-6))
        else:
            mean_pitch, pitch_std, pitch_range, jitter = 140.0, 12.0, 25.0, 0.015

        rms_db = librosa.amplitude_to_db(rms + 1e-8, ref=1.0)
        mean_db = float(np.mean(rms_db))
        std_db = float(np.std(rms_db))
        silence_thresh_db = np.max(rms_db) - 22.0
        pause_ratio = float(np.mean(rms_db < silence_thresh_db))

        duration_sec = max(len(target_wav) / float(sr), 0.1)
        active_sec = max(duration_sec * (1.0 - pause_ratio), 0.15)
        onset_env = librosa.onset.onset_strength(y=target_wav, sr=sr, hop_length=256)
        peaks = librosa.util.peak_pick(
            onset_env, pre_max=3, post_max=3, pre_avg=4, post_avg=4, delta=0.35, wait=4
        )
        speaking_rate = float(len(peaks) / active_sec)

        centroid = librosa.feature.spectral_centroid(y=target_wav, sr=sr)[0]
        valid_c = centroid[np.isfinite(centroid)]
        mean_centroid = float(np.mean(valid_c)) if valid_c.size > 0 else 1800.0

        return AcousticFeatures(
            mean_pitch_hz=round(mean_pitch, 2),
            pitch_std_hz=round(pitch_std, 2),
            pitch_range_hz=round(pitch_range, 2),
            speaking_rate_syllables_sec=round(speaking_rate, 2),
            pause_ratio=round(pause_ratio, 3),
            mean_intensity_db=round(mean_db, 2),
            intensity_std_db=round(std_db, 2),
            spectral_centroid_hz=round(mean_centroid, 2),
            pitch_jitter=round(jitter, 4),
        )

    @torch.inference_mode()
    def detect_emotion(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        transcript_hint: Optional[str] = None,
    ) -> EmotionDetectionResult:
        t0 = time.perf_counter()
        if sample_rate != 16000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)

        acoustics = self.extract_acoustic_features(audio, sr=16000)

        # Trim silence and peak-normalize before neural SER so low mic gain doesn't bias toward 'sad'
        trimmed, _ = librosa.effects.trim(audio, top_db=28)
        norm_audio = trimmed if trimmed.size >= int(0.3 * 16000) else audio.copy()
        peak = np.max(np.abs(norm_audio))
        if peak > 1e-6:
            norm_audio = (norm_audio / peak * 0.90).astype(np.float32)

        clipped_audio = norm_audio[: 16000 * 10]
        inputs = self.feature_extractor(
            clipped_audio, sampling_rate=16000, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        raw_map: Dict[str, float] = {
            self.id2label[idx].lower(): float(p) for idx, p in enumerate(probs)
        }

        p_neu = raw_map.get("neu", 0.25)
        p_hap = raw_map.get("hap", 0.25)
        p_ang = raw_map.get("ang", 0.25)
        p_sad = raw_map.get("sad", 0.25)

        scores: Dict[str, float] = {
            "neutral": p_neu * (1.20 if acoustics.pitch_std_hz < 22.0 else 0.85),
            "calm": p_neu * (1.25 if (acoustics.speaking_rate_syllables_sec < 3.8 and acoustics.pitch_std_hz < 20.0) else 0.45),
            "happy": p_hap * (1.20 if acoustics.pitch_std_hz >= 18.0 else 0.90),
            "excited": p_hap * (1.45 if (acoustics.pitch_range_hz > 50.0 and acoustics.speaking_rate_syllables_sec > 4.0) else 0.45),
            "surprised": (p_hap * 0.6 + p_neu * 0.4) * (1.35 if acoustics.pitch_range_hz > 70.0 else 0.25),
            "angry": p_ang * (1.25 if acoustics.intensity_std_db > 5.5 else 0.85),
            "frustrated": (p_ang * 0.65 + p_sad * 0.35) * (1.20 if acoustics.speaking_rate_syllables_sec > 3.8 else 0.60),
            "sad": p_sad * (1.20 if acoustics.speaking_rate_syllables_sec < 3.6 else 0.80),
            "disappointed": (p_sad * 0.70 + p_neu * 0.30) * (1.15 if acoustics.pause_ratio > 0.25 else 0.55),
            "fearful": (p_sad * 0.50 + p_ang * 0.50) * (1.30 if (acoustics.pitch_jitter > 0.045 and acoustics.speaking_rate_syllables_sec > 4.2) else 0.25),
            "crying": p_sad * (1.50 if (acoustics.pitch_jitter > 0.055 and acoustics.pause_ratio > 0.30) else 0.15),
            "sarcastic": (p_neu * 0.55 + p_ang * 0.45) * (1.25 if (acoustics.pitch_std_hz < 16.0 and acoustics.speaking_rate_syllables_sec < 3.3) else 0.15),
        }

        if transcript_hint:
            txt = transcript_hint.lower()
            if "!" in txt and (p_hap > 0.22 or acoustics.pitch_std_hz > 22.0):
                scores["excited"] *= 1.25
                scores["happy"] *= 1.20
            if any(w in txt for w in ("yeah right", "oh great", "sure whatever", "वाह क्या बात है")) and acoustics.pitch_std_hz < 18.0:
                scores["sarcastic"] *= 1.45

        total_score = sum(scores.values()) + 1e-8
        norm_scores = {k: round(v / total_score, 4) for k, v in scores.items()}
        ranked = sorted(norm_scores.items(), key=lambda x: x[1], reverse=True)

        top_emotion, top_conf = ranked[0]
        second_emotion, second_conf = ranked[1]

        is_uncertain = (top_conf < 0.26) or ((top_conf - second_conf) < 0.04)
        display_emotion = f"{top_emotion} (mixed w/ {second_emotion})" if is_uncertain else top_emotion
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return EmotionDetectionResult(
            primary_emotion=display_emotion,
            confidence=top_conf,
            is_uncertain_or_mixed=is_uncertain,
            secondary_emotion=second_emotion,
            emotion_scores=dict(ranked[:5]),
            acoustics=acoustics,
            tts_delivery_emotion=top_emotion,
            inference_time_ms=round(inference_ms, 1),
        )
