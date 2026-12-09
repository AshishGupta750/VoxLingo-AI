import time
from dataclasses import dataclass
from typing import Optional
import numpy as np
from faster_whisper import WhisperModel
from loguru import logger
from backend.config import settings


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_name: str
    language_probability: float
    audio_duration_sec: float
    inference_time_ms: float
    rtf: float


class SpeechRecognitionService:
    """
    Accurate Multilingual ASR & Spoken Language Identification (Faster-Whisper CPU int8).
    Includes native script conditioning prompts so Hindi, Punjabi, and Indian English
    transcribe with clean spelling and zero phonetic corruption.
    """

    SCRIPT_PROMPTS = {
        "hi": "नमस्ते, आज का मौसम बहुत अच्छा है। मैं आपसे बात करना चाहता हूँ।",
        "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ।",
        "en": "Hello, how are you doing today? Let's have a clear conversation.",
    }

    def __init__(self, mode: str = "low_latency"):
        self.mode = mode
        self.model_size = (
            settings.WHISPER_MODEL_HIGH_ACCURACY
            if mode == "high_accuracy"
            else settings.WHISPER_MODEL_LOW_LATENCY
        )
        self.model: Optional[WhisperModel] = None
        self._load_model(self.model_size)

    def _load_model(self, model_size: str) -> None:
        t0 = time.perf_counter()
        logger.info(f"Loading Faster-Whisper '{model_size}' on CPU int8...")
        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            download_root=str(settings.MODELS_CACHE_DIR),
        )
        self.model_size = model_size
        logger.info(f"Faster-Whisper '{model_size}' loaded in {(time.perf_counter() - t0)*1000:.1f} ms.")

    def switch_mode(self, mode: str) -> None:
        target_size = (
            settings.WHISPER_MODEL_HIGH_ACCURACY
            if mode == "high_accuracy"
            else settings.WHISPER_MODEL_LOW_LATENCY
        )
        self.mode = mode
        if target_size != self.model_size:
            self.model = None
            self._load_model(target_size)

    def transcribe(
        self,
        audio: np.ndarray,
        source_language: Optional[str] = None,
    ) -> TranscriptionResult:
        if self.model is None:
            raise RuntimeError("WhisperModel is not initialized.")

        audio_duration = len(audio) / float(settings.SAMPLE_RATE)
        if audio_duration < 0.45:
            return TranscriptionResult("", "en", "English", 0.0, audio_duration, 0.0, 0.0)

        lang_arg = (
            source_language
            if source_language and source_language in settings.SUPPORTED_LANGUAGES
            else None
        )
        initial_prompt = self.SCRIPT_PROMPTS.get(lang_arg) if lang_arg else None
        beam_size = 3 if self.mode == "high_accuracy" else 2

        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            audio,
            language=lang_arg,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            best_of=beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.5,
            vad_filter=False,
        )

        text_parts = [seg.text.strip() for seg in segments if seg.text.strip()]
        inference_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (inference_ms / 1000.0) / max(audio_duration, 1e-6)

        detected_lang = info.language
        lang_meta = settings.SUPPORTED_LANGUAGES.get(
            detected_lang, {"name": detected_lang.upper()}
        )

        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            language=detected_lang,
            language_name=lang_meta["name"],
            language_probability=round(float(info.language_probability), 4),
            audio_duration_sec=round(audio_duration, 2),
            inference_time_ms=round(inference_ms, 1),
            rtf=round(rtf, 3),
        )
