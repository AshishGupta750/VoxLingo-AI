import asyncio
import base64
import io
import threading
import time
from typing import Callable, Dict, Optional
import soundfile as sf
from loguru import logger
from backend.config import settings
from backend.database.db import get_connection, get_voice_profile, init_db
from backend.services.audio_capture import MicrophoneCaptureService
from backend.services.audio_processing import SpeechSegmenter
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService


class RealTimeTranslationPipeline:
    """
    Live Earbuds Voice Translator:
    Captures incoming speech, detects language + emotion + gender register,
    translates naturally, clones the live speaker's exact voice & tone via kNN-VC,
    and plays into your earbuds.
    """

    def __init__(self):
        init_db()
        self.mic = MicrophoneCaptureService()
        self.segmenter = SpeechSegmenter(mode="low_latency", enable_noise_reduction=True)
        self.asr = SpeechRecognitionService(mode="low_latency")
        self.translator = MultilingualTranslationService()
        self.emotion_detector = VoiceEmotionDetectionService()
        self.profile_service = VoiceProfileService()
        self.tts = VoiceGenerationService(preferred_engine="auto", default_gender="male")
        self.tts.profile_service = self.profile_service
        self.tts.voice_cloner.profile_service = self.profile_service

        # Default to earbuds + live speaker voice cloning
        self.source_lang: str = "auto"
        self.target_lang: str = "hi"
        self.mode: str = "low_latency"
        self.voice_mode: str = "cloned"  # "cloned" (match live speaker) | "standard"
        self.selected_profile_id: Optional[str] = None
        self.play_locally: bool = True
        self.using_headphones: bool = True  # Optimized for earbuds by default

        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._is_playing = threading.Event()
        self._last_transcript: str = ""
        self._last_transcript_time: float = 0.0
        self._event_callback: Optional[Callable[[Dict], None]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self.latest_status: Dict = {
            "running": False,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "mode": self.mode,
            "voice_mode": self.voice_mode,
            "using_headphones": self.using_headphones,
            "current_emotion": "neutral",
            "last_latency_ms": 0.0,
            "audio_status": "idle",
        }

    def configure(
        self,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        mode: Optional[str] = None,
        voice_mode: Optional[str] = None,
        profile_id: Optional[str] = None,
        play_locally: Optional[bool] = None,
        using_headphones: Optional[bool] = None,
        mic_device_index: Optional[int] = None,
    ) -> Dict:
        if source_lang is not None:
            self.source_lang = source_lang
        if target_lang is not None and target_lang in settings.SUPPORTED_LANGUAGES:
            self.target_lang = target_lang
        if mode in ("low_latency", "high_accuracy") and mode != self.mode:
            self.mode = mode
            self.segmenter.set_mode(mode)
            self.asr.switch_mode(mode)
        if voice_mode in ("standard", "cloned"):
            self.voice_mode = voice_mode
        if profile_id is not None:
            self.selected_profile_id = profile_id if profile_id != "" else None
        if play_locally is not None:
            self.play_locally = play_locally
        if using_headphones is not None:
            self.using_headphones = using_headphones
        if mic_device_index is not None:
            self.mic.device_index = mic_device_index

        self.latest_status.update(
            {
                "source_lang": self.source_lang,
                "target_lang": self.target_lang,
                "mode": self.mode,
                "voice_mode": self.voice_mode,
                "using_headphones": self.using_headphones,
                "selected_profile_id": self.selected_profile_id,
            }
        )
        return self.latest_status

    def set_event_callback(
        self, callback: Optional[Callable[[Dict], None]], loop: Optional[asyncio.AbstractEventLoop] = None
    ) -> None:
        self._event_callback = callback
        self._loop = loop

    def _emit_event(self, payload: Dict) -> None:
        if self._event_callback is None:
            return
        try:
            if self._loop and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(self._event_callback(payload), self._loop)
            else:
                self._event_callback(payload)
        except Exception as exc:
            logger.debug(f"Event emit skipped: {exc}")

    def interrupt_playback(self) -> None:
        import sounddevice as sd
        sd.stop()
        self._is_playing.clear()
        self.latest_status["audio_status"] = "listening"
        self._emit_event({"type": "status", "audio_status": "listening"})

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self.segmenter.reset_state()
        self.translator.clear_context()
        self.mic.start()
        self.latest_status["running"] = True
        self.latest_status["audio_status"] = "listening"
        self._worker_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.interrupt_playback()
        self.mic.stop()
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
        self.latest_status["running"] = False
        self.latest_status["audio_status"] = "idle"
        self._emit_event({"type": "status", "audio_status": "idle", "running": False})

    def _log_session_turn(self, event: Dict) -> None:
        try:
            with get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO translation_sessions (
                        mode, source_lang, target_lang, source_text, translated_text,
                        detected_emotion, emotion_confidence, speaker_id, speaker_similarity, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.mode,
                        event["source_lang"],
                        event["target_lang"],
                        event["source_text"],
                        event["translated_text"],
                        event["emotion"],
                        event["emotion_confidence"],
                        event["speaker_id"],
                        event["speaker_similarity"],
                        event["latency"]["total_ms"],
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.warning(f"Failed to persist session turn: {exc}")

    def _run_loop(self) -> None:
        frame_counter = 0
        while not self._stop_event.is_set():
            frame = self.mic.read_frame(timeout=0.15)
            if frame is None:
                continue

            if self._is_playing.is_set() and not self.using_headphones:
                continue

            utterance, vad_prob = self.segmenter.process_frame(frame)
            frame_counter += 1
            if frame_counter % 8 == 0:
                self._emit_event({"type": "vad", "probability": round(vad_prob, 3)})

            if utterance is None:
                continue

            self.latest_status["audio_status"] = "processing"
            self._emit_event({"type": "status", "audio_status": "processing"})
            t_pipeline_start = time.perf_counter()

            # 1. ASR + Language Detection
            manual_lang = None if self.source_lang == "auto" else self.source_lang
            asr_res = self.asr.transcribe(utterance, source_language=manual_lang)
            if not asr_res.text:
                self.latest_status["audio_status"] = "listening"
                continue

            now = time.time()
            if asr_res.text.lower() == self._last_transcript.lower() and (now - self._last_transcript_time) < 2.0:
                self.latest_status["audio_status"] = "listening"
                continue
            self._last_transcript = asr_res.text
            self._last_transcript_time = now

            resolved_src_lang = (
                asr_res.language if asr_res.language in settings.SUPPORTED_LANGUAGES else "en"
            )
            effective_target = self.target_lang
            if self.source_lang == "auto" and resolved_src_lang == effective_target:
                effective_target = "en" if resolved_src_lang != "en" else "hi" 

            # 2. Emotion & Speaker Register Detection
            emo_res = self.emotion_detector.detect_emotion(
                utterance, sample_rate=settings.SAMPLE_RATE, transcript_hint=asr_res.text
            )
            est_gender = "female" if emo_res.acoustics.mean_pitch_hz > 168.0 else "male"

            # 3. Context-Aware Translation
            tr_res = self.translator.translate(
                asr_res.text,
                source_lang=resolved_src_lang,
                target_lang=effective_target,
                use_context=False,
                num_beams=3 if self.mode == "high_accuracy" else 1,
            )

            # 4. Zero-Shot Live Voice Cloning (matches enrolled profile OR live incoming speaker's voice!)
            active_clone_profile = None
            live_ref_audio = None
            if self.voice_mode == "cloned":
                if self.selected_profile_id:
                    active_clone_profile = get_voice_profile(self.selected_profile_id)
                else:
                    matched_prof, _ = self.profile_service.identify_speaker(utterance, sr=settings.SAMPLE_RATE)
                    if matched_prof is not None:
                        active_clone_profile = matched_prof
                    else:
                        live_ref_audio = utterance

            tts_res = self.tts.synthesize(
                tr_res.translated_text,
                language=effective_target,
                emotion=emo_res.tts_delivery_emotion,
                gender=est_gender,
                voice_profile=active_clone_profile,
                reference_audio=live_ref_audio,
                reference_sr=settings.SAMPLE_RATE,
            )

            total_ms = round((time.perf_counter() - t_pipeline_start) * 1000.0, 1)

            wav_buf = io.BytesIO()
            sf.write(wav_buf, tts_res.audio, tts_res.sample_rate, format="WAV")
            audio_b64 = base64.b64encode(wav_buf.getvalue()).decode("ascii")

            speaker_label = (
                active_clone_profile["speaker_name"]
                if active_clone_profile
                else f"Live Speaker ({est_gender.capitalize()} Cloned)"
            )

            turn_event = {
                "type": "translation_turn",
                "source_lang": resolved_src_lang,
                "source_lang_name": asr_res.language_name,
                "language_confidence": asr_res.language_probability,
                "target_lang": effective_target,
                "source_text": asr_res.text,
                "translated_text": tr_res.translated_text,
                "emotion": emo_res.primary_emotion,
                "emotion_confidence": emo_res.confidence,
                "acoustics": {
                    "mean_pitch_hz": emo_res.acoustics.mean_pitch_hz,
                    "pitch_std_hz": emo_res.acoustics.pitch_std_hz,
                    "speaking_rate": emo_res.acoustics.speaking_rate_syllables_sec,
                    "intensity_db": emo_res.acoustics.mean_intensity_db,
                    "pause_ratio": emo_res.acoustics.pause_ratio,
                },
                "speaker_id": active_clone_profile["profile_id"] if active_clone_profile else "live_zeroshot",
                "speaker_name": speaker_label,
                "speaker_similarity": tts_res.speaker_similarity or 0.0,
                "tts_engine": tts_res.engine_used,
                "audio_base64": audio_b64,
                "latency": {
                    "asr_ms": asr_res.inference_time_ms,
                    "emotion_ms": emo_res.inference_time_ms,
                    "nmt_ms": tr_res.inference_time_ms,
                    "tts_ms": tts_res.inference_time_ms,
                    "total_ms": total_ms,
                },
            }

            self.latest_status.update(
                {
                    "current_emotion": emo_res.primary_emotion,
                    "last_latency_ms": total_ms,
                    "audio_status": "speaking" if self.play_locally else "listening",
                }
            )
            self._log_session_turn(turn_event)
            self._emit_event(turn_event)

            if self.play_locally and tts_res.audio.size > 1:
                self._is_playing.set()
                try:
                    self.tts.play_audio(tts_res.audio, tts_res.sample_rate, blocking=True)
                finally:
                    self._is_playing.clear()
                    self.mic.clear_queue()

            self.latest_status["audio_status"] = "listening"
            self._emit_event({"type": "status", "audio_status": "listening"})
