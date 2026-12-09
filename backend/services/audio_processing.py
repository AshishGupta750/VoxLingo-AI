from collections import deque
from typing import Deque, List, Optional, Tuple
import numpy as np
import torch
import noisereduce as nr
from silero_vad import load_silero_vad
from loguru import logger
from backend.config import settings


class SpeechSegmenter:
    """
    Combines Silero VAD with an RMS energy gate to prevent ambient room noise
    from triggering false utterances or Whisper repetition loops.
    """

    FRAME_SAMPLES = 512  # 32 ms at 16 kHz

    def __init__(
        self,
        sample_rate: int = settings.SAMPLE_RATE,
        vad_threshold: float = 0.62,
        min_rms_energy: float = 0.008,
        mode: str = "low_latency",
        enable_noise_reduction: bool = True,
        max_utterance_seconds: float = 7.0,
    ):
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.min_rms_energy = min_rms_energy
        self.enable_noise_reduction = enable_noise_reduction
        self.max_utterance_samples = int(max_utterance_seconds * sample_rate)

        logger.info("Loading Silero VAD model...")
        self.vad_model = load_silero_vad(onnx=False)
        self.vad_model.eval()

        self.pre_roll: Deque[np.ndarray] = deque(maxlen=10)
        self.speech_buffer: List[np.ndarray] = []
        self.is_speaking: bool = False
        self.silence_frames: int = 0
        self.total_speech_samples: int = 0

        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        silence_ms = (
            settings.SILENCE_DURATION_MS_HIGH_ACCURACY
            if mode == "high_accuracy"
            else settings.SILENCE_DURATION_MS_LOW_LATENCY
        )
        self.max_utterance_samples = int((11.0 if mode == "high_accuracy" else 7.0) * self.sample_rate)
        frame_ms = (self.FRAME_SAMPLES / self.sample_rate) * 1000.0
        self.silence_frames_threshold = max(1, int(silence_ms / frame_ms))
        logger.info(
            f"SpeechSegmenter mode='{mode}' (silence_hang={silence_ms}ms / {self.silence_frames_threshold} frames)"
        )

    def reset_state(self) -> None:
        self.vad_model.reset_states()
        self.pre_roll.clear()
        self.speech_buffer.clear()
        self.is_speaking = False
        self.silence_frames = 0
        self.total_speech_samples = 0

    @torch.no_grad()
    def get_speech_probability(self, frame: np.ndarray) -> float:
        tensor_frame = torch.from_numpy(frame).float()
        prob = self.vad_model(tensor_frame, self.sample_rate).item()
        return float(prob)

    def clean_audio(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio

        cleaned = audio
        if self.enable_noise_reduction and audio.size > int(0.4 * self.sample_rate):
            try:
                cleaned = nr.reduce_noise(
                    y=audio,
                    sr=self.sample_rate,
                    stationary=True,
                    prop_decrease=0.75,
                )
            except Exception as exc:
                logger.warning(f"Noise reduction skipped: {exc}")

        peak = np.max(np.abs(cleaned))
        if peak > 1e-6:
            cleaned = (cleaned / peak) * 0.90
        return cleaned.astype(np.float32)

    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        if frame.shape[0] != self.FRAME_SAMPLES:
            raise ValueError(f"Expected {self.FRAME_SAMPLES} samples, got {frame.shape[0]}")

        frame_rms = float(np.sqrt(np.mean(np.square(frame))))
        prob = self.get_speech_probability(frame)
        is_speech_frame = (prob >= self.vad_threshold) and (frame_rms >= self.min_rms_energy)

        if not self.is_speaking:
            if is_speech_frame:
                self.is_speaking = True
                self.silence_frames = 0
                self.speech_buffer = list(self.pre_roll)
                self.speech_buffer.append(frame)
                self.total_speech_samples = sum(len(c) for c in self.speech_buffer)
                self.pre_roll.clear()
            else:
                self.pre_roll.append(frame)
            return None, prob

        self.speech_buffer.append(frame)
        self.total_speech_samples += len(frame)

        if is_speech_frame:
            self.silence_frames = 0
        else:
            self.silence_frames += 1

        if (
            self.silence_frames >= self.silence_frames_threshold
            or self.total_speech_samples >= self.max_utterance_samples
        ):
            utterance = np.concatenate(self.speech_buffer, axis=0)
            self.speech_buffer.clear()
            self.is_speaking = False
            self.silence_frames = 0
            self.total_speech_samples = 0
            self.vad_model.reset_states()

            # Reject clips shorter than 0.45s or below speech energy floor
            overall_rms = float(np.sqrt(np.mean(np.square(utterance))))
            if utterance.size < int(0.45 * self.sample_rate) or overall_rms < self.min_rms_energy:
                return None, prob

            return self.clean_audio(utterance), prob

        return None, prob
