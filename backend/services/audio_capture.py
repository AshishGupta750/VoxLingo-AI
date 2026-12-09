import queue
import threading
from typing import List, Dict, Optional
import numpy as np
try:
    import sounddevice as sd
except Exception:
    sd = None
from loguru import logger
from backend.config import settings


class MicrophoneCaptureService:
    """
    Captures live 16kHz mono float32 audio frames from a selected microphone
    into a thread-safe queue for downstream VAD and ASR processing.
    """

    # Silero VAD requires strictly 512 samples per chunk at 16000 Hz (32 ms)
    FRAME_SAMPLES = 512

    def __init__(
        self,
        sample_rate: int = settings.SAMPLE_RATE,
        channels: int = settings.CHANNELS,
        device_index: Optional[int] = None,
        max_queue_frames: int = 500,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.device_index = device_index
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_frames)
        self._stream: Optional[sd.InputStream] = None
        self._is_running = threading.Event()

    @staticmethod
    def list_input_devices() -> List[Dict]:
        """Return available audio input devices on the system."""
        devices = []
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append(
                    {
                        "index": idx,
                        "name": dev["name"],
                        "channels": dev["max_input_channels"],
                        "default_samplerate": dev["default_samplerate"],
                    }
                )
        return devices

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning(f"Audio stream status flag: {status}")
        if not self._is_running.is_set():
            return

        # Flatten to 1D float32 mono array
        mono_frame = indata[:, 0].copy().astype(np.float32)
        try:
            self.audio_queue.put_nowait(mono_frame)
        except queue.Full:
            # Drop oldest frame to keep latency bounded if consumer lags
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(mono_frame)
            except queue.Empty:
                pass

    def start(self) -> None:
        """Start capturing microphone audio."""
        if self._is_running.is_set():
            logger.info("Microphone capture already running.")
            return

        self.clear_queue()
        self._is_running.set()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.FRAME_SAMPLES,
            device=self.device_index,
            channels=self.channels,
            dtype="float32",
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info(
            f"Microphone capture started (SR={self.sample_rate}Hz, blocksize={self.FRAME_SAMPLES}, device={self.device_index})"
        )

    def stop(self) -> None:
        """Stop capturing microphone audio cleanly."""
        self._is_running.clear()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Microphone capture stopped.")

    def read_frame(self, timeout: float = 0.2) -> Optional[np.ndarray]:
        """Read next 32ms float32 audio frame from the queue."""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear_queue(self) -> None:
        """Flush buffered audio frames."""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    @property
    def is_running(self) -> bool:
        return self._is_running.is_set()
