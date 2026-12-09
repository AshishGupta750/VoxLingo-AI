import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jiwer import wer
from backend.services.audio_capture import MicrophoneCaptureService
from backend.services.audio_processing import SpeechSegmenter
from backend.services.speech_recognition import SpeechRecognitionService


def evaluate_wer_sample(reference: str, hypothesis: str) -> float:
    score = wer(reference.lower().strip(), hypothesis.lower().strip())
    return round(score * 100.0, 2)


def run_live_asr_demo(duration_seconds: int = 25):
    print("=== VOXLINGO AI PHASE 2: LIVE VAD + MULTILINGUAL ASR TEST ===")
    print("Initializing models (first run downloads Faster-Whisper 'small' ~480MB)...")

    mic = MicrophoneCaptureService()
    segmenter = SpeechSegmenter(mode="low_latency", enable_noise_reduction=True)
    asr = SpeechRecognitionService(mode="low_latency")

    print(f"\nListening for {duration_seconds} seconds... Speak in English, Hindi, Punjabi, etc.!")
    print("Pause briefly (~0.6s) after each sentence to see transcription.\n")

    mic.start()
    start_time = time.time()
    utterance_count = 0

    try:
        while time.time() - start_time < duration_seconds:
            frame = mic.read_frame(timeout=0.2)
            if frame is None:
                continue

            utterance, vad_prob = segmenter.process_frame(frame)
            if utterance is not None:
                utterance_count += 1
                result = asr.transcribe(utterance, source_language=None)
                if result.text:
                    print(
                        f"[{utterance_count}] ({result.language_name} | conf={result.language_probability:.2f} | "
                        f"dur={result.audio_duration_sec}s | lat={result.inference_time_ms}ms | RTF={result.rtf})\n"
                        f"    Transcript: {result.text}\n"
                    )
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        mic.stop()

    print(f"Session complete. Captured and transcribed {utterance_count} speech segments.")


if __name__ == "__main__":
    run_live_asr_demo(duration_seconds=25)
