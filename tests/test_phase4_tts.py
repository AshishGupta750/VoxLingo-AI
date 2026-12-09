import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import settings
from backend.services.translation import MultilingualTranslationService
from backend.services.voice_generation import VoiceGenerationService
from backend.services.audio_capture import MicrophoneCaptureService
from backend.services.audio_processing import SpeechSegmenter
from backend.services.speech_recognition import SpeechRecognitionService


def run_tts_verification():
    print("=== 1. MULTI-SENTENCE TRANSLATION + EXPRESSIVE TTS TEST ===")
    translator = MultilingualTranslationService()
    tts = VoiceGenerationService(preferred_engine="auto", default_gender="male")

    # Test 1: Multi-sentence English -> Happy Hindi
    en_text = "Hello, how are you? I am really happy to meet you today!"
    tr_hi = translator.translate(en_text, source_lang="en", target_lang="hi", use_context=False)
    print(f"EN -> HI Translation: {tr_hi.translated_text}")

    res_hi = tts.synthesize(
        tr_hi.translated_text,
        language="hi",
        emotion="happy",
        save_path=settings.OUTPUTS_DIR / "phase4_happy_hindi.wav",
    )
    print(f"[Hindi Happy TTS] engine={res_hi.engine_used} | voice={res_hi.voice_id} | dur={res_hi.duration_sec}s | lat={res_hi.inference_time_ms}ms")
    tts.play_audio(res_hi.audio, res_hi.sample_rate, blocking=True)

    # Test 2: Offline Punjabi MMS-TTS (works 100% without internet)
    pa_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਵੌਕਸਲਿੰਗੋ ਏਆਈ ਵਿੱਚ ਤੁਹਾਡਾ ਸੁਆਗਤ ਹੈ।"
    res_pa = tts.synthesize(
        pa_text,
        language="pa",
        emotion="neutral",
        engine="offline_mms",
        save_path=settings.OUTPUTS_DIR / "phase4_offline_punjabi.wav",
    )
    print(f"[Punjabi Offline MMS-TTS] engine={res_pa.engine_used} | dur={res_pa.duration_sec}s | lat={res_pa.inference_time_ms}ms")
    tts.play_audio(res_pa.audio, res_pa.sample_rate, blocking=True)

    # Test 3: Live Mic English -> Spoken Hindi Loop (15 seconds)
    print("\n=== 2. LIVE SPEECH-TO-SPEECH TRANSLATION (Speak English -> Hear Hindi) ===")
    mic = MicrophoneCaptureService()
    segmenter = SpeechSegmenter(mode="low_latency", enable_noise_reduction=True)
    asr = SpeechRecognitionService(mode="low_latency")

    print("Speak one English sentence now (15s window)...\n")
    mic.start()
    start_t = time.time()
    try:
        while time.time() - start_t < 15:
            frame = mic.read_frame(timeout=0.2)
            if frame is None:
                continue
            utterance, _ = segmenter.process_frame(frame)
            if utterance is not None:
                # Pause mic briefly so TTS speaker output doesn't echo back into mic
                mic.stop()
                asr_res = asr.transcribe(utterance, source_language="en")
                if asr_res.text:
                    tr_res = translator.translate(asr_res.text, source_lang="en", target_lang="hi")
                    tts_res = tts.synthesize(tr_res.translated_text, language="hi", emotion="happy")
                    print(
                        f"Original (EN)   : {asr_res.text}\n"
                        f"Translated (HI) : {tr_res.translated_text}\n"
                        f"Total Pipeline  : ASR={asr_res.inference_time_ms}ms + NMT={tr_res.inference_time_ms}ms + TTS={tts_res.inference_time_ms}ms\n"
                    )
                    tts.play_audio(tts_res.audio, tts_res.sample_rate, blocking=True)
                mic.start()
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()


if __name__ == "__main__":
    run_tts_verification()
