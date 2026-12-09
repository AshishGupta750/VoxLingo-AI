import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.voice_generation import VoiceGenerationService


def capture_utterance(prompt: str, seconds: float = 4.0, sr: int = 16000):
    print(f"\n{prompt}")
    time.sleep(0.8)
    print("🎙️  SPEAK NOW...")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("✅ Captured.")
    return audio[:, 0]


def run_phase6_test():
    print("=== VOXLINGO AI PHASE 6: VOICE EMOTION DETECTION & EXPRESSIVE DUBBING ===")
    emotion_svc = VoiceEmotionDetectionService()
    asr_svc = SpeechRecognitionService(mode="low_latency")
    tr_svc = MultilingualTranslationService()
    tts_svc = VoiceGenerationService(preferred_engine="auto", default_gender="male")

    prompts = [
        "1) Speak with HAPPY / EXCITED energy (e.g., 'I cannot believe we finally won!'):",
        "2) Speak with SAD / LOW energy (e.g., 'I don't think I can do this anymore.'):",
    ]

    for p in prompts:
        wav = capture_utterance(p, seconds=4.0)
        asr_res = asr_svc.transcribe(wav, source_language="en")
        emo_res = emotion_svc.detect_emotion(wav, sample_rate=16000, transcript_hint=asr_res.text)

        print(
            f"\n[Emotion Analysis Result]\n"
            f"  Transcript       : {asr_res.text}\n"
            f"  Detected Emotion : {emo_res.primary_emotion.upper()} (confidence={emo_res.confidence:.2f}, uncertain={emo_res.is_uncertain_or_mixed})\n"
            f"  Top Scores       : {emo_res.emotion_scores}\n"
            f"  Acoustics        : Pitch={emo_res.acoustics.mean_pitch_hz}Hz (±{emo_res.acoustics.pitch_std_hz}Hz) | "
            f"Speed={emo_res.acoustics.speaking_rate_syllables_sec} syll/s | Intensity={emo_res.acoustics.mean_intensity_db}dB | "
            f"Pauses={emo_res.acoustics.pause_ratio*100:.1f}%\n"
            f"  SER Latency      : {emo_res.inference_time_ms} ms\n"
        )

        if asr_res.text:
            tr_res = tr_svc.translate(asr_res.text, source_lang="en", target_lang="hi")
            tts_res = tts_svc.synthesize(
                tr_res.translated_text,
                language="hi",
                emotion=emo_res.tts_delivery_emotion,
            )
            print(f"  Translated (HI)  : {tr_res.translated_text} [Delivery='{emo_res.tts_delivery_emotion}']")
            tts_svc.play_audio(tts_res.audio, tts_res.sample_rate, blocking=True)


if __name__ == "__main__":
    run_phase6_test()
