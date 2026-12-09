import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.real_time_pipeline import RealTimeTranslationPipeline


def on_live_event(event: dict):
    if event.get("type") == "translation_turn":
        lat = event["latency"]
        print(
            f"\n==================== LIVE TRANSLATION TURN ====================\n"
            f"  Language  : {event['source_lang_name']} ({event['language_confidence']:.2f}) -> {event['target_lang'].upper()}\n"
            f"  Speaker   : {event['speaker_name']} (sim={event['speaker_similarity']})\n"
            f"  Emotion   : {event['emotion'].upper()} (conf={event['emotion_confidence']:.2f}) | Pitch={event['acoustics']['mean_pitch_hz']}Hz\n"
            f"  Original  : {event['source_text']}\n"
            f"  Translated: {event['translated_text']}\n"
            f"  Latency   : Total={lat['total_ms']}ms (ASR={lat['asr_ms']} | SER={lat['emotion_ms']} | NMT={lat['nmt_ms']} | TTS={lat['tts_ms']})\n"
            f"===============================================================\n"
        )


def run_phase7_live_test():
    print("=== VOXLINGO AI PHASE 7: FULL REAL-TIME TRANSLATOR PIPELINE ===")
    pipeline = RealTimeTranslationPipeline()
    pipeline.configure(
        source_lang="en",
        target_lang="hi",
        mode="low_latency",
        voice_mode="cloned",
        profile_id="spk_ashish_01",
        play_locally=True,
        using_headphones=False,
    )
    pipeline.set_event_callback(on_live_event)

    print("\n🎙️  Starting continuous live translation for 30 seconds...")
    print("Speak naturally in English (e.g., 'Hello! I am excited to test VoxLingo AI today!').")
    print("Your translated Hindi response will play automatically after each pause.\n")

    pipeline.start()
    try:
        time.sleep(30)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        pipeline.stop()
        print("Phase 7 continuous streaming session completed.")


if __name__ == "__main__":
    run_phase7_live_test()
