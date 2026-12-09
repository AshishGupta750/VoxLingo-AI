import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import sounddevice as sd
from backend.config import settings
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService


def record_consent_sample(seconds: float = 5.0, sr: int = 16000) -> np.ndarray:
    print(f"Recording {seconds}s voice sample in 1 second... Speak naturally into your mic!")
    time.sleep(1.0)
    print("🎙️  RECORDING NOW...")
    rec = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("✅ Recording complete.\n")
    return rec[:, 0]


def run_phase5_test():
    print("=== VOXLINGO AI PHASE 5: CONSENTED VOICE PROFILES & IDENTITY PRESERVATION ===")
    profile_svc = VoiceProfileService()
    tts_svc = VoiceGenerationService(preferred_engine="auto", default_gender="male")

    # 1. Verify consent enforcement guardrail
    dummy_audio = np.random.randn(16000 * 3).astype(np.float32) * 0.05
    try:
        profile_svc.enroll_voice_profile(
            speaker_name="Unauthorized Test",
            audio=dummy_audio,
            sample_rate=16000,
            consent_verified=False,
            consent_note="No consent",
        )
        raise AssertionError("Security failure: unconsented profile was allowed!")
    except PermissionError as e:
        print(f"[Consent Guardrail Verified] Blocked unconsented enrollment: {e}\n")

    # 2. Record your real consented reference audio (5 seconds)
    sample_audio = record_consent_sample(seconds=5.0, sr=16000)

    profile = profile_svc.enroll_voice_profile(
        speaker_name="Ashish (Authorized User)",
        audio=sample_audio,
        sample_rate=16000,
        consent_verified=True,
        consent_note="Self-recorded live microphone sample with explicit user consent.",
        gender="male",
        primary_language="en",
        profile_id="spk_ashish_01",
    )
    print(
        f"[Profile Enrolled]\n"
        f"  ID                : {profile['profile_id']}\n"
        f"  Speaker           : {profile['speaker_name']}\n"
        f"  Median Pitch (F0) : {profile['median_pitch_hz']} Hz\n"
        f"  Spectral Centroid : {profile['spectral_centroid_hz']} Hz\n"
    )

    # 3. Verify speaker identification against enrolled voiceprint
    matched_prof, id_score = profile_svc.identify_speaker(sample_audio, sr=16000)
    print(f"[Speaker Identification] Matched='{matched_prof['speaker_name'] if matched_prof else None}' | Cosine Similarity={id_score}\n")

    # 4. Generate cross-lingual Hindi speech using your authorized voice profile
    hindi_sentence = "नमस्ते दोस्तों! आज हम वੌक्सलिंगो एआई की वॉयस क्लोनिंग तकनीक का परीक्षण कर रहे हैं।"
    cloned_res = tts_svc.synthesize(
        text="नमस्ते दोस्तों! आज हम वॉक्सलिंगो एआई की वॉयस क्लोनिंग तकनीक का परीक्षण कर रहे हैं।",
        language="hi",
        emotion="happy",
        voice_profile=profile,
        save_path=settings.OUTPUTS_DIR / "phase5_cloned_hindi.wav",
    )

    print(
        f"[Cross-Lingual Cloned Synthesis]\n"
        f"  Engine             : {cloned_res.engine_used}\n"
        f"  Voice Profile      : {cloned_res.voice_id}\n"
        f"  Duration           : {cloned_res.duration_sec}s | Latency: {cloned_res.inference_time_ms}ms\n"
        f"  Speaker Similarity : {cloned_res.speaker_similarity} (ECAPA-TDNN Cosine)\n"
        f"  Saved To           : {cloned_res.output_path}\n"
    )
    print("Playing cloned Hindi output...")
    tts_svc.play_audio(cloned_res.audio, cloned_res.sample_rate, blocking=True)


if __name__ == "__main__":
    run_phase5_test()
