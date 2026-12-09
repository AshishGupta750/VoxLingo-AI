import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.config import settings
from backend.database.db import get_voice_profile, init_db, list_voice_profiles
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService
from backend.services.video_dubbing import MovieVideoDubbingService


def _ensure_test_profile(profile_svc: VoiceProfileService, tts: VoiceGenerationService):
    existing = list_voice_profiles()
    prof = get_voice_profile("spk_ashish_01") or (existing[0] if existing else None)
    if prof is not None:
        return prof

    seed_tts = tts.synthesize(
        "Hello, my name is Ashish and this is my authorized voice sample for cross lingual cloning.",
        language="en",
        gender="male",
        engine="neural_edge",
    )
    return profile_svc.enroll_voice_profile(
        speaker_name="Audit Test Speaker",
        audio=seed_tts.audio,
        sample_rate=seed_tts.sample_rate,
        consent_verified=True,
        consent_note="Automated E2E audit reference profile",
        gender="male",
        primary_language="en",
        profile_id="audit_ref_spk",
    )


def run_all_tests():
    print("=================================================================")
    print("   VOXLINGO AI — COMPLETE ALL-FEATURES END-TO-END AUDIT SUITE")
    print("=================================================================\n")
    init_db()
    results = []

    asr = SpeechRecognitionService(mode="low_latency")
    translator = MultilingualTranslationService()
    emotion_detector = VoiceEmotionDetectionService()
    profile_svc = VoiceProfileService()
    tts = VoiceGenerationService(preferred_engine="auto", default_gender="male")
    tts.profile_service = profile_svc
    tts.voice_cloner.profile_service = profile_svc

    # --- TEST 1: XTTS-v2 Cross-Lingual Self-Voice Cloning (EN -> HI) ---
    print("[1/7] Testing XTTS-v2 Cross-Lingual Voice Cloning (English -> Hindi)...")
    ashish_prof = _ensure_test_profile(profile_svc, tts)

    tr_hi = translator.translate("Hello friends, welcome to VoxLingo AI real time translator.", "en", "hi")
    tts_hi = tts.synthesize(
        tr_hi.translated_text,
        language="hi",
        emotion="happy",
        voice_profile=ashish_prof,
        save_path=settings.OUTPUTS_DIR / "audit_1_en_to_hi_cloned.wav",
    )
    print(f"   -> Text: {tr_hi.translated_text}")
    print(f"   -> Engine: {tts_hi.engine_used} | Similarity: {tts_hi.speaker_similarity:.4f} | Time: {tts_hi.inference_time_ms}ms")
    results.append(("1. XTTS-v2 Self-Voice Clone (EN->HI)", tts_hi.engine_used == "xtts_v2_cloned" and tts_hi.duration_sec > 0.5))

    # --- TEST 2: Punjabi Support (EN -> PA Translation + Speech Synthesis + PA -> EN) ---
    print("\n[2/7] Testing Punjabi (pa) Translation & Speech Synthesis...")
    tr_pa = translator.translate("How are you doing today? The weather is very pleasant.", "en", "pa")
    tts_pa = tts.synthesize(
        tr_pa.translated_text,
        language="pa",
        emotion="happy",
        voice_profile=ashish_prof,
        save_path=settings.OUTPUTS_DIR / "audit_2_punjabi_tts.wav",
    )
    pa_16k = librosa.resample(tts_pa.audio, orig_sr=tts_pa.sample_rate, target_sr=16000)
    asr_pa = asr.transcribe(pa_16k, source_language="pa")
    tr_pa_back = translator.translate(asr_pa.text or tr_pa.translated_text, "pa", "en")
    print(f"   -> Punjabi Text : {tr_pa.translated_text}")
    print(f"   -> Punjabi TTS  : {tts_pa.engine_used} ({tts_pa.duration_sec}s)")
    print(f"   -> Back to EN   : {tr_pa_back.translated_text}")
    results.append(("2. Punjabi (pa) Bidirectional Pipeline", len(tr_pa.translated_text) > 3 and tts_pa.duration_sec > 0.5))

    # --- TEST 3: Emotion & Prosody Detection ---
    print("\n[3/7] Testing Acoustic & Neural Emotion Detection...")
    emo = emotion_detector.detect_emotion(pa_16k, sample_rate=16000, transcript_hint="I am so excited!")
    print(f"   -> Emotion: {emo.primary_emotion} (conf={emo.confidence}) | Pitch: {emo.acoustics.mean_pitch_hz}Hz")
    results.append(("3. Emotion & Prosody Telemetry", emo.acoustics.mean_pitch_hz > 50.0))

    # --- TEST 4: 3-Speaker Movie Dubbing (Man + Woman + Youth/Boy) ---
    print("\n[4/7] Testing Multi-Speaker 3-Person Video Dubbing & Voice Preservation...")
    sample_dir = settings.OUTPUTS_DIR / "audit_movie"
    sample_dir.mkdir(parents=True, exist_ok=True)
    s1 = tts.synthesize("We must reach the station before midnight.", "en", emotion="excited", gender="male", engine="neural_edge")
    s2 = tts.synthesize("Do not worry, I already booked all three tickets.", "en", emotion="happy", gender="female", engine="neural_edge")
    s3_raw = tts.synthesize("Let us hurry up before the train leaves!", "en", emotion="excited", gender="female", engine="neural_edge")
    s3_boy = librosa.effects.pitch_shift(s3_raw.audio, sr=s3_raw.sample_rate, n_steps=3.0)

    sr_mix = 24000
    w1 = librosa.resample(s1.audio, orig_sr=s1.sample_rate, target_sr=sr_mix)
    w2 = librosa.resample(s2.audio, orig_sr=s2.sample_rate, target_sr=sr_mix)
    w3 = librosa.resample(s3_boy, orig_sr=s3_raw.sample_rate, target_sr=sr_mix)
    gap = np.zeros(int(0.75 * sr_mix), dtype=np.float32)
    track = np.concatenate([np.zeros(int(0.3 * sr_mix), dtype=np.float32), w1, gap, w2, gap, w3, np.zeros(int(0.4 * sr_mix), dtype=np.float32)])
    t_arr = np.arange(len(track)) / float(sr_mix)
    bg_music = 0.03 * np.sin(2 * np.pi * 240 * t_arr).astype(np.float32)
    stereo = np.stack([track + bg_music, track - bg_music], axis=1)

    wav_in = sample_dir / "three_speakers.wav"
    mp4_in = sample_dir / "three_speakers.mp4"
    sf.write(str(wav_in), stereo, sr_mix)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x0f172a:s=1280x720:d={len(track)/sr_mix:.2f}:r=24",
            "-i", str(wav_in), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(mp4_in)
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    dubber = MovieVideoDubbingService(asr, translator, emotion_detector, profile_svc, tts)
    dub_report = dubber.dub_video(
        input_media_path=mp4_in,
        target_lang="hi",
        source_lang="en",
        output_filename="audit_4_three_speakers_dubbed_hi.mp4",
    )
    print(f"   -> Speakers Detected: {dub_report['total_speakers_detected']} (Expected >= 2-3)")
    for c in dub_report.get("cast_summary", []):
        print(f"      * {c['speaker_label']}: register={c['register']}, pitch={c['avg_pitch_hz']}Hz, lines={c['lines_count']}")
    for d in dub_report["dialogues"]:
        print(f"      Line {d['segment_id']} [{d['speaker_label']}]: {d['source_text']} -> {d['translated_text']} (sim={d['speaker_similarity']})")
    results.append(("4. Multi-Speaker Movie Dubbing", dub_report["total_speakers_detected"] >= 2 and dub_report["dialogue_lines_count"] == 3))

    # --- TEST 5-7: FastAPI REST API Endpoints ---
    print("\n[5/7] Testing FastAPI REST API Endpoints...")
    from backend.main import app
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        r_stats = client.get("/api/dashboard/stats")
        r_prof = client.get("/api/voice-profiles")
        r_cfg = client.post("/api/live/configure", json={"source_lang": "en", "target_lang": "pa", "voice_mode": "cloned"})
        results.append(("5. FastAPI Health & Dashboard API", r_health.status_code == 200 and r_stats.status_code == 200))
        results.append(("6. FastAPI Voice Profiles API", r_prof.status_code == 200 and len(r_prof.json()["profiles"]) >= 1))
        results.append(("7. FastAPI Live Configure (Punjabi)", r_cfg.status_code == 200 and r_cfg.json()["live_status"]["target_lang"] == "pa"))

    print("\n==================== FINAL AUDIT SUMMARY ====================")
    all_passed = True
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"  [{status}] {name}")
    print("=============================================================")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    run_all_tests()
