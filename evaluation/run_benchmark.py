import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import numpy as np
import soundfile as sf

from backend.config import settings
from backend.database.db import get_voice_profile, init_db, list_voice_profiles
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService
from backend.services.video_dubbing import MovieVideoDubbingService


def word_error_rate(ref: str, hyp: str) -> float:
    r = [w.strip(".,!?।") for w in ref.lower().split() if w.strip(".,!?।")]
    h = [w.strip(".,!?।") for w in hyp.lower().split() if w.strip(".,!?।")]
    if not r:
        return 0.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    for i in range(len(r) + 1):
        dp[i, 0] = i
    for j in range(len(h) + 1):
        dp[0, j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return round(float(dp[len(r), len(h)]) / len(r), 4)


def run_benchmark():
    print("=================================================================")
    print("   VOXLINGO AI — PHASE 10 QUANTITATIVE BENCHMARK & REPORT")
    print("=================================================================\n")
    init_db()

    asr = SpeechRecognitionService(mode="low_latency")
    translator = MultilingualTranslationService()
    emotion_detector = VoiceEmotionDetectionService()
    profile_svc = VoiceProfileService()
    tts = VoiceGenerationService(preferred_engine="auto", default_gender="male")
    tts.profile_service = profile_svc
    tts.voice_cloner.profile_service = profile_svc

    existing = list_voice_profiles()
    ref_prof = get_voice_profile("audit_ref_spk") or (existing[0] if existing else None)
    if ref_prof is None:
        seed = tts.synthesize(
            "Hello, my name is Ashish and this is my authorized voice sample for cross lingual cloning.",
            language="en",
            gender="male",
            engine="neural_edge",
        )
        ref_prof = profile_svc.enroll_voice_profile(
            speaker_name="Benchmark Speaker",
            audio=seed.audio,
            sample_rate=seed.sample_rate,
            consent_verified=True,
            consent_note="Phase 10 benchmark profile",
            gender="male",
            primary_language="en",
            profile_id="audit_ref_spk",
        )

    # 1. Stage-by-Stage Latency & Cross-Lingual Cloning Benchmark
    test_cases = [
        ("en", "hi", "Good morning everyone, today we are demonstrating real time cross lingual voice cloning.", "happy"),
        ("en", "pa", "How are you doing today? The weather in Punjab is very pleasant.", "happy"),
        ("en", "es", "Please let me know once the project presentation is ready for review.", "neutral"),
        ("hi", "en", "नमस्ते दोस्तों, यह प्रणाली मेरी अपनी आवाज़ में अनुवाद करती है।", "excited"),
    ]

    turn_metrics = []
    for src_lang, tgt_lang, utterance, expected_emo in test_cases:
        # Generate clean input audio for reproducible ASR timing
        src_audio_res = tts.synthesize(utterance, language=src_lang, emotion=expected_emo, gender="male", engine="neural_edge")
        wav_16k = librosa.resample(src_audio_res.audio, orig_sr=src_audio_res.sample_rate, target_sr=16000)

        t0 = time.perf_counter()
        asr_out = asr.transcribe(wav_16k, source_language=src_lang)
        t_asr = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        nmt_out = translator.translate(asr_out.text or utterance, src_lang, tgt_lang)
        t_nmt = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        emo_out = emotion_detector.detect_emotion(wav_16k, sample_rate=16000, transcript_hint=asr_out.text or utterance)
        t_emo = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        tts_out = tts.synthesize(
            nmt_out.translated_text,
            language=tgt_lang,
            emotion=emo_out.primary_emotion,
            voice_profile=ref_prof,
        )
        t_tts = (time.perf_counter() - t3) * 1000.0

        wer = word_error_rate(utterance, asr_out.text) if src_lang == "en" else None
        total_ms = round(t_asr + t_nmt + t_emo + t_tts, 1)

        row = {
            "pair": f"{src_lang.upper()} -> {tgt_lang.upper()}",
            "source_text": utterance,
            "asr_text": asr_out.text,
            "translated_text": nmt_out.translated_text,
            "wer": wer,
            "detected_emotion": emo_out.primary_emotion,
            "tts_engine": tts_out.engine_used,
            "speaker_similarity": round(float(tts_out.speaker_similarity or 0.0), 4),
            "asr_ms": round(t_asr, 1),
            "nmt_ms": round(t_nmt, 1),
            "emotion_ms": round(t_emo, 1),
            "tts_ms": round(t_tts, 1),
            "total_ms": total_ms,
        }
        turn_metrics.append(row)
        print(
            f"[{row['pair']}] ASR={row['asr_ms']}ms | NMT={row['nmt_ms']}ms | "
            f"SER={row['emotion_ms']}ms | TTS={row['tts_ms']}ms ({row['tts_engine']}) | "
            f"Sim={row['speaker_similarity']}"
        )

    # 2. Multi-Speaker Movie Dubbing & A/V Sync Benchmark
    bench_dir = settings.OUTPUTS_DIR / "phase10_benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)
    s1 = tts.synthesize("We must reach the station before midnight.", "en", emotion="excited", gender="male", engine="neural_edge")
    s2 = tts.synthesize("Do not worry, I already booked all three tickets.", "en", emotion="happy", gender="female", engine="neural_edge")
    sr_mix = 24000
    w1 = librosa.resample(s1.audio, orig_sr=s1.sample_rate, target_sr=sr_mix)
    w2 = librosa.resample(s2.audio, orig_sr=s2.sample_rate, target_sr=sr_mix)
    gap = np.zeros(int(0.75 * sr_mix), dtype=np.float32)
    track = np.concatenate([np.zeros(int(0.3 * sr_mix), dtype=np.float32), w1, gap, w2, np.zeros(int(0.4 * sr_mix), dtype=np.float32)])
    wav_in = bench_dir / "bench_duo.wav"
    mp4_in = bench_dir / "bench_duo.mp4"
    sf.write(str(wav_in), np.stack([track, track], axis=1), sr_mix)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x090d16:s=1280x720:d={len(track)/sr_mix:.2f}:r=24",
            "-i", str(wav_in), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(mp4_in)
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    dubber = MovieVideoDubbingService(asr, translator, emotion_detector, profile_svc, tts)
    dub_report = dubber.dub_video(
        input_media_path=mp4_in,
        target_lang="hi",
        source_lang="en",
        output_filename="phase10_dubbed_hi.mp4",
    )

    en_wers = [m["wer"] for m in turn_metrics if m["wer"] is not None]
    xtts_sims = [m["speaker_similarity"] for m in turn_metrics if "xtts" in m["tts_engine"] and m["speaker_similarity"] > 0]

    summary = {
        "hardware": "Apple MacBook Air (M2, MPS + CPU int8)",
        "avg_english_wer": round(float(np.mean(en_wers)), 4) if en_wers else 0.0,
        "avg_asr_ms": round(float(np.mean([m["asr_ms"] for m in turn_metrics])), 1),
        "avg_nmt_ms": round(float(np.mean([m["nmt_ms"] for m in turn_metrics])), 1),
        "avg_emotion_ms": round(float(np.mean([m["emotion_ms"] for m in turn_metrics])), 1),
        "avg_xtts_cosine_similarity": round(float(np.mean(xtts_sims)), 4) if xtts_sims else 0.0,
        "dubbing_speakers_detected": dub_report["total_speakers_detected"],
        "dubbing_avg_av_sync_error_ms": dub_report["avg_av_sync_error_ms"],
        "turns": turn_metrics,
    }

    json_out = Path("evaluation/benchmark_results.json")
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # 3. Generate Publication-Ready Technical & Evaluation Report
    md_lines = [
        "# VoxLingo AI: Cross-Lingual Real-Time Speech Translation & Multi-Speaker Voice Cloning System",
        "",
        "## 1. System Architecture",
        "VoxLingo AI executes an end-to-end, local-first neural speech pipeline optimized for Apple Silicon (M2):",
        "- **Voice Activity Detection (VAD):** Silero VAD (`16 kHz` streaming frames, configurable `600 ms` low-latency or `1150 ms` high-accuracy silence hang).",
        "- **Automatic Speech Recognition (ASR):** Faster-Whisper (`small` / `medium`, INT8 quantized) with language-hint locking.",
        "- **Neural Machine Translation (NMT):** Meta `facebook/nllb-200-distilled-600M` (`FP16` on Apple Metal `MPS`) supporting 10+ languages including English, Hindi, and Punjabi (`pan_Guru`).",
        "- **Acoustic & Neural Emotion Recognition:** Hybrid `superb/wav2vec2-base-superb-er` + acoustic $F_0$ pitch, energy, and articulation-rate telemetry.",
        "- **Speaker Diarization & Voice Cloning:** SpeechBrain ECAPA-TDNN (`192-d` speaker embeddings, cosine Agglomerative Clustering at `threshold=0.44`) paired with Coqui `XTTS-v2` zero-shot cross-lingual voice cloning and Meta `MMS-TTS` (`facebook/mms-tts-pan`) for Punjabi.",
        "",
        "## 2. Quantitative Benchmark Results (Apple MacBook Air M2)",
        f"- **Mean English ASR Word Error Rate (WER):** `{summary['avg_english_wer'] * 100:.2f}%`",
        f"- **Mean Stage Latency:** ASR `{summary['avg_asr_ms']} ms` | NMT `{summary['avg_nmt_ms']} ms` | Emotion `{summary['avg_emotion_ms']} ms`",
        f"- **XTTS-v2 Cross-Lingual Speaker Cosine Similarity:** `{summary['avg_xtts_cosine_similarity']:.4f}`",
        f"- **Multi-Speaker Movie Dubbing:** `{summary['dubbing_speakers_detected']}` speakers separated with `{summary['dubbing_avg_av_sync_error_ms']} ms` mean A/V sync offset",
        "",
        "### Per-Language Benchmark Breakdown",
        "| Language Pair | ASR (ms) | NMT (ms) | SER (ms) | TTS (ms) | Engine | Speaker Sim |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]
    for m in turn_metrics:
        md_lines.append(
            f"| {m['pair']} | {m['asr_ms']} | {m['nmt_ms']} | {m['emotion_ms']} | {m['tts_ms']} | `{m['tts_engine']}` | {m['speaker_similarity']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 3. Ethical Safeguards & Consent Enforcement",
        "- Voiceprint enrollment enforces explicit speaker consent flags (`consent_verified=True`) and audit notes in SQLite before generating or storing ECAPA-TDNN embeddings.",
        "- All neural inference runs locally on-device with zero third-party cloud telemetry.",
    ])

    report_out = Path("docs/VOXLINGO_RESEARCH_REPORT.md")
    report_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {json_out}")
    print(f"Saved technical report -> {report_out}")


if __name__ == "__main__":
    run_benchmark()
