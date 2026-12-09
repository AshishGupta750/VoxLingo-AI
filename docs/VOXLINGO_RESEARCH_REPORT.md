# VoxLingo AI: Cross-Lingual Real-Time Speech Translation & Multi-Speaker Voice Cloning System

## 1. System Architecture
VoxLingo AI executes an end-to-end, local-first neural speech pipeline optimized for Apple Silicon (M2):
- **Voice Activity Detection (VAD):** Silero VAD (`16 kHz` streaming frames, configurable `600 ms` low-latency or `1150 ms` high-accuracy silence hang).
- **Automatic Speech Recognition (ASR):** Faster-Whisper (`small` / `medium`, INT8 quantized) with language-hint locking.
- **Neural Machine Translation (NMT):** Meta `facebook/nllb-200-distilled-600M` (`FP16` on Apple Metal `MPS`) supporting 10+ languages including English, Hindi, and Punjabi (`pan_Guru`).
- **Acoustic & Neural Emotion Recognition:** Hybrid `superb/wav2vec2-base-superb-er` + acoustic $F_0$ pitch, energy, and articulation-rate telemetry.
- **Speaker Diarization & Voice Cloning:** SpeechBrain ECAPA-TDNN (`192-d` speaker embeddings, cosine Agglomerative Clustering at `threshold=0.44`) paired with Coqui `XTTS-v2` zero-shot cross-lingual voice cloning and Meta `MMS-TTS` (`facebook/mms-tts-pan`) for Punjabi.

## 2. Quantitative Benchmark Results (Apple MacBook Air M2)
- **Mean English ASR Word Error Rate (WER):** `10.26%`
- **Mean Stage Latency:** ASR `2815.3 ms` | NMT `6107.6 ms` | Emotion `1882.7 ms`
- **XTTS-v2 Cross-Lingual Speaker Cosine Similarity:** `0.3645`
- **Multi-Speaker Movie Dubbing:** `2` speakers separated with `317.9 ms` mean A/V sync offset

### Per-Language Benchmark Breakdown
| Language Pair | ASR (ms) | NMT (ms) | SER (ms) | TTS (ms) | Engine | Speaker Sim |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| EN -> HI | 2811.2 | 2058.6 | 484.8 | 40428.1 | `xtts_v2_cloned` | 0.3070 |
| EN -> PA | 2201.5 | 8996.6 | 3550.9 | 12385.5 | `offline_mms` | 0.0298 |
| EN -> ES | 1883.7 | 5236.5 | 289.5 | 31311.7 | `xtts_v2_cloned` | 0.2886 |
| HI -> EN | 4364.9 | 8138.7 | 3205.4 | 28370.1 | `xtts_v2_cloned` | 0.4979 |

## 3. Ethical Safeguards & Consent Enforcement
- Voiceprint enrollment enforces explicit speaker consent flags (`consent_verified=True`) and audit notes in SQLite before generating or storing ECAPA-TDNN embeddings.
- All neural inference runs locally on-device with zero third-party cloud telemetry.