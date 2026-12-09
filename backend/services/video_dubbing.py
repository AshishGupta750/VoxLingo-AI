from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple
import librosa
import numpy as np
import soundfile as sf
from loguru import logger
from backend.config import settings
from backend.database.db import get_voice_profile
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService
from backend.services.speaker_detection import MultiSpeakerDiarizationService


# Global live progress registry polled by /api/dubbing/status/{job_id}
DUB_JOBS: Dict[str, Dict] = {}


@dataclass
class DubbedDialogueLine:
    segment_id: int
    speaker_label: str
    assigned_voice_profile: Optional[str]
    start_sec: float
    end_sec: float
    original_duration_sec: float
    dubbed_duration_sec: float
    sync_error_ms: float
    source_lang: str
    source_text: str
    translated_text: str
    emotion: str
    emotion_confidence: float
    speaker_similarity: Optional[float]


class MovieVideoDubbingService:
    """
    AI Movie & Video Dubbing Studio:
    Automatically extracts each actor's exact voice & emotional tone from the video,
    translates dialogue, clones every speaker's voice via kNN-VC, preserves background SFX,
    and reports real-time percentage progress (0% -> 100%).
    """

    def __init__(
        self,
        asr: SpeechRecognitionService,
        translator: MultilingualTranslationService,
        emotion_detector: VoiceEmotionDetectionService,
        profile_service: VoiceProfileService,
        tts: VoiceGenerationService,
    ):
        self.asr = asr
        self.translator = translator
        self.emotion_detector = emotion_detector
        self.profile_service = profile_service
        self.tts = tts
        self.diarizer = MultiSpeakerDiarizationService(profile_service)

    @staticmethod
    def _update_progress(job_id: str, pct: int, stage: str, status: str = "processing", report: Optional[Dict] = None, error: Optional[str] = None) -> None:
        DUB_JOBS[job_id] = {
            "job_id": job_id,
            "status": status,
            "progress_pct": min(100, max(0, int(pct))),
            "stage": stage,
            "report": report,
            "error": error,
        }

    @staticmethod
    def _run_ffmpeg(cmd: List[str]) -> None:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg command failed: {' '.join(cmd)}\n{proc.stderr[-600:]}")

    def extract_audio(self, video_path: Path, work_dir: Path) -> Path:
        wav_path = work_dir / "extracted_full.wav"
        self._run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                str(wav_path),
            ]
        )
        return wav_path

    def separate_stems(self, full_wav_path: Path, work_dir: Path) -> Tuple[Path, Path, str]:
        vocals_out = work_dir / "vocals_stem.wav"
        bg_out = work_dir / "background_stem.wav"

        if shutil.which("demucs") is not None:
            try:
                demucs_dir = work_dir / "demucs_out"
                proc = subprocess.run(
                    [
                        "demucs", "--two-stems=vocals", "-n", "htdemucs",
                        "-o", str(demucs_dir), str(full_wav_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if proc.returncode == 0:
                    stem_folder = demucs_dir / "htdemucs" / full_wav_path.stem
                    v_file = stem_folder / "vocals.wav"
                    nv_file = stem_folder / "no_vocals.wav"
                    if v_file.exists() and nv_file.exists():
                        shutil.copy(v_file, vocals_out)
                        shutil.copy(nv_file, bg_out)
                        return vocals_out, bg_out, "demucs_htdemucs"
            except Exception as exc:
                logger.warning(f"Demucs failed ({exc}); falling back to Mid-Side isolation.")

        audio, sr = sf.read(str(full_wav_path), dtype="float32")
        if audio.ndim == 2 and audio.shape[1] >= 2:
            mid = 0.5 * (audio[:, 0] + audio[:, 1])
            side = 0.5 * (audio[:, 0] - audio[:, 1])
            vocals_mono = mid
            bg_mono = side * 0.85
        else:
            mono = audio[:, 0] if audio.ndim == 2 else audio
            vocals_mono = mono
            bg_mono = np.zeros_like(mono)

        sf.write(str(vocals_out), vocals_mono, sr)
        sf.write(str(bg_out), bg_mono, sr)
        return vocals_out, bg_out, "mid_side_isolation"

    def _time_stretch_to_duration(
        self, audio: np.ndarray, sr: int, target_duration_sec: float, work_dir: Path, idx: int
    ) -> np.ndarray:
        current_dur = len(audio) / float(sr)
        if current_dur <= 0.15 or target_duration_sec <= 0.15:
            return audio

        raw_factor = current_dur / target_duration_sec
        factor = float(np.clip(raw_factor, 0.80, 1.48))
        if abs(factor - 1.0) < 0.04:
            return audio

        in_wav = work_dir / f"seg_{idx}_raw.wav"
        out_wav = work_dir / f"seg_{idx}_sync.wav"
        sf.write(str(in_wav), audio, sr)

        self._run_ffmpeg(
            [
                "ffmpeg", "-y", "-i", str(in_wav),
                "-filter:a", f"atempo={factor:.4f}",
                "-ar", str(sr), "-ac", "1",
                str(out_wav),
            ]
        )
        synced, _ = sf.read(str(out_wav), dtype="float32")
        return synced

    def dub_video(
        self,
        input_media_path: Path,
        target_lang: str,
        source_lang: Optional[str] = None,
        speaker_profile_map: Optional[Dict[str, str]] = None,
        output_filename: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict:
        t_start = time.perf_counter()
        speaker_profile_map = speaker_profile_map or {}
        job_id = job_id or f"dub_{int(time.time())}"
        work_dir = settings.OUTPUTS_DIR / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._update_progress(job_id, 5, "Extracting audio track from video...")
            is_video = input_media_path.suffix.lower() in (".mp4", ".mkv", ".mov", ".avi", ".webm")

            full_wav = self.extract_audio(input_media_path, work_dir)
            total_duration_sec = sf.info(str(full_wav)).duration

            self._update_progress(job_id, 18, "Separating actor vocals from background music & SFX...")
            vocals_wav, bg_wav, sep_method = self.separate_stems(full_wav, work_dir)
            vocal_samples, vocal_sr = sf.read(str(vocals_wav), dtype="float32")
            if vocal_samples.ndim == 2:
                vocal_samples = np.mean(vocal_samples, axis=1)

            self._update_progress(job_id, 30, "Detecting speakers (man/woman/boy/girl) & dialogue timestamps...")
            segments = self.diarizer.diarize(vocal_samples, sample_rate=vocal_sr)

            # Aggregate up to 10s of clean vocal audio per unique actor so every person gets their own rich voiceprint
            speaker_chunks: Dict[str, List[np.ndarray]] = {}
            speaker_gender_map: Dict[str, str] = {}
            speaker_pitch_map: Dict[str, List[float]] = {}
            for seg in segments:
                lbl = seg.speaker_label
                speaker_gender_map.setdefault(lbl, seg.estimated_gender)
                speaker_chunks.setdefault(lbl, []).append(seg.audio_16k)
                speaker_pitch_map.setdefault(lbl, []).append(seg.estimated_pitch_hz)

            speaker_ref_audio: Dict[str, np.ndarray] = {}
            for lbl, chunks in speaker_chunks.items():
                combined = np.concatenate(chunks, axis=0)
                speaker_ref_audio[lbl] = combined[: int(10.0 * 16000)]

            mix_sr = 24000
            dubbed_dialogue_track = np.zeros(int(total_duration_sec * mix_sr) + mix_sr, dtype=np.float32)
            speech_mask = np.zeros_like(dubbed_dialogue_track)

            dubbed_lines: List[DubbedDialogueLine] = []
            sync_errors_ms: List[float] = []
            self.translator.clear_context()

            total_segs = max(len(segments), 1)
            for idx, seg in enumerate(segments):
                pct = 32 + int(((idx + 1) / total_segs) * 56)
                self._update_progress(
                    job_id,
                    pct,
                    f"Cloning voice & dubbing {seg.speaker_label} (line {idx + 1} of {len(segments)})...",
                )

                asr_res = self.asr.transcribe(seg.audio_16k, source_language=source_lang)
                if not asr_res.text:
                    continue

                resolved_src = (
                    asr_res.language
                    if asr_res.language in settings.SUPPORTED_LANGUAGES
                    else (source_lang or "en")
                )

                emo_res = self.emotion_detector.detect_emotion(
                    seg.audio_16k, sample_rate=16000, transcript_hint=asr_res.text
                )

                tr_res = self.translator.translate(
                    asr_res.text,
                    source_lang=resolved_src,
                    target_lang=target_lang,
                    use_context=False,
                    num_beams=3,
                )

                # Use explicitly mapped profile if provided; otherwise clone the EXACT actor's voice from the video!
                explicit_pid = speaker_profile_map.get(seg.speaker_label)
                voice_prof = get_voice_profile(explicit_pid) if explicit_pid else None
                actor_clip = None if voice_prof is not None else speaker_ref_audio.get(seg.speaker_label)

                tts_res = self.tts.synthesize(
                    tr_res.translated_text,
                    language=target_lang,
                    emotion=emo_res.tts_delivery_emotion,
                    gender=speaker_gender_map[seg.speaker_label],
                    voice_profile=voice_prof,
                    reference_audio=actor_clip,
                    reference_sr=16000,
                    reference_cache_key=f"{job_id}_{seg.speaker_label}",
                )

                synced_audio = self._time_stretch_to_duration(
                    tts_res.audio,
                    tts_res.sample_rate,
                    target_duration_sec=seg.duration_sec,
                    work_dir=work_dir,
                    idx=seg.segment_id,
                )
                if tts_res.sample_rate != mix_sr:
                    synced_audio = librosa.resample(
                        synced_audio, orig_sr=tts_res.sample_rate, target_sr=mix_sr
                    )

                dub_dur = len(synced_audio) / float(mix_sr)
                sync_err_ms = round(abs(dub_dur - seg.duration_sec) * 1000.0, 1)
                sync_errors_ms.append(sync_err_ms)

                start_idx = int(seg.start_sec * mix_sr)
                end_idx = min(start_idx + len(synced_audio), len(dubbed_dialogue_track))
                copy_len = end_idx - start_idx
                if copy_len > 0:
                    dubbed_dialogue_track[start_idx:end_idx] += synced_audio[:copy_len]
                    speech_mask[start_idx:end_idx] = 1.0

                dubbed_lines.append(
                    DubbedDialogueLine(
                        segment_id=seg.segment_id,
                        speaker_label=seg.speaker_label,
                        assigned_voice_profile=explicit_pid or f"actor_cloned_{seg.speaker_label}",
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        original_duration_sec=seg.duration_sec,
                        dubbed_duration_sec=round(dub_dur, 3),
                        sync_error_ms=sync_err_ms,
                        source_lang=resolved_src,
                        source_text=asr_res.text,
                        translated_text=tr_res.translated_text,
                        emotion=emo_res.primary_emotion,
                        emotion_confidence=emo_res.confidence,
                        speaker_similarity=tts_res.speaker_similarity,
                    )
                )

            self._update_progress(job_id, 92, "Mixing cloned actor voices with background music & rendering MP4...")
            bg_samples, bg_sr = sf.read(str(bg_wav), dtype="float32")
            if bg_samples.ndim == 2:
                bg_samples = np.mean(bg_samples, axis=1)
            if bg_sr != mix_sr:
                bg_samples = librosa.resample(bg_samples, orig_sr=bg_sr, target_sr=mix_sr)

            min_len = min(len(dubbed_dialogue_track), len(bg_samples))
            duck_envelope = np.where(speech_mask[:min_len] > 0.5, 0.45, 0.90)
            final_mix = dubbed_dialogue_track[:min_len] + (bg_samples[:min_len] * duck_envelope)
            peak = np.max(np.abs(final_mix))
            if peak > 1e-6:
                final_mix = (final_mix / peak * 0.92).astype(np.float32)

            final_audio_path = work_dir / "dubbed_master_audio.wav"
            sf.write(str(final_audio_path), final_mix, mix_sr)

            out_name = output_filename or f"{input_media_path.stem}_dubbed_{target_lang}.mp4"
            final_output_path = settings.OUTPUTS_DIR / out_name

            if is_video:
                self._run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-i", str(input_media_path),
                        "-i", str(final_audio_path),
                        "-c:v", "copy",
                        "-map", "0:v:0",
                        "-map", "1:a:0",
                        "-shortest",
                        str(final_output_path),
                    ]
                )
            else:
                final_output_path = settings.OUTPUTS_DIR / f"{input_media_path.stem}_dubbed_{target_lang}.wav"
                shutil.copy(final_audio_path, final_output_path)

            elapsed_sec = round(time.perf_counter() - t_start, 2)
            avg_sync_err = round(float(np.mean(sync_errors_ms)), 1) if sync_errors_ms else 0.0

            report = {
                "job_id": job_id,
                "input_file": str(input_media_path),
                "output_file": str(final_output_path),
                "download_url": f"/api/outputs/{final_output_path.name}",
                "target_language": target_lang,
                "separation_method": sep_method,
                "total_speakers_detected": len(speaker_gender_map),
                "cast_summary": [
                    {
                        "speaker_label": lbl,
                        "register": speaker_gender_map[lbl],
                        "avg_pitch_hz": round(float(np.mean(speaker_pitch_map[lbl])), 1),
                        "lines_count": len(speaker_chunks[lbl]),
                        "voice_source": speaker_profile_map.get(lbl) or f"Auto-Cloned ({lbl})",
                    }
                    for lbl in speaker_gender_map
                ],
                "dialogue_lines_count": len(dubbed_lines),
                "avg_av_sync_error_ms": avg_sync_err,
                "processing_time_sec": elapsed_sec,
                "dialogues": [asdict(line) for line in dubbed_lines],
            }

            report_path = work_dir / "dubbing_report.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
            self._update_progress(job_id, 100, "Dubbing complete!", status="completed", report=report)
            return report

        except Exception as exc:
            logger.exception("Video dubbing job failed")
            self._update_progress(job_id, 0, f"Error: {exc}", status="failed", error=str(exc))
            raise
