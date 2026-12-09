from dataclasses import dataclass
from typing import Dict, List, Optional
import librosa
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import torch
from silero_vad import load_silero_vad, get_speech_timestamps
from loguru import logger
from backend.services.voice_profiles import VoiceProfileService


@dataclass
class DialogueSegment:
    segment_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    speaker_label: str
    matched_profile_id: Optional[str]
    estimated_gender: str
    estimated_pitch_hz: float
    audio_16k: np.ndarray


class MultiSpeakerDiarizationService:
    """
    Segments movie dialogue into timestamped utterances using Silero VAD,
    extracts ECAPA-TDNN speaker embeddings, and clusters distinct speakers.
    """

    def __init__(self, profile_service: VoiceProfileService):
        self.profile_service = profile_service
        self.vad_model = load_silero_vad(onnx=False)
        self.vad_model.eval()

    @torch.no_grad()
    def diarize(
        self,
        vocal_audio: np.ndarray,
        sample_rate: int,
        distance_threshold: float = 0.44,
    ) -> List[DialogueSegment]:
        if sample_rate != 16000:
            wav_16k = librosa.resample(vocal_audio, orig_sr=sample_rate, target_sr=16000)
        else:
            wav_16k = vocal_audio.astype(np.float32)

        wav_tensor = torch.from_numpy(wav_16k)
        speech_timestamps = get_speech_timestamps(
            wav_tensor,
            self.vad_model,
            sampling_rate=16000,
            threshold=0.45,
            min_speech_duration_ms=400,
            min_silence_duration_ms=450,
            speech_pad_ms=150,
        )

        if not speech_timestamps:
            logger.warning("No speech segments detected in dialogue track.")
            return []

        raw_segments = []
        embeddings = []

        for idx, ts in enumerate(speech_timestamps):
            start_sample = int(ts["start"])
            end_sample = int(ts["end"])
            seg_wav = wav_16k[start_sample:end_sample]
            if seg_wav.size < int(0.4 * 16000):
                continue

            emb = self.profile_service.extract_embedding(seg_wav, sr=16000)
            f0, _ = self.profile_service.extract_acoustic_biometrics(seg_wav, sr=16000, gender="male")
            est_gender = "female" if f0 > 168.0 else "male"

            raw_segments.append(
                {
                    "segment_id": idx + 1,
                    "start_sec": round(start_sample / 16000.0, 3),
                    "end_sec": round(end_sample / 16000.0, 3),
                    "duration_sec": round((end_sample - start_sample) / 16000.0, 3),
                    "audio_16k": seg_wav,
                    "estimated_gender": est_gender,
                    "estimated_pitch_hz": f0,
                }
            )
            embeddings.append(emb)

        if not raw_segments:
            return []

        # Cluster speaker embeddings if 2 or more dialogue segments exist
        if len(embeddings) == 1:
            cluster_ids = [0]
        else:
            emb_matrix = np.vstack(embeddings)
            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=distance_threshold,
            )
            cluster_ids = clustering.fit_predict(emb_matrix)

        # Map clusters to consistent Speaker_01, Speaker_02... labels
        cluster_to_label: Dict[int, str] = {}
        results: List[DialogueSegment] = []

        for seg_info, cid in zip(raw_segments, cluster_ids):
            cid_int = int(cid)
            if cid_int not in cluster_to_label:
                cluster_to_label[cid_int] = f"Speaker_{len(cluster_to_label) + 1:02d}"

            matched_prof, sim = self.profile_service.identify_speaker(
                seg_info["audio_16k"], sr=16000, threshold=0.52
            )

            results.append(
                DialogueSegment(
                    segment_id=seg_info["segment_id"],
                    start_sec=seg_info["start_sec"],
                    end_sec=seg_info["end_sec"],
                    duration_sec=seg_info["duration_sec"],
                    speaker_label=cluster_to_label[cid_int],
                    matched_profile_id=matched_prof["profile_id"] if matched_prof else None,
                    estimated_gender=seg_info["estimated_gender"],
                    estimated_pitch_hz=seg_info["estimated_pitch_hz"],
                    audio_16k=seg_info["audio_16k"],
                )
            )

        logger.info(
            f"Diarized {len(results)} dialogue segments across {len(cluster_to_label)} unique speakers."
        )
        return results
