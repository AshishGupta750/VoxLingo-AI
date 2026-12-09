import asyncio
from dataclasses import dataclass
import io
import os
from pathlib import Path
import tempfile
import time
from typing import Dict, Optional, Tuple
import librosa
import numpy as np
try:
    import sounddevice as sd
except Exception:
    sd = None
import soundfile as sf
import torch
from pydub import AudioSegment
from transformers import VitsModel, AutoTokenizer
import edge_tts
from loguru import logger
from backend.config import settings
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_cloning import CrossLingualVoiceCloner

os.environ.setdefault("COQUI_TOS_AGREED", "1")


@dataclass
class SpeechSynthesisResult:
    audio: np.ndarray
    sample_rate: int
    language: str
    engine_used: str
    voice_id: str
    duration_sec: float
    inference_time_ms: float
    speaker_similarity: Optional[float] = None
    output_path: Optional[str] = None


class VoiceGenerationService:
    """
    Production Multilingual TTS & Cross-Lingual Voice Cloning Engine:
    - Uses Coqui XTTS-v2 (with PyTorch 2.6+ safe loader) for true zero-shot voice cloning
      across English, Hindi, Spanish, French, German, Japanese, Chinese, and Arabic.
    - Uses native Punjabi neural synthesis (Edge-TTS Punjabi + Meta MMS-TTS Punjabi)
      with speaker F0 & spectral envelope matching so Punjabi works reliably too.
    """

    XTTS_LANG_MAP: Dict[str, str] = {
        "en": "en",
        "hi": "hi",
        "es": "es",
        "fr": "fr",
        "de": "de",
        "ja": "ja",
        "zh": "zh-cn",
        "ar": "ar",
    }

    MMS_MODEL_MAP: Dict[str, str] = {
        "en": "facebook/mms-tts-eng",
        "hi": "facebook/mms-tts-hin",
        "pa": "facebook/mms-tts-pan",
        "es": "facebook/mms-tts-spa",
        "fr": "facebook/mms-tts-fra",
        "de": "facebook/mms-tts-deu",
        "ar": "facebook/mms-tts-ara",
    }

    EDGE_VOICE_MAP: Dict[str, Dict[str, str]] = {
        "en": {"female": "en-US-AvaNeural", "male": "en-US-AndrewNeural"},
        "hi": {"female": "hi-IN-SwaraNeural", "male": "hi-IN-MadhurNeural"},
        "pa": {"female": "pa-IN-GurpreetNeural", "male": "pa-IN-OjasNeural"},
        "es": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural"},
        "fr": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural"},
        "de": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural"},
        "ja": {"female": "ja-JP-NanamiNeural", "male": "ja-JP-KeitaNeural"},
        "zh": {"female": "zh-CN-XiaoxiaoNeural", "male": "zh-CN-YunxiNeural"},
        "ar": {"female": "ar-SA-ZariyahNeural", "male": "ar-SA-HamedNeural"},
    }

    EMOTION_PROSODY: Dict[str, Tuple[int, int]] = {
        "happy": (5, 2),
        "excited": (8, 3),
        "sad": (-8, -3),
        "angry": (5, 1),
        "fearful": (6, 2),
        "surprised": (5, 3),
        "calm": (-5, -1),
        "neutral": (0, 0),
        "frustrated": (4, 1),
        "disappointed": (-6, -2),
        "sarcastic": (-3, -2),
        "crying": (-10, -3),
    }

    EMOTION_SPEED_FACTOR: Dict[str, float] = {
        "happy": 1.03,
        "excited": 1.07,
        "sad": 0.92,
        "angry": 1.04,
        "fearful": 1.05,
        "surprised": 1.03,
        "calm": 0.94,
        "neutral": 1.00,
    }

    def __init__(self, preferred_engine: str = "auto", default_gender: str = "male"):
        self.preferred_engine = preferred_engine
        self.default_gender = default_gender
        self._xtts_model = None
        self._xtts_failed = False
        self._cached_mms_lang: Optional[str] = None
        self._cached_mms_model: Optional[VitsModel] = None
        self._cached_mms_tokenizer = None
        self.profile_service = VoiceProfileService()
        self.voice_cloner = CrossLingualVoiceCloner(self.profile_service)

    def _get_xtts(self):
        if self._xtts_failed:
            return None
        if self._xtts_model is None:
            orig_torch_load = torch.load
            try:
                from TTS.api import TTS

                # PyTorch 2.6+ defaults to weights_only=True which blocks XTTS checkpoint config classes
                def _compat_torch_load(*args, **kwargs):
                    kwargs.setdefault("weights_only", False)
                    return orig_torch_load(*args, **kwargs)

                torch.load = _compat_torch_load
                logger.info("Loading Coqui XTTS-v2 cross-lingual voice cloning model (PyTorch 2.6+ compat)...")
                self._xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
                # Transformers 4.46+ / 5.x compatibility shim for XTTS GPT2InferenceModel
                try:
                    from TTS.tts.layers.xtts.gpt_inference import GPT2InferenceModel
                    from transformers.cache_utils import DynamicCache

                    if not getattr(GPT2InferenceModel, "_voxlingo_patched", False):
                        _orig_prep = GPT2InferenceModel.prepare_inputs_for_generation
                        _orig_fwd = GPT2InferenceModel.forward

                        def _safe_prep(self_gpt, input_ids, past_key_values=None, **kwargs):
                            cache_obj = kwargs.get("cache")
                            if past_key_values is None:
                                past_key_values = cache_obj if cache_obj is not None else DynamicCache()
                            elif not hasattr(past_key_values, "get_seq_length"):
                                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                            kwargs.pop("cache", None)
                            kwargs.pop("attention_mask", None)
                            out = _orig_prep(self_gpt, input_ids, past_key_values=past_key_values, **kwargs)
                            if isinstance(out, dict):
                                out.pop("attention_mask", None)
                            return out

                        def _safe_fwd(self_gpt, *args, **kwargs):
                            kwargs.pop("attention_mask", None)
                            pkv = kwargs.get("past_key_values")
                            if pkv is None:
                                kwargs["past_key_values"] = kwargs.get("cache") or DynamicCache()
                            elif not hasattr(pkv, "get_seq_length"):
                                kwargs["past_key_values"] = DynamicCache.from_legacy_cache(pkv)
                            return _orig_fwd(self_gpt, *args, **kwargs)

                        GPT2InferenceModel.prepare_inputs_for_generation = _safe_prep
                        GPT2InferenceModel.forward = _safe_fwd
                        GPT2InferenceModel._validate_model_kwargs = lambda self_gpt, model_kwargs: None
                        GPT2InferenceModel._voxlingo_patched = True
                except Exception as shim_exc:
                    logger.debug(f"XTTS GPT2 cache shim note: {shim_exc}")
                logger.info("Coqui XTTS-v2 loaded successfully!")
            except Exception as exc:
                logger.error(f"XTTS-v2 failed to load: {exc}")
                self._xtts_failed = True
                return None
            finally:
                torch.load = orig_torch_load
        return self._xtts_model

    @staticmethod
    def _prepare_ref_wav_file(
        voice_profile: Optional[Dict] = None,
        reference_audio: Optional[np.ndarray] = None,
        reference_sr: int = 16000,
    ) -> Optional[Tuple[Path, bool]]:
        if voice_profile and voice_profile.get("reference_audio_path"):
            p = Path(voice_profile["reference_audio_path"])
            if p.exists():
                return p, False

        if reference_audio is not None and reference_audio.size >= int(0.8 * reference_sr):
            wav = (
                librosa.resample(reference_audio, orig_sr=reference_sr, target_sr=22050)
                if reference_sr != 22050
                else reference_audio.astype(np.float32)
            )
            trimmed, _ = librosa.effects.trim(wav, top_db=25)
            clean = trimmed if trimmed.size >= int(0.8 * 22050) else wav
            clean = clean[: int(10.0 * 22050)]
            peak = np.max(np.abs(clean))
            if peak > 1e-6:
                clean = (clean / peak * 0.90).astype(np.float32)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(tmp.name, clean, 22050)
            tmp.close()
            return Path(tmp.name), True

        return None

    def _synthesize_xtts(
        self,
        text: str,
        language: str,
        ref_wav_path: Path,
        emotion: str,
    ) -> Tuple[np.ndarray, int]:
        xtts = self._get_xtts()
        if xtts is None:
            raise RuntimeError("XTTS-v2 unavailable")

        xtts_lang = self.XTTS_LANG_MAP[language]
        speed = self.EMOTION_SPEED_FACTOR.get(emotion.lower(), 1.0)

        wav_list = xtts.tts(
            text=text,
            speaker_wav=str(ref_wav_path),
            language=xtts_lang,
            speed=speed,
            split_sentences=True,
        )
        wav = np.asarray(wav_list, dtype=np.float32)
        peak = np.max(np.abs(wav))
        if peak > 1e-6:
            wav = (wav / peak * 0.92).astype(np.float32)
        return wav, 24000

    @torch.inference_mode()
    def synthesize_offline_mms(
        self, text: str, language: str, save_path: Optional[Path] = None
    ) -> SpeechSynthesisResult:
        t0 = time.perf_counter()
        if language not in self.MMS_MODEL_MAP:
            raise ValueError(f"Offline MMS-TTS does not cover '{language}'.")
        if self._cached_mms_lang != language or self._cached_mms_model is None:
            model_id = self.MMS_MODEL_MAP[language]
            logger.info(f"Loading Meta MMS-TTS model '{model_id}'...")
            self._cached_mms_tokenizer = AutoTokenizer.from_pretrained(
                model_id, cache_dir=str(settings.MODELS_CACHE_DIR)
            )
            self._cached_mms_model = VitsModel.from_pretrained(
                model_id, cache_dir=str(settings.MODELS_CACHE_DIR)
            )
            self._cached_mms_model.eval()
            self._cached_mms_lang = language

        inputs = self._cached_mms_tokenizer(text, return_tensors="pt")
        waveform = self._cached_mms_model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        sr = int(self._cached_mms_model.config.sampling_rate)
        peak = np.max(np.abs(waveform))
        if peak > 1e-6:
            waveform = (waveform / peak) * 0.90

        inference_ms = (time.perf_counter() - t0) * 1000.0
        out_str = None
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(save_path), waveform, sr)
            out_str = str(save_path)

        return SpeechSynthesisResult(
            audio=waveform,
            sample_rate=sr,
            language=language,
            engine_used="offline_mms",
            voice_id=self.MMS_MODEL_MAP[language],
            duration_sec=round(len(waveform) / float(sr), 2),
            inference_time_ms=round(inference_ms, 1),
            output_path=out_str,
        )

    async def _synthesize_edge_async(
        self, text: str, language: str, gender: str, rate_pct: int, pitch_hz: int
    ) -> Tuple[np.ndarray, int, str]:
        voices = self.EDGE_VOICE_MAP.get(language, self.EDGE_VOICE_MAP["en"])
        voice_name = voices.get(gender, voices["male"])
        communicate = edge_tts.Communicate(
            text=text, voice=voice_name, rate=f"{rate_pct:+d}%", pitch=f"{pitch_hz:+d}Hz"
        )
        mp3_buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buffer.write(chunk["data"])
        mp3_buffer.seek(0)
        audio_seg = AudioSegment.from_file(mp3_buffer, format="mp3").set_channels(1)
        sr = audio_seg.frame_rate
        samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32) / 32768.0
        return samples, sr, voice_name

    def synthesize(
        self,
        text: str,
        language: str,
        emotion: str = "neutral",
        gender: Optional[str] = None,
        engine: Optional[str] = None,
        voice_profile: Optional[Dict] = None,
        reference_audio: Optional[np.ndarray] = None,
        reference_sr: int = 16000,
        reference_cache_key: Optional[str] = None,
        save_path: Optional[Path] = None,
    ) -> SpeechSynthesisResult:
        cleaned = text.strip()
        if not cleaned:
            return SpeechSynthesisResult(np.zeros(1, dtype=np.float32), 24000, language, "none", "none", 0.0, 0.0)

        t_start = time.perf_counter()
        ref_info = self._prepare_ref_wav_file(voice_profile, reference_audio, reference_sr)
        samples: Optional[np.ndarray] = None
        sr = 24000
        engine_used = "neural_edge"
        voice_id = "default"

        # 1. True Neural Cross-Lingual Voice Cloning via XTTS-v2 (supports en, hi, es, fr, de, ja, zh, ar)
        if ref_info is not None and language in self.XTTS_LANG_MAP and (engine or self.preferred_engine) != "offline_mms":
            ref_path, is_temp = ref_info
            try:
                samples, sr = self._synthesize_xtts(cleaned, language, ref_path, emotion)
                engine_used = "xtts_v2_cloned"
                voice_id = (
                    f"{voice_profile['profile_id']} ({voice_profile['speaker_name']})"
                    if voice_profile
                    else (reference_cache_key or "zero_shot_actor_clone")
                )
            except Exception as exc:
                logger.warning(f"XTTS-v2 fallback to prosody-matched synthesis: {exc}")
            finally:
                if is_temp and ref_path.exists():
                    ref_path.unlink(missing_ok=True)
        elif ref_info is not None:
            ref_path, is_temp = ref_info
            if is_temp and ref_path.exists():
                ref_path.unlink(missing_ok=True)

        # 2. Punjabi ('pa') & Unreferenced Prosody-Matched Synthesis (Edge-TTS + Meta MMS-TTS fallback)
        if samples is None:
            speaker_pitch_hz = 0
            if voice_profile is not None:
                selected_gender = voice_profile.get("gender", gender or self.default_gender)
                pitch_str, _, _ = self.voice_cloner.compute_prosody_offsets(voice_profile=voice_profile)
                speaker_pitch_hz = int(pitch_str.replace("Hz", ""))
            elif reference_audio is not None and reference_audio.size >= int(0.35 * reference_sr):
                _, detected_reg, _ = self.voice_cloner.analyze_speaker_acoustics(reference_audio, reference_sr)
                selected_gender = gender or detected_reg
                pitch_str, _, _ = self.voice_cloner.compute_prosody_offsets(
                    reference_audio=reference_audio, reference_sr=reference_sr
                )
                speaker_pitch_hz = int(pitch_str.replace("Hz", ""))
            else:
                selected_gender = gender or self.default_gender

            emo_rate, emo_pitch = self.EMOTION_PROSODY.get(emotion.lower(), (0, 0))
            final_pitch_hz = int(np.clip(speaker_pitch_hz + emo_pitch, -20, 20))
            final_rate_pct = int(np.clip(emo_rate, -15, 18))

            if (engine or self.preferred_engine) != "offline_mms":
                try:
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = None

                    if loop and loop.is_running():
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                            samples, sr, voice_id = pool.submit(
                                asyncio.run,
                                self._synthesize_edge_async(
                                    cleaned, language, selected_gender, final_rate_pct, final_pitch_hz
                                ),
                            ).result(timeout=12)
                    else:
                        samples, sr, voice_id = asyncio.run(
                            self._synthesize_edge_async(
                                cleaned, language, selected_gender, final_rate_pct, final_pitch_hz
                            )
                        )
                    engine_used = f"neural_prosody_matched ({language})"
                except Exception as exc:
                    logger.warning(f"Edge-TTS failed ({exc}); falling back to Meta MMS-TTS.")

            if samples is None:
                mms_res = self.synthesize_offline_mms(cleaned, language)
                samples, sr, voice_id, engine_used = (
                    mms_res.audio,
                    mms_res.sample_rate,
                    mms_res.voice_id,
                    mms_res.engine_used,
                )

        sim = self.voice_cloner.measure_similarity(
            samples, sr, reference_audio=reference_audio, reference_sr=reference_sr, voice_profile=voice_profile
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        out_str = None
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(save_path), samples, sr)
            out_str = str(save_path)

        return SpeechSynthesisResult(
            audio=samples,
            sample_rate=sr,
            language=language,
            engine_used=engine_used,
            voice_id=voice_id,
            duration_sec=round(len(samples) / float(sr), 2),
            inference_time_ms=round(total_ms, 1),
            speaker_similarity=sim,
            output_path=out_str,
        )

    @staticmethod
    def play_audio(audio: np.ndarray, sample_rate: int, blocking: bool = True) -> None:
        if audio.size <= 1:
            return
        sd.stop()
        sd.play(audio, samplerate=sample_rate, blocking=False)
        if blocking:
            max_wait = (len(audio) / float(sample_rate)) + 0.4
            t0 = time.time()
            while time.time() - t0 < max_wait:
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    break
                time.sleep(0.04)
