import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import numpy as np
import soundfile as sf
from backend.config import settings
from backend.services.speech_recognition import SpeechRecognitionService
from backend.services.translation import MultilingualTranslationService
from backend.services.emotion_detection import VoiceEmotionDetectionService
from backend.services.voice_profiles import VoiceProfileService
from backend.services.voice_generation import VoiceGenerationService
from backend.services.video_dubbing import MovieVideoDubbingService


def create_sample_movie_clip(tts: VoiceGenerationService) -> Path:
    """Create a 2-speaker English scene MP4 with soft ambient background music for testing."""
    sample_dir = settings.OUTPUTS_DIR / "phase8_sample_input"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Line 1: Male speaker (excited)
    line1 = tts.synthesize("We finally cracked the algorithm! Everything is working smoothly.", language="en", emotion="excited", gender="male")
    # Line 2: Female speaker (calm/happy)
    line2 = tts.synthesize("That is wonderful news. Let us translate this scene into Hindi right now.", language="en", emotion="happy", gender="female")

    sr = 24000
    w1 = librosa.resample(line1.audio, orig_sr=line1.sample_rate, target_sr=sr)
    w2 = librosa.resample(line2.audio, orig_sr=line2.sample_rate, target_sr=sr)
    pause = np.zeros(int(0.8 * sr), dtype=np.float32)
    dialogue = np.concatenate([np.zeros(int(0.4 * sr), dtype=np.float32), w1, pause, w2, np.zeros(int(0.5 * sr), dtype=np.float32)])

    # Create stereo track: dialogue in center (L+R), soft ambient chord on sides (L-R)
    t = np.arange(len(dialogue)) / float(sr)
    ambient = 0.04 * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    left = dialogue + ambient
    right = dialogue - ambient
    stereo = np.stack([left, right], axis=1)

    wav_path = sample_dir / "scene_en.wav"
    mp4_path = sample_dir / "scene_en.mp4"
    sf.write(str(wav_path), stereo, sr)

    dur = len(dialogue) / float(sr)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=0x1e293b:s=1280x720:d={dur:.2f}:r=24",
            "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(mp4_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return mp4_path


def run_phase8_test():
    print("=== VOXLINGO AI PHASE 8: AI MOVIE & VIDEO DUBBING STUDIO ===")
    asr = SpeechRecognitionService(mode="low_latency")
    translator = MultilingualTranslationService()
    emotion_detector = VoiceEmotionDetectionService()
    profile_svc = VoiceProfileService()
    tts = VoiceGenerationService(preferred_engine="auto", default_gender="male")
    tts.profile_service = profile_svc
    tts.voice_cloner.profile_service = profile_svc

    dubber = MovieVideoDubbingService(
        asr=asr,
        translator=translator,
        emotion_detector=emotion_detector,
        profile_service=profile_svc,
        tts=tts,
    )

    sample_video = create_sample_movie_clip(tts)
    print(f"Created 2-speaker test movie clip: {sample_video}\nRunning Hindi AI dubbing pipeline...")

    report = dubber.dub_video(
        input_media_path=sample_video,
        target_lang="hi",
        source_lang="en",
        speaker_profile_map={"Speaker_01": "spk_ashish_01"},
        output_filename="scene_dubbed_hindi.mp4",
    )

    print(
        f"\n================ MOVIE DUBBING REPORT ================\n"
        f"  Output Video       : {report['output_file']}\n"
        f"  Separation Method  : {report['separation_method']}\n"
        f"  Speakers Detected  : {report['total_speakers_detected']}\n"
        f"  Dialogue Lines     : {report['dialogue_lines_count']}\n"
        f"  Avg A/V Sync Error : {report['avg_av_sync_error_ms']} ms\n"
        f"  Processing Time    : {report['processing_time_sec']} s\n"
    )
    for line in report["dialogues"]:
        print(
            f"  [{line['segment_id']}] {line['speaker_label']} ({line['start_sec']}s -> {line['end_sec']}s | sync_err={line['sync_error_ms']}ms)\n"
            f"      Emotion    : {line['emotion']} (conf={line['emotion_confidence']})\n"
            f"      Original   : {line['source_text']}\n"
            f"      Translated : {line['translated_text']}\n"
        )


if __name__ == "__main__":
    run_phase8_test()
