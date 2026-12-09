from pathlib import Path
from typing import Dict
import torch
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


def detect_compute_device() -> str:
    """Select best available PyTorch compute device for Apple Silicon / CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Settings(BaseSettings):
    APP_NAME: str = "VoxLingo AI"
    APP_VERSION: str = "0.2.0"
    DEBUG: bool = True

    # Paths
    ROOT_DIR: Path = BASE_DIR
    MODELS_CACHE_DIR: Path = BASE_DIR / "models_cache"
    OUTPUTS_DIR: Path = BASE_DIR / "outputs"
    VOICE_PROFILES_DIR: Path = BASE_DIR / "voice_profiles"
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR / 'backend' / 'database' / 'voxlingo.db'}"

    # Hardware & Memory Constraints (Tuned for 8GB Unified Memory M2)
    DEVICE: str = detect_compute_device()
    WHISPER_DEVICE: str = "mps" if torch.backends.mps.is_available() else "cpu"
    WHISPER_COMPUTE_TYPE: str = "float16" if torch.backends.mps.is_available() else "int8"
    WHISPER_MODEL_LOW_LATENCY: str = "small"
    WHISPER_MODEL_HIGH_ACCURACY: str = "medium"

    # Translation Model (Meta NLLB-200 Distilled 600M - ~1.2GB in float16)
    TRANSLATION_MODEL_ID: str = "facebook/nllb-200-distilled-600M"

    # Audio Stream Settings
    SAMPLE_RATE: int = 16000
    CHANNELS: int = 1
    VAD_THRESHOLD: float = 0.5
    SILENCE_DURATION_MS_LOW_LATENCY: int = 600
    SILENCE_DURATION_MS_HIGH_ACCURACY: int = 1150

    # Supported Languages Mapping: ISO-639-1 -> NLLB-200 Flores-200 Code + Whisper Script Prompt
    SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
        "en": {"name": "English", "nllb": "eng_Latn", "prompt": "Hello, how are you today?"},
        "hi": {"name": "Hindi", "nllb": "hin_Deva", "prompt": "नमस्ते, आप कैसे हैं? क्या सब ठीक है?"},
        "pa": {"name": "Punjabi", "nllb": "pan_Guru", "prompt": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ? ਸਭ ਠੀਕ ਹੈ?"},
        "es": {"name": "Spanish", "nllb": "spa_Latn", "prompt": "Hola, ¿cómo estás hoy?"},
        "fr": {"name": "French", "nllb": "fra_Latn", "prompt": "Bonjour, comment allez-vous aujourd'hui ?"},
        "de": {"name": "German", "nllb": "deu_Latn", "prompt": "Hallo, wie geht es Ihnen heute?"},
        "ja": {"name": "Japanese", "nllb": "jpn_Jpan", "prompt": "こんにちは、お元気ですか？"},
        "zh": {"name": "Chinese", "nllb": "zho_Hans", "prompt": "你好，今天怎么样？"},
        "ar": {"name": "Arabic", "nllb": "arb_Arab", "prompt": "مرحباً، كيف حالك اليوم؟"},
    }

    class Config:
        env_file = ".env"


settings = Settings()
settings.MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
settings.VOICE_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
