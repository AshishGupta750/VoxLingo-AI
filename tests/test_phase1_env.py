import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import sounddevice as sd
import faster_whisper
import transformers
import librosa
import speechbrain
from backend.config import settings


def run_diagnostics():
    print("=== VOXLINGO AI PHASE 1 ENVIRONMENT CHECK ===")
    print(f"Python Version      : {sys.version.split()[0]}")
    print(f"PyTorch Version     : {torch.__version__}")
    print(f"MPS GPU Available   : {torch.backends.mps.is_available()}")
    print(f"Selected Device     : {settings.DEVICE}")
    print(f"Faster-Whisper      : {faster_whisper.__version__}")
    print(f"Transformers        : {transformers.__version__}")
    print(f"Librosa             : {librosa.__version__}")
    print(f"SpeechBrain         : {speechbrain.__version__}")
    print(f"Supported Languages : {list(settings.SUPPORTED_LANGUAGES.keys())}")

    print("\n=== AUDIO INPUT/OUTPUT DEVICES ===")
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        if in_ch > 0 or out_ch > 0:
            print(f"[{idx}] {dev['name']} (In: {in_ch}, Out: {out_ch})")

    print("\nSUCCESS: Phase 1 Environment is ready!")


if __name__ == "__main__":
    run_diagnostics()
