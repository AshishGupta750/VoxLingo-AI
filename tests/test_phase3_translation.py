import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sacrebleu
from backend.services.translation import MultilingualTranslationService
from backend.services.audio_capture import MicrophoneCaptureService
from backend.services.audio_processing import SpeechSegmenter
from backend.services.speech_recognition import SpeechRecognitionService


def run_translation_benchmark(translator: MultilingualTranslationService):
    print("\n=== 1. MULTILINGUAL TRANSLATION & CHRF++ BENCHMARK ===")
    test_cases = [
        ("en", "hi", "Hello, how are you? I am really happy to meet you today!", "नमस्ते, आप कैसे हैं? मैं आज आपसे मिलकर बहुत खुश हूँ!"),
        ("en", "pa", "Where is the nearest train station in Chandigarh?", "ਚੰਡੀਗੜ੍ਹ ਵਿੱਚ ਸਭ ਤੋਂ ਨੇੜਲਾ ਰੇਲਵੇ ਸਟੇਸ਼ਨ ਕਿੱਥੇ ਹੈ?"),
        ("hi", "en", "क्या आप मेरी मदद कर सकते हैं? मुझे समय पर पहुँचना है।", "Can you help me? I need to arrive on time."),
        ("en", "es", "This real-time AI translator runs locally on my laptop.", "Este traductor de IA en tiempo real se ejecuta localmente en mi portátil."),
        ("en", "ja", "Thank you very much for your help today.", "今日は手伝ってくれて本当にありがとうございます。"),
    ]

    for src, tgt, text, ref in test_cases:
        translator.clear_context()
        res = translator.translate(text, source_lang=src, target_lang=tgt, use_context=False)
        chrf = sacrebleu.sentence_chrf(res.translated_text, [ref]).score
        print(
            f"[{src.upper()} -> {tgt.upper()}] ({res.inference_time_ms} ms | chrF++={chrf:.1f})\n"
            f"  Source     : {text}\n"
            f"  Translated : {res.translated_text}\n"
            f"  Reference  : {ref}\n"
        )


def run_live_speech_translation(
    translator: MultilingualTranslationService,
    target_lang: str = "hi",
    duration_seconds: int = 20,
):
    print(f"\n=== 2. LIVE SPEECH-TO-TRANSLATION TEST (Target: {target_lang.upper()}) ===")
    mic = MicrophoneCaptureService()
    segmenter = SpeechSegmenter(mode="low_latency", enable_noise_reduction=True)
    asr = SpeechRecognitionService(mode="low_latency")

    print(f"Speak in English (or any language) for {duration_seconds}s to translate into '{target_lang}'...\n")
    mic.start()
    start_t = time.time()

    try:
        while time.time() - start_t < duration_seconds:
            frame = mic.read_frame(timeout=0.2)
            if frame is None:
                continue
            utterance, _ = segmenter.process_frame(frame)
            if utterance is not None:
                asr_res = asr.transcribe(utterance, source_language=None)
                if not asr_res.text:
                    continue
                src_lang = asr_res.language if asr_res.language in ["en", "hi", "pa", "es", "fr", "de", "ja", "zh", "ar"] else "en"
                tr_res = translator.translate(asr_res.text, source_lang=src_lang, target_lang=target_lang)
                total_ms = asr_res.inference_time_ms + tr_res.inference_time_ms
                print(
                    f"[{asr_res.language_name} -> {target_lang.upper()} | ASR={asr_res.inference_time_ms}ms + NMT={tr_res.inference_time_ms}ms = {total_ms:.1f}ms]\n"
                    f"  Original   : {asr_res.text}\n"
                    f"  Translated : {tr_res.translated_text}\n"
                )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        mic.stop()


if __name__ == "__main__":
    translator_service = MultilingualTranslationService()
    run_translation_benchmark(translator_service)
    run_live_speech_translation(translator_service, target_lang="hi", duration_seconds=20)
