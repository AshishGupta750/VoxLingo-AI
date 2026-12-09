from collections import deque
from dataclasses import dataclass
import re
import time
from typing import Deque, List, Tuple
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from loguru import logger
from backend.config import settings


@dataclass
class TranslationResult:
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    inference_time_ms: float


class MultilingualTranslationService:
    """
    Context-aware Neural Machine Translation powered by Meta NLLB-200-distilled-600M.
    Splits multi-sentence inputs cleanly to prevent clause omission.
    """

    def __init__(self, model_id: str = settings.TRANSLATION_MODEL_ID):
        self.model_id = model_id
        self.device = settings.DEVICE
        self.dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.context_history: Deque[Tuple[str, str]] = deque(maxlen=2)

        logger.info(f"Loading NLLB-200 translation model '{self.model_id}' on {self.device} ({self.dtype})...")
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            cache_dir=str(settings.MODELS_CACHE_DIR),
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            cache_dir=str(settings.MODELS_CACHE_DIR),
        ).to(self.device)
        self.model.eval()
        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.info(f"NLLB-200 loaded in {elapsed:.1f} ms.")

    def clear_context(self) -> None:
        self.context_history.clear()

    def _get_nllb_code(self, iso_code: str) -> str:
        lang_entry = settings.SUPPORTED_LANGUAGES.get(iso_code)
        if not lang_entry:
            raise ValueError(
                f"Unsupported language '{iso_code}'. Supported: {list(settings.SUPPORTED_LANGUAGES.keys())}"
            )
        return lang_entry["nllb"]

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?।؟。！？])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    @torch.inference_mode()
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        use_context: bool = True,
        num_beams: int = 2,
    ) -> TranslationResult:
        cleaned_text = text.strip()
        if not cleaned_text:
            return TranslationResult("", "", source_lang, target_lang, 0.0)

        if source_lang == target_lang:
            return TranslationResult(cleaned_text, cleaned_text, source_lang, target_lang, 0.0)

        src_nllb = self._get_nllb_code(source_lang)
        tgt_nllb = self._get_nllb_code(target_lang)
        self.tokenizer.src_lang = src_nllb
        forced_bos_id = self.tokenizer.convert_tokens_to_ids(tgt_nllb)

        sentences = self._split_sentences(cleaned_text)
        translated_sentences: List[str] = []

        t0 = time.perf_counter()
        for idx, sentence in enumerate(sentences):
            if idx == 0 and use_context and len(self.context_history) > 0:
                prev_src = self.context_history[-1][0]
                model_input = f"{prev_src}\n{sentence}"
            else:
                model_input = sentence

            inputs = self.tokenizer(
                model_input,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self.device)

            generated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=160,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
            )

            decoded = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
            if "\n" in decoded:
                decoded = decoded.split("\n")[-1].strip()
            translated_sentences.append(decoded)

        final_translation = " ".join(translated_sentences).strip()
        inference_ms = (time.perf_counter() - t0) * 1000.0
        self.context_history.append((cleaned_text, final_translation))

        return TranslationResult(
            source_text=cleaned_text,
            translated_text=final_translation,
            source_lang=source_lang,
            target_lang=target_lang,
            inference_time_ms=round(inference_ms, 1),
        )
