"""
Preprocessing/summarizer.py  (Stage 3: Article Summarization)
=============================================================
Generates a concise summary (at most 5 sentences) for every article using
ONLY the open-weights model ``sshleifer/distilbart-cnn-12-6``
(DistilBART-CNN 12-6) run locally -- no LLM API is used for summarization.

Inference engine: the same DistilBART weights are converted once to
CTranslate2 int8 (cached outside the project tree) which is several
times faster than plain PyTorch on CPU; if CTranslate2 is unavailable
the code transparently falls back to PyTorch greedy decoding with the
identical model and settings. Input articles in this dataset are short
(about 200 characters of content), so generation is capped at 24 tokens
and inputs are truncated to 256 tokens; batches are length-sorted for
efficiency. Summaries are post-processed to contain at most 5 complete
sentences.
"""

import re
from pathlib import Path

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SPACE_PUNCT = re.compile(r"\s+([,.!?;:])")


def build_input(title: str, content: str, description: str = "") -> str:
    """Primary summarization input: headline followed by article content."""
    body = (content or "").strip() or (description or "").strip()
    head = (title or "").strip()
    return f"{head}. {body}".strip() if head and body else (head or body)


def _clean_detokenized(text: str) -> str:
    text = text.replace("Ġ", " ").replace("Â", "")
    text = _SPACE_PUNCT.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_summary(text: str, max_sentences: int = 5) -> str:
    """Enforce the <=5-sentence rule and drop incomplete trailing fragments."""
    text = _clean_detokenized(str(text or ""))
    if not text:
        return ""
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p.strip()]
    complete = [p for p in parts if p[-1:] in ".!?"]
    if complete:
        kept = complete[:max_sentences]
    else:
        kept = [text.rsplit(" ", 1)[0].strip().rstrip(",;:") + "."]
    out = " ".join(kept).strip()
    sentences = [p for p in _SENT_SPLIT.split(out) if p.strip()]
    if len(sentences) > max_sentences:
        out = " ".join(sentences[:max_sentences])
    return out


def count_sentences(text: str) -> int:
    if not text:
        return 0
    return len([p for p in _SENT_SPLIT.split(str(text).strip()) if p.strip()])


class DistilBartSummarizer:
    """Batched DistilBART-CNN-12-6 summarizer (CTranslate2 int8, PyTorch fallback)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model_name = cfg["model"]
        self.max_sentences = int(cfg.get("max_sentences", 5))
        self.engine_used = None
        self._init_tokenizer()
        self._init_engine()

    def _init_tokenizer(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def _init_engine(self):
        try:
            import ctranslate2
            from ctranslate2.converters import TransformersConverter

            cache_dir = Path(self.cfg["ct2_cache_dir"]).expanduser()
            if not (cache_dir / "model.bin").exists():
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                TransformersConverter(self.model_name).convert(
                    str(cache_dir), quantization="int8", force=False
                )
            self.translator = ctranslate2.Translator(
                str(cache_dir),
                device="cpu",
                compute_type="int8",
                inter_threads=int(self.cfg.get("inter_threads", 2)),
                intra_threads=int(self.cfg.get("intra_threads", 4)),
            )
            self.engine_used = "ctranslate2-int8 (sshleifer/distilbart-cnn-12-6 weights)"
        except Exception as exc:  # pragma: no cover - environment dependent fallback
            print(f"[summarizer] CTranslate2 unavailable ({exc}); falling back to PyTorch.")
            import torch
            from transformers import AutoModelForSeq2SeqLM

            torch.set_num_threads(max(1, __import__("os").cpu_count() or 4))
            self._torch_model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self._torch_model.eval()
            self._torch = torch
            self.engine_used = "pytorch-fp32 (sshleifer/distilbart-cnn-12-6 weights)"

    def summarize_batch(self, texts: list) -> list:
        if not texts:
            return []
        if hasattr(self, "translator"):
            encoded = [
                self.tokenizer.convert_ids_to_tokens(
                    self.tokenizer.encode(t, add_special_tokens=True,
                                          truncation=True, max_length=int(self.cfg.get("max_input_tokens", 256)))
                )
                for t in texts
            ]
            results = self.translator.translate_batch(
                encoded,
                max_decoding_length=int(self.cfg.get("max_new_tokens", 24)),
                beam_size=int(self.cfg.get("beam_size", 1)),
                no_repeat_ngram_size=int(self.cfg.get("no_repeat_ngram_size", 3)),
            )
            raw = [self.tokenizer.convert_tokens_to_string(r.hypotheses[0]) for r in results]
        else:
            enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                 max_length=int(self.cfg.get("max_input_tokens", 256)))
            with self._torch.inference_mode():
                out = self._torch_model.generate(
                    **enc,
                    max_new_tokens=int(self.cfg.get("max_new_tokens", 24)),
                    num_beams=int(self.cfg.get("beam_size", 1)),
                    no_repeat_ngram_size=int(self.cfg.get("no_repeat_ngram_size", 3)),
                )
            raw = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return [clean_summary(t, self.max_sentences) for t in raw]

    def summarize(self, texts: list, batch_size: int = 64) -> list:
        out = []
        for i in range(0, len(texts), batch_size):
            out.extend(self.summarize_batch(texts[i:i + batch_size]))
        return out
