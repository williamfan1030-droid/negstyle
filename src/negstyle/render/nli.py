"""Bidirectional entailment between a rendering and the seed's canonical text, with an MNLI-trained model.

Default model: roberta-large-mnli (Williams et al. 2018 MNLI data). Alternative with better robustness:
MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli. Both label sets are handled.
Requires `pip install -r requirements-validate.txt`; the import is lazy so the rest of the package works without it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NLIResult:
    fwd_label: str
    fwd_entail_p: float
    bwd_label: str
    bwd_entail_p: float

    @property
    def mutual(self) -> bool:
        return self.fwd_label == "entailment" and self.bwd_label == "entailment"

    def to_dict(self) -> dict:
        return {"nli_fwd": self.fwd_label, "nli_fwd_p": round(self.fwd_entail_p, 4),
                "nli_bwd": self.bwd_label, "nli_bwd_p": round(self.bwd_entail_p, 4), "nli_mutual": self.mutual}


class NLIScorer:
    def __init__(self, model_name: str = "roberta-large-mnli", device: str | None = None):
        import os

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        # NLI_DEVICE=cpu keeps the small NLI model off a GPU that vLLM has already filled.
        self.device = device or os.environ.get("NLI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self._torch = torch

    def _probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits[0]
        p = self._torch.softmax(logits, dim=-1).tolist()
        return {self.id2label[i]: p[i] for i in range(len(p))}

    def score(self, text: str, canonical: str) -> NLIResult:
        f = self._probs(canonical, text)  # canonical => rendering
        b = self._probs(text, canonical)  # rendering => canonical
        fl = max(f, key=f.get)
        bl = max(b, key=b.get)
        return NLIResult(fl, f.get("entailment", 0.0), bl, b.get("entailment", 0.0))
