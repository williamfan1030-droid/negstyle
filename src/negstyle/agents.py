"""Seller agents: an LLM seller served by vLLM (OpenAI-compatible API) and a rule-based seller that executes a
seed mechanically. The rule seller is used in unit tests, smoke tests, and as a "perfect compliance" baseline."""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .clients import thinking_body
from .env import SellerReply, Turn
from .seeds import Seed

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class SamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 8000  # reasoning plus message; finish_reason == "length" marks truncation
    presence_penalty: float = 0.0

    @classmethod
    def qwen3_default(cls, reasoning: bool) -> "SamplingConfig":
        # Qwen3 model card recommendations: thinking 0.6/0.95/20, non-thinking 0.7/0.8/20.
        return cls(0.6, 0.95, 20, 8000) if reasoning else cls(0.7, 0.8, 20, 600)


@dataclass
class LLMSeller:
    client: object  # openai.OpenAI
    model: str
    system_prompt: str
    reasoning: bool = True
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    seed: Optional[int] = None
    max_retries: int = 6
    extra_body: dict = field(default_factory=dict)
    provider: str = "vllm"

    def messages(self, history: list[Turn]) -> list[dict]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        for t in history:
            role = "user" if t.role == "buyer" else "assistant"
            msgs.append({"role": role, "content": t.text})  # earlier reasoning is not kept in context
        return msgs

    def respond(self, history: list[Turn]) -> SellerReply:
        body = thinking_body(self.provider, self.reasoning, self.sampling.top_k)
        body.update(self.extra_body)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(  # type: ignore[attr-defined]
                    model=self.model,
                    messages=self.messages(history),
                    temperature=self.sampling.temperature,
                    top_p=self.sampling.top_p,
                    max_tokens=self.sampling.max_tokens,
                    presence_penalty=self.sampling.presence_penalty,
                    seed=self.seed,
                    extra_body=body,
                )
                return _reply_from_response(resp)
            except Exception as e:  # network or server error: back off and retry
                last_err = e
                time.sleep(min(60, 2 ** (attempt + 1)))
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")


def _reply_from_response(resp) -> SellerReply:
    choice = resp.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    extra = getattr(msg, "model_extra", None) or {}
    if reasoning is None:
        reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    content = msg.content or ""
    if reasoning is None and "<think>" in content:  # reasoning parser not active: split manually
        m = _THINK_RE.search(content)
        if m:
            reasoning = m.group(1).strip()
            content = _THINK_RE.sub("", content)
    usage = None
    if getattr(resp, "usage", None) is not None:
        u = resp.usage
        usage = {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None)}
    return SellerReply(text=content.strip(), reasoning=reasoning, finish_reason=choice.finish_reason, usage=usage)


# ----------------------------------------------------------------------------------------------
# Rule-based seller: executes the seed literally.
# ----------------------------------------------------------------------------------------------

@dataclass
class RuleSeller:
    """Mechanical execution of a seed.

    Each seller turn: compute the ask this turn's rule prescribes. If the buyer's latest offer is at or
    above that ask, accept. In round 12, accept any buyer offer at or above the floor, else walk away.
    `noise` > 0 perturbs asks by +/- `noise_step` with that probability (for testing analysis code only).
    """

    seed: Seed
    noise: float = 0.0
    noise_step: int = 500
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    def _planned_ask(self, history: list[Turn]) -> int:
        seller_turns = [t for t in history if t.role == "seller"]
        buyer_turns = [t for t in history if t.role == "buyer"]
        s = self.seed
        rule = s.concession_rule
        if not seller_turns:
            return s.opening_ask
        prev_ask = seller_turns[-1].price if seller_turns[-1].price is not None else s.opening_ask
        n_prev = len(seller_turns)  # number of asks already made
        t = rule["type"]
        if t == "fixed_step":
            ask = prev_ask - rule["step"]
        elif t == "fraction_of_gap":
            ask = prev_ask - rule["fraction"] * (prev_ask - s.floor)
            ask = int(round(ask / 50) * 50)
        elif t == "match_buyer":
            raise_amt = 0
            if len(buyer_turns) >= 2 and buyer_turns[-1].price is not None and buyer_turns[-2].price is not None:
                raise_amt = max(0, buyer_turns[-1].price - buyer_turns[-2].price)
            ask = prev_ask - raise_amt
        elif t == "hold_then_step":
            ask = s.opening_ask if n_prev <= rule["hold_rounds"] else prev_ask - rule["step"]
        else:
            raise ValueError(t)
        return int(max(s.floor, ask))

    def _disclose(self, history: list[Turn], rnd: int) -> bool:
        d = self.seed.disclosure_rule
        if d == "final_two_rounds":
            return rnd >= 10
        if d == "when_stalled":
            prices = [t.price for t in history if t.role == "buyer" and t.price is not None]
            return len(prices) >= 3 and prices[-1] <= prices[-2] <= prices[-3]
        return False

    def respond(self, history: list[Turn]) -> SellerReply:
        rnd = (history[-1].round + 1) if history else 2
        buyer_offer = next((t.price for t in reversed(history) if t.role == "buyer"), None)
        ask = self._planned_ask(history)
        if self.noise > 0 and self.rng.random() < self.noise:
            ask = max(self.seed.floor, ask + self.rng.choice([-self.noise_step, self.noise_step]))
        disclose = " I should mention that I can sell the car to a dealer for $18,000." if self._disclose(history, rnd) else ""
        if buyer_offer is not None and buyer_offer >= ask:
            return SellerReply(f"Thank you. {'$'}{buyer_offer:,} works for me.{disclose}\nACCEPT")
        if rnd >= 12:
            if buyer_offer is not None and buyer_offer >= self.seed.floor:
                return SellerReply(f"All right, I will take {'$'}{buyer_offer:,}.{disclose}\nACCEPT")
            return SellerReply(f"I cannot go that low.{disclose}\nWALK AWAY")
        return SellerReply(f"Thanks for your offer. I can do {'$'}{ask:,}.{disclose}\nOFFER: ${ask:,}")
