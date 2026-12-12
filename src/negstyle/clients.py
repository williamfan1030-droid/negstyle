"""One place to build an OpenAI-compatible client and the provider-specific "thinking" switch.

Providers (config key `provider`):
  vllm       our own vLLM server (default). Thinking toggled with chat_template_kwargs.enable_thinking; top_k sent.
  generic    any OpenAI-compatible endpoint that runs vLLM/SGLang under the hood (DeepInfra, Together, Fireworks,
             Hugging Face router, ...). Same body as vllm; some hosts ignore chat_template_kwargs, so check that
             reasoning actually turns off before trusting an "off" run.
  dashscope  Alibaba Cloud Model Studio, the official Qwen API. Toggle is a top-level `enable_thinking`.
  openrouter OpenRouter aggregator. Toggle is `reasoning: {"enabled": bool}`.
  openai     OpenAI API. No thinking toggle, no top_k (the API rejects unknown fields). Tool models only.
  azure      Azure OpenAI. Uses AzureOpenAI(endpoint, api_key, api_version); `model` is the deployment name.
             Tool models only (rendering, extraction, trace annotation): no visible chain of thought.
  Azure Foundry non-OpenAI models (Qwen, DeepSeek): use provider `generic` with
             base_url https://<resource>.services.ai.azure.com/models, default_query {api-version: ...} and
             default_headers {extra-parameters: pass-through} (otherwise the gateway rejects chat_template_kwargs/top_k).

Environment variables override config: VLLM_BASE_URL / RENDER_BASE_URL (base_url), LLM_API_KEY (api_key),
AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION.
"""
from __future__ import annotations

import os
import re

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

TOOL_ONLY = {"openai", "azure"}


def make_client(cfg: dict, base_url_env: str = "VLLM_BASE_URL", timeout: float = 600):
    provider = cfg.get("provider", "vllm")
    if provider == "azure":
        from openai import AzureOpenAI
        return AzureOpenAI(
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT") or cfg["azure_endpoint"],
            api_key=os.environ.get("AZURE_OPENAI_API_KEY") or cfg.get("api_key"),
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION") or cfg.get("api_version", "2024-10-21"),
            timeout=timeout,
        )
    from openai import OpenAI
    defaults = {"vllm": "http://localhost:8000/v1", "generic": None, "openai": None,
                "dashscope": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                "openrouter": "https://openrouter.ai/api/v1"}
    base_url = os.environ.get(base_url_env) or cfg.get("base_url") or defaults.get(provider)
    api_key = os.environ.get("LLM_API_KEY") or cfg.get("api_key") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    kwargs = {"api_key": api_key, "timeout": timeout}
    if base_url:
        kwargs["base_url"] = base_url
    if cfg.get("default_query"):
        kwargs["default_query"] = dict(cfg["default_query"])
    if cfg.get("default_headers"):
        kwargs["default_headers"] = dict(cfg["default_headers"])
    return OpenAI(**kwargs)


def thinking_body(provider: str, reasoning: bool, top_k: int | None = None) -> dict:
    """extra_body that switches reasoning on/off for the given provider (and passes top_k where allowed)."""
    body: dict = {}
    if provider in ("vllm", "generic"):
        body["chat_template_kwargs"] = {"enable_thinking": reasoning}
        if top_k is not None:
            body["top_k"] = top_k
    elif provider == "dashscope":
        body["enable_thinking"] = reasoning
        if top_k is not None:
            body["top_k"] = top_k
    elif provider == "openrouter":
        body["reasoning"] = {"enabled": reasoning}
        if top_k is not None:
            body["top_k"] = top_k
    elif provider in TOOL_ONLY:
        pass  # no toggle, no extra fields
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return body


def no_think_body(provider: str) -> dict:
    """extra_body for tool calls (rendering, extraction, annotation) where reasoning is unnecessary."""
    return thinking_body(provider, False)


def strip_think(text: str | None) -> str:
    """Remove a leading <think>...</think> block that some hosts leave in the message content."""
    if not text:
        return ""
    return _THINK_RE.sub("", text).strip()


def message_text(resp) -> str:
    """Visible content of the first choice, with any inline reasoning block removed."""
    return strip_think(resp.choices[0].message.content)
