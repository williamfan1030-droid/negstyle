from negstyle.clients import thinking_body, no_think_body


def test_thinking_body_per_provider():
    assert thinking_body("vllm", True, 20) == {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20}
    assert thinking_body("generic", False, None) == {"chat_template_kwargs": {"enable_thinking": False}}
    assert thinking_body("dashscope", False, 20) == {"enable_thinking": False, "top_k": 20}
    assert thinking_body("openrouter", True, None) == {"reasoning": {"enabled": True}}
    assert thinking_body("azure", True, 20) == {}  # no unknown fields for OpenAI-style APIs
    assert no_think_body("openai") == {}


def test_llm_seller_uses_provider_body():
    from negstyle.agents import LLMSeller, SamplingConfig

    captured = {}

    class FakeCompletions:
        def create(self, **kw):
            captured.update(kw)

            class Msg:
                content = "Hi.\nOFFER: $21,000"
                reasoning_content = "think"
                model_extra = {}

            class Choice:
                message = Msg()
                finish_reason = "stop"

            class Resp:
                choices = [Choice()]
                usage = None

            return Resp()

    class FakeClient:
        chat = type("C", (), {"completions": FakeCompletions()})()

    s = LLMSeller(FakeClient(), "m", "sys", reasoning=False, sampling=SamplingConfig(top_k=20), provider="dashscope")
    r = s.respond([])
    assert r.text.endswith("OFFER: $21,000") and r.reasoning == "think"
    assert captured["extra_body"] == {"enable_thinking": False, "top_k": 20}
    assert captured["messages"][0] == {"role": "system", "content": "sys"}


def test_strip_think():
    from negstyle.clients import strip_think
    assert strip_think("<think>\nplanning...\n</think>\n\nOpen at $21,500.") == "Open at $21,500."
    assert strip_think("Open at $21,500.") == "Open at $21,500."
    assert strip_think(None) == ""
