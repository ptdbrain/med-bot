from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.mock_llm import MockLLM
from app.llm.ollama_llm import OllamaLLM


def create_llm(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        return MockLLM()
    if provider == "ollama":
        return OllamaLLM(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            think=settings.ollama_think,
            num_predict=settings.ollama_num_predict,
            num_ctx=settings.llm_context_window,
        )
    if provider == "http":
        from app.llm.http_llm import HttpLLM
        from app.providers.http_transport import HttpTransport

        transport = HttpTransport.from_settings(settings, stage="llm")
        if not settings.llm_http_fingerprint:
            raise ValueError("LLM_HTTP_FINGERPRINT is required for LLM_PROVIDER=http (declare the hosted model).")
        return HttpLLM(
            transport,
            model_fingerprint=settings.llm_http_fingerprint,
            max_output_tokens=settings.llm_output_reserve,
        )
    if provider == "openai-compatible":
        from app.llm.openai_compatible_llm import OpenAICompatibleLLM

        # The constructor names the missing environment variable (LLM_API_BASE / LLM_API_KEY / LLM_API_MODEL).
        return OpenAICompatibleLLM(
            base_url=settings.llm_api_base,
            api_key=settings.llm_api_key,
            model=settings.llm_api_model,
            timeout_seconds=settings.llm_api_timeout_seconds,
            max_output_tokens=settings.llm_output_reserve,
            response_format=settings.llm_api_response_format,
        )
    raise ValueError(
        f"LLM_PROVIDER='{settings.llm_provider}' không hợp lệ. " "Hỗ trợ: mock, ollama, http, openai-compatible."
    )
