"""`DEPLOY_ENV=production` fails closed: demo defaults are refused instead of served.

Each problem names the setting so an operator can fix it from the message alone. Development settings are never
checked, so local work and tests keep the permissive defaults.
"""

from __future__ import annotations

from urllib.parse import urlparse

from app.config import Settings
from app.security.api_keys import ApiKeyError, ApiKeyStore

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class ProductionConfigError(RuntimeError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Unsafe production configuration:\n- " + "\n- ".join(problems))


def _origin_problem(origin: str) -> str | None:
    if origin.strip() == "*":
        return "frontend_origins must not contain '*'"
    parsed = urlparse(origin)
    if parsed.scheme != "https":
        return f"frontend_origins must be https URLs (got '{origin}')"
    if (parsed.hostname or "") in LOCAL_HOSTS:
        return f"frontend_origins must not point at localhost (got '{origin}')"
    return None


def production_problems(settings: Settings) -> list[str]:
    if settings.deploy_env != "production":
        return []
    problems: list[str] = []
    if settings.auth_mode != "api_key":
        problems.append("auth_mode must be api_key (AUTH_MODE=api_key); every route would be open")
    if settings.api_keys_file is None:
        problems.append("api_keys_file must be set (API_KEYS_FILE)")
    else:
        try:
            if ApiKeyStore(settings.api_keys_file).active_count() == 0:
                problems.append(
                    f"no active API key in {settings.api_keys_file}; create one with scripts.manage_api_keys"
                )
        except ApiKeyError as exc:
            problems.append(str(exc))
    if settings.llm_provider == "mock" or settings.use_mock_llm:
        problems.append("llm_provider must be a real generator, not mock")
    if settings.embedding_provider == "lexical":
        problems.append("embedding_provider must be a real embedding model, not lexical")
    if settings.vector_store_provider == "memory":
        problems.append("vector_store_provider must be sqlite-dense or qdrant, not memory")
    problems += [problem for origin in settings.frontend_origins if (problem := _origin_problem(origin))]
    if not settings.allowed_hosts:
        problems.append("allowed_hosts must list the public host names (ALLOWED_HOSTS)")
    if settings.agent_external_ingestion_enabled:
        problems.append("agent_external_ingestion_enabled must be false: the service would fetch arbitrary URLs")
    return problems


def assert_production_ready(settings: Settings) -> None:
    problems = production_problems(settings)
    if problems:
        raise ProductionConfigError(problems)
