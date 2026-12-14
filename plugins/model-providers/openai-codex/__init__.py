"""OpenAI Codex (Responses API) provider profile."""

from providers import register_provider
from providers.base import ProviderProfile


class OpenAICodexProfile(ProviderProfile):
    """OpenAI Codex (Responses API)."""

    def supported_reasoning_efforts(self, model: str | None = None) -> tuple[str, ...] | None:
        """Per-model ladder — the recorded codex app-server ``model/list`` answer when
        available, else the static per-generation table (``codex_supported_efforts``).

        Exposing it on the profile is what lets the Desktop/``/reasoning`` menus offer the
        vendor's own levels instead of the generic vocabulary.
        """
        from agent.reasoning_effort import codex_supported_efforts

        return codex_supported_efforts(model) or None

    def can_disable_reasoning(self, model: str | None = None) -> bool | None:
        """codex's own ``model/list`` ladder decides: no ``none`` level -> thinking stays on."""
        from agent.reasoning_effort import codex_supported_efforts

        levels = codex_supported_efforts(model)
        if not levels:
            return None
        return "none" in levels


openai_codex = OpenAICodexProfile(
    name="openai-codex", aliases=("codex", "openai_codex"), api_mode="codex_responses",
    env_vars=(),  # OAuth external — no API key
    base_url="https://chatgpt.com/backend-api/codex", auth_type="oauth_external",
)

register_provider(openai_codex)
