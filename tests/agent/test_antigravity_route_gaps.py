"""/reasoning menu extras for codex + antigravity parity in the upstream media/persistent gates.

Upstream v1.0.7 added Hermes-internal levels (``ultra`` on the codex app-server, ``persistent``
for GPT-6.3 Astra) and two gates that only knew ``codex_app_server``. A vendor-declared ladder
returned by the provider profile (openai-codex) dropped the internal levels from the menu, and
the antigravity runtimes (text-only wires) were not covered by the media/persistent gates.
"""

from __future__ import annotations


CODEX_URL = "https://chatgpt.com/backend-api/codex"


def test_codex_menu_keeps_app_server_ultra():
    from agent.reasoning_effort import offered_effort_levels, route_supported_efforts

    offered = offered_effort_levels("openai-codex", "gpt-5.6-codex", "", "codex_app_server")
    route = route_supported_efforts("openai-codex", "gpt-5.6-codex", "codex_app_server", "")
    assert "ultra" in route
    assert "ultra" in offered


def test_codex_menu_keeps_persistent_when_route_carries_it(monkeypatch):
    from agent import reasoning_effort as re_mod
    from hermes_cli import reasoning_persistent as persistent

    monkeypatch.setattr(persistent, "persistent_available", lambda *a, **k: True)
    offered = re_mod.offered_effort_levels(
        "openai-codex", "gpt-6.3-astra", CODEX_URL, "codex_app_server"
    )
    assert "persistent" in offered
    assert "ultra" in offered


def test_persistent_gate_accepts_antigravity_runtimes(monkeypatch):
    from agent import codex_service_tiers
    from hermes_cli import reasoning_persistent as persistent

    monkeypatch.setattr(codex_service_tiers, "persistent_offered", lambda *a, **k: True)
    for mode in ("antigravity_acp", "antigravity_app_server"):
        assert persistent.persistent_available(
            "antigravity", "gpt-6.3-astra", None, mode
        ) is True


def test_antigravity_media_modes_are_text():
    from agent.media_input import decide_media_input_mode

    for mode in ("antigravity_acp", "antigravity_app_server", "codex_app_server"):
        for kind in ("audio", "video"):
            assert decide_media_input_mode(
                kind, "antigravity", "gemini-3-pro", {}, api_mode=mode
            ) == "text"


def test_background_review_media_modes_antigravity_are_text():
    from agent.background_review import _review_media_modes

    for mode in ("antigravity_acp", "antigravity_app_server"):
        assert _review_media_modes("antigravity", "gemini-3-pro", mode, "") == {
            "image": "text", "audio": "text", "video": "text",
        }
