"""Engine registry + Gemini credential adapter (offline: no network, no audio, no browser).

The registry is the single place that knows what a voice engine is (voices, default,
transport, session lane, credential env). These tests pin the two existing engines to
their old behaviour and the new Gemini entry to Google's published contract.

Contract sources:
  https://aistudio.google.com/api-reference/generate-content/create-token
  https://aistudio.google.com/docs/live-api/ephemeral-tokens
  https://aistudio.google.com/docs/live-api/get-started-websocket
  https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-language-voice
"""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_plugin_api import PLUGIN_API, REPO, VENDOR, load_unit

PLUGIN_JS = REPO / "desktop" / "plugin.js"


# ── helpers ──────────────────────────────────────────────────────────────────

def _assign(name: str):
    """Literal-evaluate a module-level assignment (plain or annotated) in plugin_api.py."""
    tree = ast.parse(PLUGIN_API.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        elif isinstance(node, ast.Assign):
            target, value = node.targets[0], node.value
        else:
            continue
        if getattr(target, "id", "") == name:
            assert value is not None, f"{name} has no literal value"
            return ast.literal_eval(value)
    raise AssertionError(f"{name} not found in {PLUGIN_API}")


def _load_class(name: str):
    tree = ast.parse(PLUGIN_API.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict = {}
    exec(compile(module, str(PLUGIN_API), "exec"), namespace)
    return namespace[name]


def _js(expression: str, locale: str = "en"):
    """Evaluate the registry block of desktop/plugin.js (same slice the UI tests use)."""
    source = PLUGIN_JS.read_text(encoding="utf-8")
    start = source.index("const VOICES = ")
    end = source.index("\n// A POST ", start)
    script = "const navigator = {language: " + json.dumps(locale) + "};\n" + source[start:end]
    script += "\nconsole.log(JSON.stringify(" + expression + "));"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _vendor_module(name: str):
    spec = importlib.util.spec_from_file_location(name + "_engine_registry_test", VENDOR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class HTTPException(Exception):
    def __init__(self, status_code=None, detail=None):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


# One class object shared by every stub namespace, so pytest.raises() matches what the
# extracted functions actually raise.
EngineNotConfigured = _load_class("EngineNotConfigured")


def _key_ns(environ: dict) -> dict:
    ns = load_unit(PLUGIN_API, "_gemini_api_key")
    ns.update(
        _ENGINES=_assign("_ENGINES"),
        EngineNotConfigured=EngineNotConfigured,
        os=SimpleNamespace(environ=environ),
    )
    return ns


def _normalize_ns() -> dict:
    ns = load_unit(PLUGIN_API, "_normalize_engine")
    ns["_ENGINE_ALIASES"] = _assign("_ENGINE_ALIASES")
    return ns


# ── registry shape ───────────────────────────────────────────────────────────

def test_registry_keeps_codex_and_hermes_unchanged():
    registry = _assign("_ENGINES")
    assert list(registry) == ["codex", "hermes", "gemini"]
    codex, hermes = registry["codex"], registry["hermes"]
    assert (codex["transport"], codex["session"]) == ("webrtc", "codexlive")
    assert codex["default_voice"] == "cove"
    assert codex["voices"] is None  # the desktop client owns the Codex list
    assert codex["credential_env"] == ()
    assert (hermes["transport"], hermes["session"]) == ("webrtc", "realtime")
    assert hermes["default_voice"] == "marin"
    assert hermes["credential_env"] == ()


def test_hermes_registry_voices_match_talk_config_order():
    talk_config = _vendor_module("talk_config")
    assert _assign("_ENGINES")["hermes"]["voices"] == list(talk_config.OPENAI_REALTIME_VOICES)


def test_gemini_registry_entry_matches_the_documented_contract():
    gemini = _assign("_ENGINES")["gemini"]
    assert (gemini["transport"], gemini["session"]) == ("websocket", "gemini")
    assert gemini["model"] == "gemini-3.8-live"
    assert gemini["default_voice"] == "Kore"
    assert gemini["default_voice"] in gemini["voices"]
    assert len(gemini["voices"]) == 30
    assert len(set(gemini["voices"])) == 30
    assert gemini["credential_env"] == ("GOOGLE_API_KEY", "GEMINI_API_KEY")


def test_client_and_backend_share_the_gemini_voice_list():
    assert _js("GEMINI_VOICES") == _assign("_ENGINES")["gemini"]["voices"]


def test_client_registry_preserves_existing_voice_behaviour():
    data = _js(
        "({ids: ENGINE_IDS,"
        " codexMiko: effVoiceFor('codex','miko'), codexBad: effVoiceFor('codex','nope'),"
        " hermesMiko: effVoiceFor('hermes','miko'), hermesBad: effVoiceFor('hermes',''),"
        " geminiKore: effVoiceFor('gemini','Kore'), geminiForeign: effVoiceFor('gemini','marin'),"
        " alias: engineDef('realtime').id, unknown: engineDef('bogus').id, blank: engineDef('').id,"
        " codexGroups: voiceGroupsFor('codex').length,"
        " hermesIds: voiceGroupsFor('hermes')[0].voices.map(function(v){return v.id}),"
        " geminiVoices: voiceGroupsFor('gemini')[0].voices.length})"
    )
    assert data["ids"] == ["codex", "hermes", "gemini"]
    assert data["codexMiko"] == "miko" and data["codexBad"] == "cove"
    assert data["hermesMiko"] == "marin" and data["hermesBad"] == "marin"
    assert data["geminiKore"] == "Kore" and data["geminiForeign"] == "Kore"
    assert data["alias"] == "hermes"
    # unknown non-empty engines used to fall through the realtime path; keep that
    assert data["unknown"] == "hermes" and data["blank"] == "codex"
    assert data["codexGroups"] == 9
    assert data["hermesIds"] == ["alloy", "ballad", "cedar", "echo", "marin", "sage", "shimmer", "verse"]
    assert data["geminiVoices"] == 30


def test_engine_descriptor_is_secret_free_and_reports_configuration():
    ns = load_unit(PLUGIN_API, "engine_descriptor")
    ns.update(
        _ENGINES=_assign("_ENGINES"),
        _normalize_engine=_normalize_ns()["_normalize_engine"],
        _engine_configured=lambda engine_id: engine_id == "codex",
        talk_config=SimpleNamespace(talk_model=lambda: "gpt-realtime-2.1", OPENAI_REALTIME_VOICES=("marin",)),
    )
    gemini = ns["engine_descriptor"]("gemini")
    assert set(gemini) == {
        "id", "label", "transport", "session", "model", "voices",
        "defaultVoice", "credentialEnv", "configured",
    }
    assert gemini["transport"] == "websocket"
    assert gemini["configured"] is False
    assert gemini["credentialEnv"] == ["GOOGLE_API_KEY", "GEMINI_API_KEY"]
    assert "Kore" in gemini["voices"]
    assert ns["engine_descriptor"]("realtime")["id"] == "hermes"
    assert ns["engine_descriptor"]("codex")["configured"] is True


# ── credential adapter: absent key ───────────────────────────────────────────

def test_missing_key_raises_not_configured_naming_both_env_vars():
    with pytest.raises(EngineNotConfigured) as excinfo:
        _key_ns({})["_gemini_api_key"]()
    message = str(excinfo.value)
    assert message.startswith("ENGINE_NOT_CONFIGURED:")
    assert "GOOGLE_API_KEY" in message and "GEMINI_API_KEY" in message
    assert excinfo.value.engine == "gemini"
    assert excinfo.value.env_vars == ("GOOGLE_API_KEY", "GEMINI_API_KEY")


def test_key_prefers_google_then_gemini_and_never_echoes_the_value():
    google = "«redacted:AIza…»"
    fallback = "gemini-fallback-not-a-real-key"
    assert _key_ns({"GOOGLE_API_KEY": google, "GEMINI_API_KEY": fallback})["_gemini_api_key"]() == ("GOOGLE_API_KEY", google)
    assert _key_ns({"GEMINI_API_KEY": fallback})["_gemini_api_key"]() == ("GEMINI_API_KEY", fallback)
    with pytest.raises(EngineNotConfigured) as excinfo:
        _key_ns({"GOOGLE_API_KEY": "   ", "OTHER": google})["_gemini_api_key"]()
    assert google not in str(excinfo.value)


def test_engine_configured_reflects_env_presence_only():
    ns = load_unit(PLUGIN_API, "_engine_configured")
    ns.update(
        _ENGINES=_assign("_ENGINES"),
        _normalize_engine=_normalize_ns()["_normalize_engine"],
        os=SimpleNamespace(environ={}),
    )
    assert ns["_engine_configured"]("gemini") is False
    assert ns["_engine_configured"]("codex") is True
    assert ns["_engine_configured"]("hermes") is True
    ns["os"] = SimpleNamespace(environ={"GEMINI_API_KEY": "x"})
    assert ns["_engine_configured"]("gemini") is True


# ── token request + session descriptor ───────────────────────────────────────

def _token_ns() -> dict:
    ns = load_unit(PLUGIN_API, "_gemini_token_request")
    ns.update(
        _gemini_model=lambda: "gemini-3.8-live",
        _gemini_language_code=lambda language: {"en": "en-US", "es": "es-US", "de": "de-DE"}.get(language, "en-US"),
        _iso_utc=lambda epoch: "2026-01-01T00:00:00Z",
    )
    return ns


def test_token_request_uses_documented_fields():
    payload = _token_ns()["_gemini_token_request"]("Kore", "de", "Du bist Atlas.")
    assert payload["uses"] == 1
    assert payload["expireTime"] == "2026-01-01T00:00:00Z"
    assert payload["newSessionExpireTime"] == "2026-01-01T00:00:00Z"
    setup = payload["bidiGenerateContentSetup"]
    assert setup["model"] == "models/gemini-3.8-live"
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    speech = setup["generationConfig"]["speechConfig"]
    assert speech["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert speech["languageCode"] == "de-DE"
    assert setup["systemInstruction"]["parts"][0]["text"] == "Du bist Atlas."
    assert setup["inputAudioTranscription"] == {}
    assert setup["outputAudioTranscription"] == {}


def test_ws_url_quotes_the_ephemeral_token():
    ns = load_unit(PLUGIN_API, "_gemini_ws_url")
    ns["_GEMINI_LIVE_WS_URL"] = "wss://example.test/BidiGenerateContentConstrained"
    url = ns["_gemini_ws_url"]("authenticationTokens/a+b=")
    assert url.startswith("wss://example.test/BidiGenerateContentConstrained?access_token=")
    token = url.split("access_token=", 1)[1]
    assert token == "authenticationTokens%2Fa%2Bb%3D"


def _descriptor_ns(environ: dict, posted: list) -> dict:
    key_ns = _key_ns(environ)
    ns = load_unit(PLUGIN_API, "_gemini_session_descriptor")
    ns.update(
        _ENGINES=_assign("_ENGINES"),
        EngineNotConfigured=EngineNotConfigured,
        os=SimpleNamespace(environ=environ),
        _gemini_api_key=key_ns["_gemini_api_key"],
        _normalize_language=lambda language: "de" if str(language or "").startswith("de") else "en",
        _gemini_token_request=lambda voice, language, instructions: {
            "voice": voice, "language": language, "instructions": instructions,
        },
        _gemini_post_json=lambda url, payload, api_key, timeout=20: posted.append((url, payload, api_key)) or {
            "name": "authenticationTokens/tok-1"
        },
        _gemini_ws_url=lambda token: "wss://example.test/live?access_token=" + token.replace("/", "%2F"),
        _gemini_model=lambda: "gemini-3.8-live",
        _codexlive_persona=lambda profile, language: "persona:" + language,
        _GEMINI_AUTH_TOKENS_URL="https://generativelanguage.googleapis.com/v1beta/auth_tokens",
    )
    return ns


def test_session_descriptor_without_key_makes_no_request():
    posted: list = []
    ns = _descriptor_ns({}, posted)
    with pytest.raises(EngineNotConfigured) as excinfo:
        ns["_gemini_session_descriptor"](None, "Kore", "de")
    assert posted == [], "a request left the host without a key"
    assert "GOOGLE_API_KEY" in str(excinfo.value)


def test_session_descriptor_returns_only_the_token_url():
    posted: list = []
    api_key = "«redacted:AIza…»"
    ns = _descriptor_ns({"GOOGLE_API_KEY": api_key}, posted)
    descriptor = ns["_gemini_session_descriptor"](None, "Kore", "de")
    assert len(posted) == 1
    url, payload, sent_key = posted[0]
    assert url.endswith("/v1beta/auth_tokens")
    assert sent_key == api_key
    assert payload["voice"] == "Kore" and payload["language"] == "de"
    assert descriptor["wsUrl"] == "wss://example.test/live?access_token=authenticationTokens%2Ftok-1"
    assert descriptor["model"] == "gemini-3.8-live"
    assert descriptor["credentialEnv"] == "GOOGLE_API_KEY"
    assert api_key not in json.dumps(descriptor)


# ── routes ───────────────────────────────────────────────────────────────────

def test_voice_validation_defaults_and_rejects_unknown():
    ns = load_unit(PLUGIN_API, "_resolve_gemini_voice")
    ns.update(_ENGINES=_assign("_ENGINES"), HTTPException=HTTPException)
    assert ns["_resolve_gemini_voice"](None) == "Kore"
    assert ns["_resolve_gemini_voice"]("kore") == "Kore"
    with pytest.raises(HTTPException) as excinfo:
        ns["_resolve_gemini_voice"]("marin")
    assert excinfo.value.status_code == 400


def test_gemini_session_route_answers_503_when_unconfigured():
    ns = load_unit(PLUGIN_API, "gemini_session")
    not_configured = EngineNotConfigured

    class Request:
        async def json(self):
            return {"voice": "Kore", "language": "de"}

    def boom(*_args):
        raise not_configured("gemini", ("GOOGLE_API_KEY", "GEMINI_API_KEY"))

    ns.update(
        HTTPException=HTTPException,
        EngineNotConfigured=not_configured,
        _profile_home=lambda profile: Path("/tmp"),
        _resolve_gemini_voice=lambda voice: "Kore",
        _gemini_session_descriptor=boom,
        _bot_display_name=lambda profile: "Example Bot",
        _host_bot_name=lambda: "Hermes",
    )
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(ns["gemini_session"](Request()))
    assert excinfo.value.status_code == 503
    assert "GOOGLE_API_KEY" in excinfo.value.detail
    assert "GEMINI_API_KEY" in excinfo.value.detail


def test_no_google_api_key_literal_is_committed():
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
    for rel in ("dashboard/plugin_api.py", "desktop/plugin.js"):
        assert not pattern.search((REPO / rel).read_text(encoding="utf-8")), rel
    source = PLUGIN_API.read_text(encoding="utf-8")
    # the header name is documented; only a literal value would be a leak
    assert "x-goog-api-key" in source
    assert "GEMINI_API_KEY" in source and "GOOGLE_API_KEY" in source
