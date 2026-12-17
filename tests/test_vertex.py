"""Gemini Live through Google Cloud Vertex AI: config, credentials, wire format (no network)."""

import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone

import pytest

from app.streaming import factory, vertex_auth
from app.streaming.gemini_live_session import GeminiLiveSession

SERVICE_ACCOUNT = {"type": "service_account", "project_id": "suma-prod", "client_email": "x@suma-prod.iam"}


@pytest.fixture
def env(monkeypatch):
    for name in ("VA_VOICE_ENGINE", "GEMINI_API_KEY", "OPENAI_API_KEY", "TESTING", "VA_VOICE_PIPELINE",
                 "GEMINI_BACKEND", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_SERVICE_ACCOUNT_JSON",
                 "GEMINI_VERTEX_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(factory, "_gemini_location_blocked", False)
    monkeypatch.setattr(vertex_auth, "_cached", None)
    return monkeypatch


@pytest.fixture
def vertex(env):
    env.setenv("GEMINI_BACKEND", "vertex")
    env.setenv("GOOGLE_CLOUD_PROJECT", "suma-prod")
    return env


# ---- configuration -------------------------------------------------------

def test_vertex_is_off_unless_the_backend_is_chosen(env):
    env.setenv("GOOGLE_CLOUD_PROJECT", "suma-prod")
    assert not vertex_auth.enabled()


def test_vertex_needs_a_project(env):
    env.setenv("GEMINI_BACKEND", "vertex")
    assert not vertex_auth.enabled()


def test_project_can_come_from_the_service_account_json(env):
    env.setenv("GEMINI_BACKEND", "Vertex")
    env.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", json.dumps(SERVICE_ACCOUNT))
    assert vertex_auth.enabled()
    assert vertex_auth.project() == "suma-prod"


def test_regional_endpoint_and_model_path_default_to_mumbai(vertex):
    assert vertex_auth.url() == ("wss://asia-south1-aiplatform.googleapis.com/ws/"
                                 "google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent")
    assert vertex_auth.model_path("gemini-3.8-live") == (
        "projects/suma-prod/locations/asia-south1/publishers/google/models/gemini-3.8-live")


def test_location_and_model_can_be_overridden(vertex):
    vertex.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    vertex.setenv("GEMINI_VERTEX_MODEL", "gemini-live-vertex")
    assert vertex_auth.url().startswith("wss://us-central1-aiplatform.googleapis.com/")
    assert vertex_auth.model_path("gemini-3.8-live").endswith("/locations/us-central1/publishers/google/models/gemini-live-vertex")


def test_global_location_uses_the_unprefixed_host(vertex):
    vertex.setenv("GOOGLE_CLOUD_LOCATION", "global")
    assert vertex_auth.url().startswith("wss://aiplatform.googleapis.com/")


# ---- credentials ---------------------------------------------------------

class FakeCredentials:
    def __init__(self):
        self.refreshes = 0
        self.token = None
        self.expiry = None

    def refresh(self, _request):
        self.refreshes += 1
        self.token = f"token-{self.refreshes}"
        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)


def test_service_account_json_can_be_pasted_raw_or_base64(vertex):
    raw = json.dumps(SERVICE_ACCOUNT)
    assert vertex_auth.service_account_info(raw) == SERVICE_ACCOUNT
    assert vertex_auth.service_account_info(base64.b64encode(raw.encode()).decode()) == SERVICE_ACCOUNT


def test_bad_service_account_json_gives_a_clear_error(vertex):
    with pytest.raises(ValueError, match="GOOGLE_SERVICE_ACCOUNT_JSON"):
        vertex_auth.service_account_info("not json")


def test_access_token_is_reused_until_it_is_about_to_expire(vertex):
    creds = FakeCredentials()
    vertex.setattr(vertex_auth, "_load_credentials", lambda: creds)
    assert vertex_auth.access_token() == "token-1"
    assert vertex_auth.access_token() == "token-1"
    assert creds.refreshes == 1
    creds.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=30)
    assert vertex_auth.access_token() == "token-2"


# ---- engine choice -------------------------------------------------------

def test_vertex_counts_as_gemini_without_an_api_key(vertex):
    assert factory.gemini_available()
    assert factory.voice_engine() == "gemini"
    assert factory.use_realtime("standard", "outbound")


def test_vertex_is_chosen_over_openai_when_configured(vertex):
    vertex.setenv("OPENAI_API_KEY", "o")
    assert factory.voice_engine() == "gemini"


def test_explicit_openai_still_wins_over_vertex(vertex):
    vertex.setenv("OPENAI_API_KEY", "o")
    vertex.setenv("VA_VOICE_ENGINE", "openai")
    assert factory.voice_engine() == "openai"


def test_without_vertex_the_openai_default_is_unchanged(env):
    env.setenv("OPENAI_API_KEY", "o")
    env.setenv("GEMINI_API_KEY", "g")
    assert factory.voice_engine() == "openai"


# ---- wire format ---------------------------------------------------------

def make_vertex_session():
    session = GeminiLiveSession("", "Book a site visit.", "te", model="gemini-3.8-live", caller_name="Ravi")
    sent: list[dict] = []

    async def capture(message: dict) -> None:
        sent.append(message)

    session._send_json = capture
    return session, sent


def test_setup_names_the_vertex_model_resource(vertex):
    session, _ = make_vertex_session()
    setup = session._setup_message()["setup"]
    assert setup["model"] == "projects/suma-prod/locations/asia-south1/publishers/google/models/gemini-3.8-live"
    assert setup["generationConfig"]["speechConfig"]["languageCode"] == "te-IN"


def test_developer_api_setup_is_unchanged(env):
    env.setenv("GEMINI_API_KEY", "g")
    session, _ = make_vertex_session()
    assert session._setup_message()["setup"]["model"] == "models/gemini-3.8-live"


def test_snake_case_replies_are_understood_and_tool_args_kept(vertex):
    session, sent = make_vertex_session()

    async def scenario():
        await session._on_message({"setup_complete": {}})
        await session._on_message({"tool_call": {"function_calls": [
            {"id": "1", "name": "book_appointment", "args": {"preferred_date": "2026-12-07", "time_of_day": "10:00"}}]}})

    asyncio.run(scenario())
    assert session._ready.is_set()
    assert "book_appointment" in session.actions
    response = sent[-1]["toolResponse"]["functionResponses"][0]
    assert response["name"] == "book_appointment"


def test_camel_keys_helper_leaves_args_untouched():
    from app.streaming.gemini_live_session import camel_keys

    message = {"tool_call": {"function_calls": [{"name": "x", "args": {"preferred_date": "d"}}]},
               "server_content": {"turn_complete": True, "model_turn": {"parts": [{"inline_data": {"data": "AA=="}}]}}}
    assert camel_keys(message) == {
        "toolCall": {"functionCalls": [{"name": "x", "args": {"preferred_date": "d"}}]},
        "serverContent": {"turnComplete": True, "modelTurn": {"parts": [{"inlineData": {"data": "AA=="}}]}},
    }


# ---- fallback ------------------------------------------------------------

def test_failed_gemini_call_is_retried_on_openai_realtime(env):
    from types import SimpleNamespace

    from app.streaming import ws
    from app.streaming.realtime_session import RealtimeSession

    class DeadGemini(GeminiLiveSession):
        def __init__(self):
            pass

        async def wait_ready(self, timeout):
            return False

        async def cancel(self):
            pass

    class WorkingOpenAI(RealtimeSession):
        def __init__(self):
            self.attached = False

        async def wait_ready(self, timeout):
            return True

        async def attach(self, stream_sid, send, end):
            self.attached = True

    env.setenv("OPENAI_API_KEY", "o")
    engines: list = []
    openai = WorkingOpenAI()

    def start(ctx, engine=None):
        engines.append(engine)
        return openai if engine == "openai" else DeadGemini()

    env.setattr(ws, "_start_realtime", start)
    env.setattr(ws, "_load_context", lambda call_id: SimpleNamespace(lead_id=1, agent_mode="ai_agent", bharat_greeting=None))

    session = asyncio.run(ws._open_session(999, "sid", SimpleNamespace()))
    assert session is openai and openai.attached
    assert engines == [None, "openai"]
