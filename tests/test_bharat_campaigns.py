import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.deps import hash_key
from app.db import SessionLocal
from app.models import AIEmployee, Appointment, Call, LedgerEntry, LedgerKind, Tenant
from app.providers import bharat
from app.streaming import factory, realtime_session
from app.streaming.recorded import RecordedAudioSession
from app.streaming.yes_no import wav_bytes

GREETING = "నమస్కారం! అవును అయితే ఒకటి నొక్కండి."
PCM = (3000).to_bytes(2, "little", signed=True) * 1600


def login(client):
    response = client.post(
        "/dashboard/api/auth/login", json={"email": "admin@suma.ai", "password": "suma2026"}
    )
    return response.raise_for_status().json()["user"]["tenant_id"]


def campaign_payload(client, monkeypatch, tenant_id, clip_id):
    assert client.post(f"/dashboard/api/bharat-greetings/{clip_id}/approve").json()["approved"]
    employee_id = client.post("/dashboard/api/employees", json={"name": "Prerendered Telugu"}).json()["id"]
    with SessionLocal() as db:
        db.get(Tenant, tenant_id).api_key_hash = hash_key("test-key")
        db.get(AIEmployee, employee_id).phone_number = "+910000000000"
        db.add(LedgerEntry(tenant_id=tenant_id, kind=LedgerKind.TOPUP, amount_paise=1000))
        db.commit()
    list_id = client.post("/dashboard/api/contact-lists", json={"name": "Mock contacts"}).json()["id"]
    leads = client.post(
        f"/dashboard/api/contact-lists/{list_id}/leads",
        json={
            "leads": [{"name": "Mock Telugu Caller", "phone": "+910000000001"}],
        },
    ).json()
    assert leads["added"] == 1
    return {
        "name": "Bharat demo",
        "employee_id": employee_id,
        "contact_list_id": list_id,
        "greeting": GREETING,
        "bharat_greeting_id": clip_id,
    }


def dial_campaign(client, campaign_id):
    assert client.post(f"/dashboard/api/campaigns/{campaign_id}/launch").json()["ok"]
    assert len(client.post("/v1/dispatch", headers={"X-API-Key": "test-key"}).json()["dialed"]) == 1
    with SessionLocal() as db:
        call = db.query(Call).one()
        assert call.provider_call_id.startswith("mock-")
        call_id = call.id
    answer = client.post(f"/v1/plivo/answer/{call_id}").raise_for_status()
    stream = urlsplit(ElementTree.fromstring(answer.text).findtext("Stream"))
    return call_id, f"{stream.path}?{stream.query}"


def test_bharat_campaign_plays_saved_audio_and_persists_keypad_outcome(client, monkeypatch):
    requests = []
    original_client = httpx.AsyncClient

    def synthesize(request):
        requests.append(request)
        assert request.url.path == "/v1/tts/standard"
        assert request.headers["Authorization"] == "Bearer test-operator"
        assert json.loads(request.content) == {
            "text": GREETING,
            "voice": "padmavathi",
            "language_code": "te-IN",
            "mood": "off",
            "delivery": "natural",
        }
        return httpx.Response(
            200,
            content=wav_bytes(PCM),
            headers={"X-Standard-Voice": "padmavathi", "X-Model-Version": "test-v1"},
        )

    def unexpected_model(*args, **kwargs):
        pytest.fail("Recorded campaign must not start live speech providers")

    monkeypatch.setattr(
        bharat,
        "get_settings",
        lambda: SimpleNamespace(
            bharat_url="http://bharat.local",
            bharat_api_key="test-operator",
        ),
    )
    monkeypatch.setattr(
        bharat.httpx,
        "AsyncClient",
        lambda **kwargs: original_client(
            transport=httpx.MockTransport(synthesize),
            **kwargs,
        ),
    )
    monkeypatch.setattr(factory, "use_realtime", unexpected_model)
    tenant_id = login(client)
    clip_id = (
        client.post(
            "/dashboard/api/bharat-greetings",
            json={
                "text": GREETING,
                "voice": "padmavathi",
                "model_version": "test-v1",
            },
        )
        .raise_for_status()
        .json()["id"]
    )
    assert client.get(f"/dashboard/api/bharat-greetings/{clip_id}/audio").content == wav_bytes(PCM)

    campaign = campaign_payload(client, monkeypatch, tenant_id, clip_id)
    assert "error" in client.post("/dashboard/api/campaigns", json={**campaign, "greeting": "Changed"}).json()
    saved = client.post("/dashboard/api/campaigns", json=campaign).raise_for_status().json()
    assert saved["config"] == {"mode": "recorded_audio", "bharat_greeting_id": clip_id}
    edit = client.patch(f"/dashboard/api/campaigns/{saved['id']}", json={"greeting": "Changed"})
    assert "error" in edit.json()
    _, stream = dial_campaign(client, saved["id"])
    with client.websocket_connect(stream) as ws:
        ws.send_json({"event": "start", "stream_sid": "mock-bharat"})
        audio = ws.receive_json()
        assert audio["event"] == "playAudio"
        assert base64.b64decode(audio["media"]["payload"]) == PCM
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "1"}})
        with pytest.raises(WebSocketDisconnect) as closed:
            while True:
                ws.receive_json()
        assert closed.value.code == 1000

    from app.services.postcall import drain

    drain()
    history = client.get(f"/dashboard/api/calls/{client.get('/dashboard/api/calls').json()[0]['id']}").json()
    assert (history["status"], history["outcome"]) == ("completed", "said_yes")
    assert history["turns"] == [
        {"role": "agent", "text": GREETING},
        {"role": "caller", "text": "(pressed 1: yes)"},
    ]
    assert len(requests) == 1


def test_bharat_audio_preview_is_tenant_scoped(client, monkeypatch):
    async def synthesize(text, voice, locale="te-IN", model_version=""):
        return PCM

    monkeypatch.setattr(bharat, "synthesize_greeting", synthesize)
    login(client)
    clip = client.post(
        "/dashboard/api/bharat-greetings",
        json={"text": GREETING, "voice": "venkatesh", "model_version": "test-v1"},
    ).json()
    added = client.post(
        "/dashboard/api/tenants",
        json={"name": "Another tenant", "email": "other@example.test", "password": "test-only"},
    )
    assert added.raise_for_status().json()["tenant_id"]
    client.post(
        "/dashboard/api/auth/login", json={"email": "other@example.test", "password": "test-only"}
    ).raise_for_status()
    assert client.get(f"/dashboard/api/bharat-greetings/{clip['id']}/audio").status_code == 404


class MockLiveSocket:
    caller_text = "నాకు డెమో బుక్ చేయండి."
    opening_text = "ధన్యవాదాలు. మీకు ఎలా సహాయపడగలను?"
    booked_text = "మీ డెమో బుక్ అయింది."

    def __init__(self, engine):
        self.engine = engine
        self.events = asyncio.Queue()
        self.heard_audio = False
        self.instructions = ""

    def __aiter__(self):
        return self

    async def __anext__(self):
        return json.dumps(await asyncio.wait_for(self.events.get(), 4))

    async def send(self, raw):
        message = json.loads(raw)
        if self.engine == "gemini":
            if "setup" in message:
                self.instructions = message["setup"]["systemInstruction"]["parts"][0]["text"]
                self.events.put_nowait({"setupComplete": {}})
            elif "clientContent" in message:
                opening = message["clientContent"]["turns"][0]["parts"][0]["text"]
                assert "thank the caller" in opening
                self._speech(self.opening_text, "opening")
            elif "audio" in message.get("realtimeInput", {}) and not self.heard_audio:
                self.heard_audio = True
                self.events.put_nowait({"serverContent": {"inputTranscription": {"text": self.caller_text}}})
                self._speech(self.booked_text, "booking", complete=False)
                self.events.put_nowait(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "book", "name": "book_appointment", "args": {}},
                                {"id": "end", "name": "end_call"},
                            ]
                        }
                    }
                )
                self.events.put_nowait({"serverContent": {"turnComplete": True}})
        elif message.get("type") == "session.update":
            self.instructions = message["session"]["instructions"]
            self.events.put_nowait({"type": "session.updated"})
        elif message.get("type") == "response.create":
            assert "thank the caller" in message["response"]["instructions"]
            self._speech(self.opening_text, "opening")
        elif message.get("type") == "input_audio_buffer.append" and not self.heard_audio:
            self.heard_audio = True
            self.events.put_nowait(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "caller",
                    "transcript": self.caller_text,
                }
            )
            self._speech(self.booked_text, "booking")
            self.events.put_nowait(
                {
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "output": [
                            {"type": "message"},
                            {"type": "function_call", "call_id": "book", "name": "book_appointment"},
                            {"type": "function_call", "call_id": "end", "name": "end_call"},
                        ],
                    },
                }
            )

    def _speech(self, text, item, *, complete=True):
        if self.engine == "gemini":
            pcm = (4500).to_bytes(2, "little", signed=True) * 2400
            self.events.put_nowait(
                {
                    "serverContent": {
                        "outputTranscription": {"text": text},
                        "modelTurn": {"parts": [{"inlineData": {"data": base64.b64encode(pcm).decode()}}]},
                        "turnComplete": complete,
                    }
                }
            )
        else:
            pcm = (4500).to_bytes(2, "little", signed=True) * 800
            self.events.put_nowait(
                {
                    "type": "response.output_audio.delta",
                    "item_id": item,
                    "delta": base64.b64encode(realtime_session.pcm_to_ulaw(pcm)).decode(),
                }
            )
            self.events.put_nowait(
                {"type": "response.output_audio_transcript.done", "item_id": item, "transcript": text}
            )


class GeminiClosesAfterSetup(MockLiveSocket):
    async def __anext__(self):
        if self.events.empty():
            raise StopAsyncIteration
        return await super().__anext__()

    def _speech(self, text, item, *, complete=True):
        pass


@pytest.mark.parametrize(
    "primary,digit,broken,attempts,outcome",
    [
        ("openai", "1", (), ["openai"], "appointment_booked"),
        ("gemini", "1", (), ["gemini"], "appointment_booked"),
        ("gemini", "1", ("gemini",), ["gemini", "openai"], "appointment_booked"),
        ("gemini", "1", ("gemini_after_setup",), ["gemini", "openai"], "appointment_booked"),
        ("gemini", "2", (), [], "said_no"),
        ("gemini", None, (), [], "no_reply"),
        ("gemini", "1", ("gemini", "openai"), ["gemini", "openai"], "live_unavailable"),
    ],
)
def test_bharat_handoff_on_the_same_phone_stream(
    client, monkeypatch, tmp_path, primary, digit, broken, attempts, outcome
):
    pcm = PCM * 6
    connections = []
    live_sockets = []
    playback_finished = False
    voice_tuning = {"prosody": {"pace": 1.12}, "pacing": {"pause_ms": 170}, "style": {"tone": "sweet_call"}}

    async def get_profile(profile_id, version, api_key):
        assert (profile_id, version, api_key) == ("saved-voice", 2, "scoped-test-key")
        return SimpleNamespace(id=profile_id, version=version, display_name="Saved Voice", locale="te-IN",
                               model_version="test-v1", source_voice="bhavana")

    async def synthesize(text, profile, api_key, tuning):
        assert (text, profile.version, api_key) == (GREETING, 2, "scoped-test-key")
        assert tuning == voice_tuning
        return pcm

    @asynccontextmanager
    async def mock_connect(url, **kwargs):
        assert playback_finished, "provider connected before the full greeting was sent"
        engine = "openai" if urlsplit(url).hostname == "api.openai.com" else "gemini"
        connections.append(engine)
        if engine in broken:
            raise OSError("Mock provider unavailable")
        if engine == "gemini" and "gemini_after_setup" in broken:
            yield GeminiClosesAfterSetup(engine)
            return
        socket = MockLiveSocket(engine)
        live_sockets.append(socket)
        yield socket

    for name, value in {
        "TESTING": "0",
        "PLIVO_AUTH_ID": "",
        "VA_VOICE_PIPELINE": "realtime",
        "VA_VOICE_ENGINE": primary,
        "OPENAI_API_KEY": "mock-openai",
        "GEMINI_API_KEY": "mock-gemini",
        "GEMINI_BACKEND": "",
        "VA_GEMINI_PROXY": "",
        "VA_RECORDINGS_DIR": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(bharat, "profile_api_key", lambda tenant_id: "scoped-test-key")
    monkeypatch.setattr(bharat, "get_profile", get_profile)
    monkeypatch.setattr(bharat, "synthesize_profile", synthesize)
    monkeypatch.setattr(realtime_session.websockets, "connect", mock_connect)
    monkeypatch.setattr(realtime_session, "GREETING_GUARD_SECONDS", 0)
    original_init = RecordedAudioSession.__init__
    original_play = RecordedAudioSession._play

    def short_answer_window(self, **kwargs):
        original_init(self, **kwargs, answer_wait=0.05, thanks=lambda answer: b"")

    async def track_playback(self):
        nonlocal playback_finished
        await original_play(self)
        playback_finished = True

    monkeypatch.setattr(RecordedAudioSession, "__init__", short_answer_window)
    monkeypatch.setattr(RecordedAudioSession, "_play", track_playback)
    tenant_id = login(client)
    clip_id = (
        client.post(
            "/dashboard/api/bharat-greetings",
            json={
                "text": GREETING,
                "profile_id": "saved-voice",
                "profile_version": 2,
                "model_version": "test-v1",
                "tuning": voice_tuning,
            },
        )
        .raise_for_status()
        .json()["id"]
    )
    campaign = campaign_payload(client, monkeypatch, tenant_id, clip_id)
    saved = (
        client.post("/dashboard/api/campaigns", json={**campaign, "bharat_handoff": True})
        .raise_for_status()
        .json()
    )
    assert saved["config"]["mode"] == "bharat_handoff"
    assert saved["config"]["bharat_profile"] == {
        "id": "saved-voice", "name": "Saved Voice", "version": 2, "tuning": voice_tuning,
    }
    call_id, stream = dial_campaign(client, saved["id"])
    assert not connections

    with client.websocket_connect(stream) as ws:
        ws.send_json({"event": "start", "stream_sid": "mock-handoff"})
        first = base64.b64decode(ws.receive_json()["media"]["payload"])
        assert not connections
        if digit is not None:
            ws.send_json({"event": "dtmf", "dtmf": {"digit": digit}})
            if digit == "1":
                ws.send_json({"event": "dtmf", "dtmf": {"digit": digit}})
        last = base64.b64decode(ws.receive_json()["media"]["payload"])
        assert first + last == pcm
        if outcome == "appointment_booked":
            assert ws.receive_json()["event"] == "playAudio"
            for _ in range(2):
                ws.send_json({"event": "media", "media": {"payload": base64.b64encode(PCM[:320]).decode()}})
            assert ws.receive_json()["event"] == "playAudio"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 1000

    assert connections == attempts
    from app.services.postcall import drain

    drain()
    history = client.get(f"/dashboard/api/calls/{client.get('/dashboard/api/calls').json()[0]['id']}").json()
    assert (history["id"], history["status"], history["outcome"]) == (call_id, "completed", outcome)
    assert history["bharat_profile"] == saved["config"]["bharat_profile"]
    expected_turns = [{"role": "agent", "text": GREETING}]
    if digit is not None:
        expected_turns.append(
            {"role": "caller", "text": f"(pressed {digit}: {'yes' if digit == '1' else 'no'})"}
        )
    if outcome == "appointment_booked":
        live = live_sockets[0]
        assert live.heard_audio
        assert "without repeating the recorded greeting" in live.instructions
        expected_turns.extend(
            [
                {"role": "agent", "text": live.opening_text},
                {"role": "caller", "text": live.caller_text},
                {"role": "agent", "text": live.booked_text},
            ]
        )
        with SessionLocal() as db:
            assert db.query(Appointment).filter_by(call_id=call_id).count() == 1
    assert history["turns"] == expected_turns
    assert client.get(history["recording"]).content.startswith(b"RIFF")
