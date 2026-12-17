import base64
import json
from types import SimpleNamespace
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.deps import hash_key
from app.db import SessionLocal
from app.models import AIEmployee, Call, LedgerEntry, LedgerKind, Tenant
from app.providers import bharat
from app.streaming import factory
from app.streaming.yes_no import wav_bytes


GREETING = "నమస్కారం! అవును అయితే ఒకటి నొక్కండి."
PCM = (3000).to_bytes(2, "little", signed=True) * 1600


def login(client):
    response = client.post("/dashboard/api/auth/login", json={"email": "admin@suma.ai", "password": "suma2026"})
    return response.raise_for_status().json()["user"]["tenant_id"]


def test_bharat_campaign_plays_saved_audio_and_persists_keypad_outcome(client, monkeypatch):
    from app import dashboard

    requests = []
    original_client = httpx.AsyncClient

    def synthesize(request):
        requests.append(request)
        assert request.url.path == "/v1/tts/standard"
        assert request.headers["Authorization"] == "Bearer test-operator"
        assert json.loads(request.content) == {
            "text": GREETING, "voice": "padmavathi", "language_code": "te-IN", "mood": "off",
        }
        return httpx.Response(200, content=wav_bytes(PCM), headers={"X-Standard-Voice": "padmavathi"})

    def unexpected_model(*args, **kwargs):
        pytest.fail("Recorded campaign must not start live speech providers")

    monkeypatch.setattr(bharat, "get_settings", lambda: SimpleNamespace(
        bharat_url="http://bharat.local", bharat_api_key="test-operator",
    ))
    monkeypatch.setattr(bharat.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(synthesize), **kwargs,
    ))
    monkeypatch.setattr(factory, "use_realtime", unexpected_model)
    tenant_id = login(client)
    monkeypatch.setitem(dashboard._auto_call_active, tenant_id, True)  # dispatch synchronously below
    employee_id = client.post("/dashboard/api/employees", json={"name": "Prerendered Telugu"}).json()["id"]
    with SessionLocal() as db:
        db.get(Tenant, tenant_id).api_key_hash = hash_key("test-key")
        db.get(AIEmployee, employee_id).phone_number = "+910000000000"
        db.add(LedgerEntry(tenant_id=tenant_id, kind=LedgerKind.TOPUP, amount_paise=1000))
        db.commit()
    list_id = client.post("/dashboard/api/contact-lists", json={"name": "Mock contacts"}).json()["id"]
    leads = client.post(f"/dashboard/api/contact-lists/{list_id}/leads", json={
        "leads": [{"name": "Mock Telugu Caller", "phone": "+910000000001"}],
    }).json()
    assert leads["added"] == 1
    clip_id = client.post("/dashboard/api/bharat-greetings", json={
        "text": GREETING, "voice": "padmavathi",
    }).raise_for_status().json()["id"]
    assert client.get(f"/dashboard/api/bharat-greetings/{clip_id}/audio").content == wav_bytes(PCM)

    campaign = {"name": "Bharat demo", "employee_id": employee_id, "contact_list_id": list_id,
                "greeting": GREETING, "bharat_greeting_id": clip_id}
    assert "error" in client.post("/dashboard/api/campaigns", json={**campaign, "greeting": "Changed"}).json()
    saved = client.post("/dashboard/api/campaigns", json=campaign).raise_for_status().json()
    assert saved["config"] == {"mode": "recorded_audio", "bharat_greeting_id": clip_id}
    edit = client.patch(f"/dashboard/api/campaigns/{saved['id']}", json={"greeting": "Changed"})
    assert "error" in edit.json()
    assert client.post(f"/dashboard/api/campaigns/{saved['id']}/launch").json()["ok"]
    assert len(client.post("/v1/dispatch", headers={"X-API-Key": "test-key"}).json()["dialed"]) == 1
    with SessionLocal() as db:
        call = db.query(Call).one()
        assert call.provider_call_id.startswith("mock-")
        call_id = call.id

    answer = client.post(f"/v1/plivo/answer/{call_id}").raise_for_status()
    stream = urlsplit(ElementTree.fromstring(answer.text).findtext("Stream"))
    with client.websocket_connect(f"{stream.path}?{stream.query}") as ws:
        ws.send_json({"event": "start", "stream_sid": "mock-bharat"})
        audio = ws.receive_json()
        assert audio["event"] == "playAudio"
        assert base64.b64decode(audio["media"]["payload"]) == PCM
        ws.send_json({"event": "dtmf", "dtmf": {"digit": "1"}})
        with pytest.raises(WebSocketDisconnect) as closed:
            while True:
                ws.receive_json()
        assert closed.value.code == 1000

    history = client.get("/dashboard/api/calls").json()[0]
    assert (history["status"], history["outcome"]) == ("completed", "said_yes")
    assert history["turns"] == [{"role": "agent", "text": GREETING}, {"role": "caller", "text": "(pressed 1: yes)"}]
    assert len(requests) == 1


def test_bharat_audio_preview_is_tenant_scoped(client, monkeypatch):
    async def synthesize(text, voice):
        return PCM

    monkeypatch.setattr(bharat, "synthesize_greeting", synthesize)
    login(client)
    clip = client.post("/dashboard/api/bharat-greetings", json={"text": GREETING, "voice": "venkatesh"}).json()
    added = client.post("/dashboard/api/tenants", json={"name": "Another tenant", "email": "other@example.test", "password": "test-only"})
    assert added.raise_for_status().json()["tenant_id"]
    client.post("/dashboard/api/auth/login", json={"email": "other@example.test", "password": "test-only"}).raise_for_status()
    assert client.get(f"/dashboard/api/bharat-greetings/{clip['id']}/audio").status_code == 404
