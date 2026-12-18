import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from app.db import SessionLocal
from app.models import BharatGreeting
from app.providers import bharat
from app.streaming.yes_no import wav_bytes

TEXT = "నమస్కారం, మీకు ఎలా సహాయపడగలను?"
PCM = (500).to_bytes(2, "little", signed=True) * 8000


def login(client):
    assert (
        client.post(
            "/dashboard/api/auth/login", json={"email": "admin@suma.ai", "password": "suma2026"}
        ).status_code
        == 200
    )


def test_preview_cache_keys_approval_and_cache_hits_when_bharat_is_down(client, monkeypatch):
    login(client)
    calls = []

    async def synthesize(text, voice, locale, version):
        calls.append((text, voice, locale, version))
        return PCM

    monkeypatch.setattr(bharat, "synthesize_greeting", synthesize)
    body = {"text": TEXT, "voice": "bhavana", "locale": "te-IN", "model_version": "model-v1"}
    first = client.post("/dashboard/api/bharat-greetings/preview", json=body)
    assert first.status_code == 201
    clip = first.json()
    assert not clip["approved"] and not clip["cache_hit"]
    assert client.post(f"/dashboard/api/bharat-greetings/{clip['id']}/approve").json()["approved"]

    async def unavailable(*args):
        raise HTTPException(503, "offline")

    monkeypatch.setattr(bharat, "synthesize_greeting", unavailable)
    hit = client.post("/dashboard/api/bharat-greetings/preview", json=body).json()
    assert hit["cache_hit"] and hit["approved"] and hit["id"] == clip["id"]
    assert client.get(hit["audio_url"]).content == wav_bytes(PCM)
    assert (
        client.post(
            "/dashboard/api/bharat-greetings/preview", json={**body, "model_version": "model-v2"}
        ).status_code
        == 503
    )
    assert len(calls) == 1
    monkeypatch.setattr(bharat, "synthesize_greeting", synthesize)
    for variant in [
        {"text": TEXT + " Hello"},
        {"voice": "srinivas"},
        {"locale": "en-IN"},
        {"model_version": "model-v2"},
    ]:
        other = client.post("/dashboard/api/bharat-greetings/preview", json={**body, **variant}).json()
        assert other["id"] != clip["id"] and not other["cache_hit"]
    assert len(calls) == 5


def test_preview_timeout_and_circuit_breaker_do_not_block_event_loop(monkeypatch):
    original = httpx.AsyncClient
    calls = []

    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            calls.append(request)
            await asyncio.sleep(1)
            return httpx.Response(200, content=wav_bytes(PCM))

    settings = SimpleNamespace(
        bharat_url="http://isolated-bharat-timeout",
        bharat_api_key="test",
        bharat_timeout_seconds=0.05,
        bharat_max_concurrency=1,
        bharat_failure_threshold=1,
        bharat_circuit_seconds=30,
    )
    monkeypatch.setattr(bharat, "get_settings", lambda: settings)
    monkeypatch.setattr(bharat.httpx, "AsyncClient", lambda **kwargs: original(transport=Slow(), **kwargs))

    async def scenario():
        background = asyncio.create_task(bharat.synthesize_greeting(TEXT, "bhavana", "te-IN", "v1"))
        await asyncio.sleep(0.005)
        assert not background.done()
        with pytest.raises(HTTPException) as capacity:
            await bharat.synthesize_greeting(TEXT, "bhavana", "te-IN", "v1")
        assert capacity.value.status_code == 503
        with pytest.raises(HTTPException) as timeout:
            await background
        assert timeout.value.status_code == 503
        with pytest.raises(HTTPException) as circuit:
            await bharat.synthesize_greeting(TEXT, "bhavana", "te-IN", "v1")
        assert circuit.value.status_code == 503

    asyncio.run(scenario())
    assert len(calls) == 1


def test_model_drift_is_not_cached(client, monkeypatch):
    login(client)
    original = httpx.AsyncClient

    def reply(request):
        return httpx.Response(
            200,
            content=wav_bytes(PCM),
            headers={"X-Standard-Voice": "bhavana", "X-Model-Version": "different"},
        )

    monkeypatch.setattr(
        bharat,
        "get_settings",
        lambda: SimpleNamespace(bharat_url="http://isolated-model-drift", bharat_api_key="test"),
    )
    monkeypatch.setattr(
        bharat.httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(reply), **kwargs)
    )
    response = client.post(
        "/dashboard/api/bharat-greetings/preview",
        json={"text": TEXT, "voice": "bhavana", "model_version": "pinned"},
    )
    assert response.status_code == 502
    with SessionLocal() as db:
        assert db.query(BharatGreeting).count() == 0


def test_unapproved_greeting_cannot_be_assigned_to_campaign(client, monkeypatch):
    login(client)

    async def synthesize(*args):
        return PCM

    monkeypatch.setattr(bharat, "synthesize_greeting", synthesize)
    clip = client.post(
        "/dashboard/api/bharat-greetings/preview",
        json={"text": TEXT, "voice": "bhavana", "model_version": "v1"},
    ).json()
    employee = client.post("/dashboard/api/employees", json={"name": "Test"}).json()["id"]
    result = client.post(
        "/dashboard/api/campaigns",
        json={
            "name": "Campaign",
            "employee_id": employee,
            "language": "te",
            "greeting": TEXT,
            "bharat_greeting_id": clip["id"],
        },
    )
    assert "error" in result.json()


def test_secondary_transcription_chunks_recording_without_changing_live_flow(monkeypatch):
    requests = []

    async def request(path, **options):
        requests.append((path, options))
        return json.dumps({"status": "transcribed", "text": "secondary"}).encode(), {}

    monkeypatch.setattr(bharat, "_request", request)
    result = asyncio.run(bharat.transcribe_recording(wav_bytes(PCM * 51), "te-IN"))
    assert result == "secondary secondary secondary"
    assert len(requests) == 3 and all(path == "/v1/stt/transcribe" for path, _ in requests)


def test_saved_profiles_use_tenant_credentials_and_pin_the_preview(client, monkeypatch):
    login(client)
    original = httpx.AsyncClient
    rendered_versions = []
    rendered_texts = []
    rendered_tuning = []
    response_version = 2
    requested_version = 2

    def profile(version):
        return {"id": "saved-telugu", "display_name": "Saved Telugu", "version": version,
                "locale": "te-IN", "model_version": "test-model", "source_voice": "bhavana",
                "use_case": "call_agent", "available": True, "is_default": True, "is_custom": True,
                "sample_ready": True, "prosody": {"pace": 1.05}, "pacing": {"pause_ms": 150},
                "style": {"tone": "sweet_call"}}

    def reply(request):
        assert request.headers["Authorization"] == "Bearer tenant-one"
        if request.url.path == "/v1/profiles":
            if request.method == "POST":
                assert json.loads(request.content) == {
                    "source_profile_id": "saved-telugu", "name": "Warm Telugu",
                    "prosody": {"pace": 1.2}, "use_case": "narration",
                }
                return httpx.Response(201, json={**profile(1), "id": "custom-warm", "display_name": "Warm Telugu"})
            return httpx.Response(200, json=[profile(2)])
        if request.url.path == "/v1/profiles/custom-warm":
            assert request.method == "PUT"
            assert json.loads(request.content) == {"expected_version": 1, "style": {"warmth": 2}}
            return httpx.Response(200, json={**profile(2), "id": "custom-warm", "display_name": "Warm Telugu"})
        if request.url.path == "/v1/profiles/saved-telugu":
            return httpx.Response(200, json=profile(int(request.url.params["version"])))
        if request.url.path == "/v1/profiles/saved-telugu/sample":
            assert request.url.params["version"] == "2"
            return httpx.Response(200, content=wav_bytes(PCM), headers={"X-Profile-Version": "2"})
        assert request.method == "POST" and request.url.path == "/v1/tts/standard"
        payload = json.loads(request.content)
        rendered_texts.append(payload.pop("text"))
        overrides = payload.pop("overrides")
        assert payload == {
            "profile_id": "saved-telugu", "language_code": "te-IN", "profile_version": requested_version,
        }
        assert overrides.pop("audio") == {"sample_rate": 8000, "output_format": "wav"}
        rendered_tuning.append(overrides)
        rendered_versions.append(response_version)
        return httpx.Response(200, content=wav_bytes(PCM), headers={
            "X-Profile-ID": "saved-telugu", "X-Profile-Version": str(response_version),
            "X-Model-Version": "test-model",
        })

    monkeypatch.setattr(bharat, "get_settings", lambda: SimpleNamespace(
        bharat_url="http://bharat-profiles.test", bharat_api_key="shared-legacy",
        bharat_profile_api_keys={1: "tenant-one"},
    ))
    monkeypatch.setattr(bharat.httpx, "AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(reply), **kwargs,
    ))
    catalog = client.get("/dashboard/api/bharat-profiles").raise_for_status().json()
    assert catalog[0]["prosody"]["pace"] == 1.05
    sample = client.get("/dashboard/api/bharat-profiles/saved-telugu/sample?version=2")
    assert sample.raise_for_status().content == wav_bytes(PCM)

    endpoint = "/dashboard/api/bharat-greetings/preview"
    body = {"text": TEXT, "profile_id": "saved-telugu", "profile_version": 2, "model_version": "test-model"}
    clip = client.post(endpoint, json=body).raise_for_status().json()
    assert clip["profile"] == {"id": "saved-telugu", "name": "Saved Telugu", "version": 2}
    assert client.post(endpoint, json=body).json()["cache_hit"]
    response_version = 3
    drift = client.post(endpoint, json={**body, "text": TEXT + " Hello"})
    assert drift.status_code == 409
    requested_version = 3
    updated = client.post(endpoint, json={**body, "profile_version": 3}).raise_for_status().json()
    assert updated["id"] != clip["id"] and updated["profile"]["version"] == 3
    assert rendered_versions == [2, 3, 3]
    assert rendered_texts == [TEXT, TEXT + " Hello", TEXT]
    tuning = {"prosody": {"pace": 1.2, "volume": 2}, "pacing": {"pause_ms": 180},
              "style": {"warmth": 2}, "pronunciation_rules": [], "vocabulary_overrides": {"Suma": "Sooma"}}
    tuned_body = {**body, "profile_version": 3, "tuning": tuning}
    tuned = client.post(endpoint, json=tuned_body).raise_for_status().json()
    assert tuned["id"] != updated["id"] and tuned["profile"]["tuning"] == tuning
    assert rendered_tuning == [{}, {}, {}, tuning]
    assert client.post(endpoint, json=tuned_body).json()["cache_hit"]
    assert client.post(endpoint, json={**tuned_body, "tuning": {"prosody": {"pace": 4}}}).status_code == 422
    assert client.post(endpoint, json={**tuned_body, "tuning": {"audio": {"sample_rate": 24000}}}).status_code == 422

    saved = client.post("/dashboard/api/bharat-profiles", json={
        "source_profile_id": "saved-telugu", "source_version": 2,
        "name": "Warm Telugu", "tuning": {"prosody": {"pace": 1.2}}, "use_case": "narration",
    }).raise_for_status().json()
    assert saved["id"] == "custom-warm" and saved["version"] == 1
    revision = client.put("/dashboard/api/bharat-profiles/custom-warm", json={
        "expected_version": 1, "tuning": {"style": {"warmth": 2}},
    }).raise_for_status().json()
    assert revision["version"] == 2

    client.post("/dashboard/api/tenants", json={
        "name": "Unlinked", "email": "other@example.test", "password": "test-only",
    }).raise_for_status()
    client.post("/dashboard/api/auth/login", json={
        "email": "other@example.test", "password": "test-only",
    }).raise_for_status()
    assert client.get("/dashboard/api/bharat-profiles").status_code == 503
    assert client.get("/dashboard/api/bharat-profiles/saved-telugu/sample?version=2").status_code == 503
    assert client.post(endpoint, json=body).status_code == 503
    assert client.get(clip["audio_url"]).status_code == 404
