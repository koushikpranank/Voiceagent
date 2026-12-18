import asyncio
import hashlib
import io
import json
import math
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

import httpx
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from app.config import get_settings

MAX_WAV_BYTES = 2 * 1024 * 1024
MAX_SAMPLE_BYTES = 8 * 1024 * 1024
MAX_GREETING_SECONDS = 30
PROFILE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_conversion_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bharat-preview")
_conversion_slots = threading.BoundedSemaphore(2)


class Admission:
    def __init__(self, limit, threshold, recovery):
        self.slots = threading.BoundedSemaphore(limit)
        self.lock = threading.Lock()
        self.threshold = threshold
        self.recovery = recovery
        self.failures = 0
        self.open_until = 0.0

    def enter(self):
        with self.lock:
            if time.monotonic() < self.open_until:
                raise HTTPException(503, "Bharat circuit is open; live calls are unaffected.")
            if not self.slots.acquire(blocking=False):
                raise HTTPException(503, "Bharat preview/QA capacity is busy.")

    def finish(self, failed):
        with self.lock:
            if failed:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.open_until = time.monotonic() + self.recovery
            else:
                self.failures = 0
            self.slots.release()


@lru_cache(maxsize=16)
def admission(url, limit, threshold, recovery):
    return Admission(limit, threshold, recovery)


class TuningFields(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Prosody(TuningFields):
    pace: float | None = Field(None, ge=0.8, le=1.5)
    pitch: float | None = Field(None, ge=-4, le=4)
    volume: float | None = Field(None, ge=-12, le=6)


class Pacing(TuningFields):
    pause_ms: int | None = Field(None, ge=60, le=500)
    sentence_gap_ms: int | None = Field(None, ge=60, le=500)
    breath_fillers: int | None = Field(None, ge=0, le=2)


class Style(TuningFields):
    tone: Literal["original", "deep_clear", "sweet_call"] | None = None
    warmth: float | None = Field(None, ge=-6, le=6)
    emphasis: float | None = Field(None, ge=-6, le=6)
    brightness: float | None = Field(None, ge=-6, le=6)
    compression: int | None = Field(None, ge=0, le=100)


class Pronunciation(TuningFields):
    word: str = Field(min_length=1, max_length=60)
    say_as: str = Field(min_length=1, max_length=80)


class ProfileTuning(TuningFields):
    prosody: Prosody | None = None
    pacing: Pacing | None = None
    style: Style | None = None
    pronunciation_rules: list[Pronunciation] | None = Field(None, max_length=24)
    vocabulary_overrides: dict[str, str] | None = Field(None, max_length=24)

    @model_validator(mode="after")
    def validate_vocabulary(self):
        vocabulary = self.vocabulary_overrides or {}
        for word, say_as in vocabulary.items():
            Pronunciation(word=word, say_as=say_as)
        if len(set(vocabulary) | {rule.word for rule in self.pronunciation_rules or []}) > 24:
            raise ValueError("Use at most 24 combined pronunciation and vocabulary rules.")
        return self

    def overrides(self) -> dict:
        return {
            kind: value
            for kind, value in self.model_dump(exclude_none=True).items()
            if value or kind in {"pronunciation_rules", "vocabulary_overrides"}
        }


class VoiceProfile(BaseModel):
    model_config = ConfigDict(protected_namespaces=("model_validate", "model_dump"))

    id: str = Field(pattern=PROFILE_ID_PATTERN)
    display_name: str = Field(min_length=1, max_length=100)
    version: int = Field(ge=1)
    locale: str
    model_version: str = Field(min_length=1, max_length=300)
    source_voice: str = Field(min_length=1, max_length=24)
    use_case: str
    available: bool
    is_default: bool
    is_custom: bool
    sample_ready: bool
    prosody: dict[str, float]
    pacing: dict[str, int | None]
    style: dict[str, str | float]
    pronunciation_rules: list[Pronunciation] = Field(default_factory=list)
    vocabulary_overrides: dict[str, str] = Field(default_factory=dict)


_profile_list = TypeAdapter(list[VoiceProfile])


def profile_api_key(tenant_id: int) -> str:
    key = get_settings().bharat_profile_api_keys.get(tenant_id)
    if not key:
        raise HTTPException(503, "Saved Bharat voices are not linked to this SUMA workspace.")
    return key


def cache_key(text, locale, voice_id, model_version, *, profile_version=None, tuning=None):
    identity = [text.strip(), locale, voice_id, model_version]
    if profile_version is not None:
        identity.extend(["saved-profile", profile_version])
    if tuning:
        identity.append(tuning)
    return hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def _request(path, *, method="POST", api_key=None, params=None, payload=None, files=None,
                   form=None, maximum=MAX_WAV_BYTES):
    settings = get_settings()
    key = settings.bharat_api_key if api_key is None else api_key
    base = settings.bharat_url.rstrip("/")
    parts = urlsplit(base)
    if (
        not base
        or not key
        or parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.query
        or parts.fragment
        or parts.username
    ):
        raise HTTPException(503, "Configure a private VA_BHARAT_URL and VA_BHARAT_API_KEY.")
    if base == getattr(settings, "public_url", "").rstrip("/"):
        raise HTTPException(503, "Bharat must use a separate service URL.")
    gate = admission(
        base,
        getattr(settings, "bharat_max_concurrency", 2),
        getattr(settings, "bharat_failure_threshold", 3),
        getattr(settings, "bharat_circuit_seconds", 30),
    )
    timeout = getattr(settings, "bharat_timeout_seconds", 5)
    gate.enter()
    failed = True
    try:
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=min(0.5, timeout), pool=0.1),
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
                trust_env=False,
                follow_redirects=False,
            ) as client:
                async with client.stream(
                    method,
                    f"{base}{path}",
                    headers={"Authorization": f"Bearer {key}"},
                    params=params,
                    json=payload,
                    files=files,
                    data=form,
                ) as response:
                    if response.status_code == 403 and api_key is not None:
                        failed = False
                        raise HTTPException(403, "The linked Bharat key lacks permission for this action.")
                    if response.status_code == 422:
                        failed = False
                        raise HTTPException(422, "Bharat rejected the text or voice settings. Check pronunciation and vocabulary spellings.")
                    if response.status_code in (404, 409) and api_key is not None:
                        failed = False
                        detail = "Bharat profile or sample is unavailable." if response.status_code == 404 else "The saved Bharat voice is unavailable or has changed. Refresh the voice list."
                        raise HTTPException(response.status_code, detail)
                    if response.status_code in (429, 503):
                        raise HTTPException(503, "Bharat is busy or unavailable.")
                    response.raise_for_status()
                    content = bytearray()
                    async for chunk in response.aiter_bytes():
                        content.extend(chunk)
                        if len(content) > maximum:
                            raise ValueError("Bharat response exceeds its limit")
                    failed = False
                    return bytes(content), response.headers
    except (TimeoutError, httpx.RequestError):
        raise HTTPException(
            503, "Bharat timed out or is unavailable; dialing and live calls remain independent."
        ) from None
    except (httpx.HTTPStatusError, ValueError):
        raise HTTPException(502, "Bharat returned an invalid response.") from None
    finally:
        gate.finish(failed)


def _phone_audio(raw):
    from scipy.signal import resample_poly

    with wave.open(io.BytesIO(raw)) as audio:
        rate, channels, width = audio.getframerate(), audio.getnchannels(), audio.getsampwidth()
        duration = audio.getnframes() / rate
        if not 0 < duration <= MAX_GREETING_SECONDS:
            raise HTTPException(422, "Shorten the greeting to 30 seconds or less.")
        if channels not in (1, 2) or width != 2 or not 8000 <= rate <= 48000:
            raise ValueError("Unsupported WAV format")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        if len(samples) != audio.getnframes() * channels:
            raise ValueError("Truncated WAV")
    samples = samples.reshape(-1, channels).mean(axis=1)
    divisor = math.gcd(rate, 8000)
    if rate != 8000:
        samples = resample_poly(samples, 8000 // divisor, rate // divisor)
    if not np.isfinite(samples).all():
        raise ValueError("Invalid samples")
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


async def synthesize_greeting(text, voice, locale="te-IN", model_version=""):
    raw, headers = await _request(
        "/v1/tts/standard",
        payload={
            "text": text,
            "voice": voice,
            "language_code": locale,
            "mood": "off",
            "delivery": "natural",
        },
    )
    if headers.get("X-Standard-Voice") != voice or (
        model_version and headers.get("X-Model-Version") != model_version
    ):
        raise HTTPException(502, "Bharat voice or model version changed; preview was not cached.")
    return await _convert_wav(raw)


async def list_profiles(api_key: str) -> list[VoiceProfile]:
    raw, _ = await _request("/v1/profiles", method="GET", api_key=api_key)
    try:
        return _profile_list.validate_json(raw)
    except ValidationError:
        raise HTTPException(502, "Bharat returned an invalid saved-voice catalog.") from None


async def get_profile(profile_id: str, version: int, api_key: str) -> VoiceProfile:
    raw, _ = await _request(f"/v1/profiles/{profile_id}", method="GET", api_key=api_key,
                           params={"version": version})
    try:
        profile = VoiceProfile.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(502, "Bharat returned invalid saved-voice settings.") from None
    if profile.id != profile_id or profile.version != version or not profile.available:
        raise HTTPException(409, "The selected Bharat voice version is unavailable. Refresh the voice list.")
    return profile


async def profile_sample(profile_id: str, version: int, api_key: str) -> bytes:
    raw, headers = await _request(f"/v1/profiles/{profile_id}/sample", method="GET", api_key=api_key,
                                  params={"version": version}, maximum=MAX_SAMPLE_BYTES)
    if not raw.startswith(b"RIFF") or headers.get("X-Profile-Version") != str(version):
        raise HTTPException(502, "Bharat returned an invalid sample for the selected version.")
    return raw


async def save_profile(api_key: str, *, profile_id: str | None, payload: dict) -> VoiceProfile:
    path = f"/v1/profiles/{profile_id}" if profile_id else "/v1/profiles"
    raw, _ = await _request(path, method="PUT" if profile_id else "POST", api_key=api_key, payload=payload)
    try:
        return VoiceProfile.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(502, "Bharat returned invalid saved-voice settings.") from None


async def synthesize_profile(text: str, profile: VoiceProfile, api_key: str, tuning: dict | None = None) -> bytes:
    raw, headers = await _request("/v1/tts/standard", api_key=api_key, payload={
        "text": text,
        "profile_id": profile.id,
        "profile_version": profile.version,
        "language_code": profile.locale,
        "overrides": {**(tuning or {}), "audio": {"sample_rate": 8000, "output_format": "wav"}},
    })
    if (headers.get("X-Profile-ID") != profile.id
            or headers.get("X-Profile-Version") != str(profile.version)
            or headers.get("X-Model-Version") != profile.model_version):
        raise HTTPException(409, "Bharat changed this profile while generating audio. Refresh the voice list.")
    return await _convert_wav(raw)


async def _convert_wav(raw: bytes) -> bytes:
    if not _conversion_slots.acquire(blocking=False):
        raise HTTPException(503, "Bharat audio conversion is busy.")
    future = _conversion_pool.submit(_phone_audio, raw)
    future.add_done_callback(lambda _: _conversion_slots.release())
    try:
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), 3)
    except TimeoutError:
        raise HTTPException(503, "Bharat audio conversion timed out.") from None
    except (ValueError, EOFError, wave.Error):
        raise HTTPException(502, "Bharat did not return playable audio.") from None


async def transcribe_recording(raw, locale):
    texts = []
    with wave.open(io.BytesIO(raw)) as recording:
        rate, channels, width = recording.getframerate(), recording.getnchannels(), recording.getsampwidth()
        while frames := recording.readframes(25 * rate):
            chunk = io.BytesIO()
            with wave.open(chunk, "wb") as target:
                target.setnchannels(channels)
                target.setsampwidth(width)
                target.setframerate(rate)
                target.writeframes(frames)
            result, _ = await _request(
                "/v1/stt/transcribe",
                files={"file": ("postcall.wav", chunk.getvalue(), "audio/wav")},
                form={"language_code": locale},
                maximum=256 * 1024,
            )
            data = json.loads(result)
            if data.get("status") != "transcribed" or not isinstance(data.get("text"), str):
                raise ValueError("Secondary transcription was not completed")
            texts.append(data["text"])
    return " ".join(texts)
