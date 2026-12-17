"""Generate an approved campaign asset with the private Bharat Voice AI API."""

import asyncio
import io
import subprocess
import wave

import httpx
from fastapi import HTTPException

from app.config import get_settings
from app.streaming.recorded import _to_pcm_8k

MAX_WAV_BYTES = 2 * 1024 * 1024
MAX_GREETING_SECONDS = 30


async def synthesize_greeting(text: str, voice: str) -> bytes:
    settings = get_settings()
    if not settings.bharat_url or not settings.bharat_api_key:
        raise HTTPException(503, "Bharat Voice AI is not configured on this server.")

    wav = bytearray()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=3), trust_env=False) as client:
            async with client.stream(
                "POST", f"{settings.bharat_url.rstrip('/')}/v1/tts/standard",
                headers={"Authorization": f"Bearer {settings.bharat_api_key}"},
                json={"text": text, "voice": voice, "language_code": "te-IN", "mood": "off"},
            ) as response:
                if response.status_code == 429:
                    raise HTTPException(503, "Bharat Voice AI is busy. Try again shortly.")
                if response.status_code == 422:
                    raise HTTPException(422, "Bharat could not generate this greeting. Check the text and try again.")
                response.raise_for_status()
                if response.headers.get("X-Standard-Voice") != voice:
                    raise ValueError("Unexpected voice")
                async for chunk in response.aiter_bytes():
                    wav.extend(chunk)
                    if len(wav) > MAX_WAV_BYTES:
                        raise ValueError("WAV exceeds size limit")

        with wave.open(io.BytesIO(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if duration > MAX_GREETING_SECONDS:
            raise HTTPException(422, f"Shorten the greeting to {MAX_GREETING_SECONDS} seconds or less.")
        pcm = await asyncio.to_thread(_to_pcm_8k, bytes(wav), "audio/wav")
        if not pcm or len(pcm) > MAX_GREETING_SECONDS * 8000 * 2:
            raise ValueError("Invalid phone audio")
        return pcm
    except httpx.RequestError:
        raise HTTPException(503, "Could not reach Bharat Voice AI. Check that it is running and try again.") from None
    except (httpx.HTTPStatusError, ValueError, EOFError, wave.Error, RuntimeError, OSError, subprocess.TimeoutExpired):
        raise HTTPException(502, "Bharat Voice AI did not return playable audio.") from None
