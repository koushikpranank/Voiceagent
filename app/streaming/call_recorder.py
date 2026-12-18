import io
import os
import wave
from pathlib import Path

import numpy as np

RATE = 8000
_BYTES_PER_SECOND = RATE * 2
MAX_SECONDS = 60 * 60


class CallRecorder:
    def __init__(self) -> None:
        self._start: float | None = None
        self._caller = bytearray()
        self._agent = bytearray()

    def start(self, now: float) -> None:
        if self._start is None:
            self._start = now

    def caller(self, frame: bytes) -> None:
        if self._start is not None and len(self._caller) < MAX_SECONDS * _BYTES_PER_SECOND:
            self._caller += frame

    def agent(self, pcm: bytes, start: float) -> None:
        if self._start is None:
            return
        offset = self._offset(start)
        if offset > MAX_SECONDS * _BYTES_PER_SECOND:
            return
        if len(self._agent) < offset:
            self._agent += bytes(offset - len(self._agent))
        self._agent += pcm

    def cut_agent(self, at: float) -> None:
        if self._start is not None:
            del self._agent[self._offset(at) :]

    def has_audio(self) -> bool:
        return bool(self._caller or self._agent)

    def wav(self) -> bytes:
        caller = np.frombuffer(bytes(self._caller[: len(self._caller) // 2 * 2]), dtype="<i2").astype(
            np.int32
        )
        agent = np.frombuffer(bytes(self._agent[: len(self._agent) // 2 * 2]), dtype="<i2").astype(np.int32)
        mixed = np.zeros(max(len(caller), len(agent)), dtype=np.int32)
        mixed[: len(caller)] += caller
        mixed[: len(agent)] += agent
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(np.clip(mixed, -32768, 32767).astype("<i2").tobytes())
        return buf.getvalue()

    def _offset(self, moment: float) -> int:
        return max(0, int((moment - self._start) * RATE)) * 2


def recordings_dir() -> Path | None:
    folder = os.environ.get("VA_RECORDINGS_DIR", "").strip()
    return Path(folder) if folder else None


def recorder_from_env() -> CallRecorder | None:
    from app.services.recording_store import recording_store

    return CallRecorder() if recording_store() else None


def save_recording(
    call_id: int, recorder: CallRecorder | None, *, tenant_id: int | None = None
) -> str | None:
    from app.services.recording_store import recording_store

    store = recording_store()
    if store is None or recorder is None or not recorder.has_audio():
        return None
    name = f"call_{int(call_id)}.wav"
    if tenant_id is not None:
        name = f"tenant_{int(tenant_id)}/{name}"
    store.put(name, recorder.wav())
    return name


def recording_path(name: str | None) -> Path | None:
    from app.services.recording_store import LocalRecordingStore, recording_store

    store = recording_store()
    path = store.path(name) if isinstance(store, LocalRecordingStore) else None
    return path if path and path.is_file() else None


def recording_response(name, call_id):
    from fastapi import HTTPException

    from app.services.recording_store import recording_store, valid_key

    if not valid_key(name):
        raise HTTPException(404, "No recording for this call")
    store = recording_store()
    if store is None:
        raise HTTPException(404, "No recording for this call")
    return store.response(name, f"call_{int(call_id)}.wav")


def recording_url(call) -> str | None:
    from app.services.recording_store import valid_key

    return f"/dashboard/api/calls/{call.id}/recording" if valid_key(call.recording_file) else None
