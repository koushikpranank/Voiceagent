"""Keep a recorded greeting and an optional live conversation on one phone stream."""

import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress

from starlette.websockets import WebSocketDisconnect

from app.streaming.realtime_session import OnEnd, RealtimeSession, Send
from app.streaming.recorded import RecordedAudioSession

log = logging.getLogger(__name__)


class BharatHandoffSession:
    def __init__(self, *, stream_sid: str, send: Send, on_end: OnEnd,
                 connect_live: Callable[[], Awaitable[RealtimeSession | None]],
                 pcm: bytes, filename: str, language: str, greeting_text: str, keypad_only: bool):
        self._stream_sid = stream_sid
        self._send = send
        self._on_end = on_end
        self._connect_live = connect_live
        self._intro = RecordedAudioSession(
            stream_sid=stream_sid, send=send, on_end=on_end, on_yes=self._handoff,
            pcm=pcm, filename=filename, language=language, greeting_text=greeting_text, keypad_only=keypad_only,
        )
        self.realtime: RealtimeSession | None = None
        self.persisted = False
        self._unavailable = False

    @property
    def turns(self) -> list[tuple[str, str]]:
        return self._intro.turns + (self.realtime.turns if self.realtime else [])

    @property
    def actions(self) -> list[str]:
        return self.realtime.actions if self.realtime else self._intro.actions

    @property
    def frames_received(self) -> int:
        return self._intro.frames_received + (self.realtime.frames_received if self.realtime else 0)

    @property
    def recorder(self):
        return self._intro.recorder

    def outcome(self) -> str:
        if self._unavailable:
            return "live_unavailable"
        return self.realtime.outcome() if self.realtime else self._intro.outcome()

    async def start(self) -> None:
        await self._intro.start()

    async def _handoff(self) -> None:
        try:
            self.realtime = await self._connect_live()
            if self.realtime is not None:
                self.realtime.recorder = self.recorder
                await self.realtime.attach(self._stream_sid, self._send, self._on_end)
                return
        except Exception:
            log.exception("Could not connect the live provider after the Bharat greeting")
            if self.realtime is not None:
                await self.realtime.cancel()
        self._unavailable = True
        with suppress(RuntimeError, WebSocketDisconnect):
            await self._on_end()

    async def on_audio(self, frame: bytes) -> None:
        await (self.realtime or self._intro).on_audio(frame)

    async def on_dtmf(self, digit: str) -> None:
        if self.realtime is None:
            await self._intro.on_dtmf(digit)

    async def cancel(self) -> None:
        await self._intro.cancel()
        if self.realtime is not None:
            await self.realtime.cancel()
