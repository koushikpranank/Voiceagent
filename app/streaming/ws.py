import asyncio
import base64
import hashlib
import hmac
import os
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import get_settings
from app.db import SessionLocal
from app.models import AIEmployee, BharatGreeting, Call, CallStatus, CallTurn, Lead, LeadStatus
from app.services.call_engine import CallResult, finalize_call
from app.services.postcall import submit_recording
from app.streaming import factory
from app.streaming.audio import FRAME_MS
from app.streaming.gemini_live_session import GEMINI_MODEL, GeminiLiveSession
from app.streaming.handoff import BharatHandoffSession
from app.streaming.memory import load_memory, memory_to_prompt, update_memory
from app.streaming.protocol import parse_event
from app.streaming.realtime_session import MODEL, MODEL_BY_TIER, RealtimeSession, call_details, persona
from app.streaming.recorded import BHARAT_HANDOFF_MODE, RecordedAudioSession, _to_pcm_8k
from app.streaming.session import StreamSession, pop_sentences

router = APIRouter()
VoiceSession = StreamSession | RealtimeSession | RecordedAudioSession | BharatHandoffSession

DEFAULT_TIMEZONE = "Asia/Kolkata"

_call_modes: dict[int, str] = {}
_call_lead_ids: dict[int, int | None] = {}

_prepared: dict[int, asyncio.Task] = {}
PREPARED_TTL_SECONDS = 45


def set_call_mode(call_id: int, mode: str) -> None:
    _call_modes[call_id] = mode


def stream_token(call_id: int) -> str:
    key = get_settings().stream_secret.encode()
    return hmac.new(key, str(call_id).encode(), hashlib.sha256).hexdigest()


@dataclass
class CallContext:
    employee: AIEmployee
    extras: dict
    mode: str
    greeting: str
    caller_name: str = ""
    caller_notes: str = ""
    timezone: str = DEFAULT_TIMEZONE
    agent_mode: str = "ai_agent"
    lead_id: int | None = None
    memory_context: str = ""
    bharat_greeting: BharatGreeting | None = None


def _load_context(call_id: int) -> CallContext | None:
    from app.models import AppSetting

    with SessionLocal() as db:
        call = db.get(Call, call_id)
        if call is None:
            return None
        employee = db.get(AIEmployee, call.employee_id)
        row = db.get(AppSetting, f"t{employee.tenant_id}:employee_extras")
        all_extras = row.value if row else {}
        extras = all_extras.get(str(employee.id), {}) if isinstance(all_extras, dict) else {}
        fields = call.captured_fields or {}
        clip = None
        if (clip_id := fields.get("bharat_greeting_id")) is not None:
            clip = db.get(BharatGreeting, clip_id)
            if clip is None or clip.tenant_id != call.tenant_id or not clip.approved:
                raise RuntimeError("Saved campaign audio is unavailable")
        lead = db.get(Lead, call.lead_id) if call.lead_id else None
        org = db.get(AppSetting, f"t{employee.tenant_id}:org")
        org_settings = org.value if org and isinstance(org.value, dict) else {}
        lead_id = lead.id if lead else None
        mem = load_memory(lead_id)
        return CallContext(
            employee=employee,
            extras=extras,
            mode=_call_modes.get(call_id, fields.get("mode", "ai_agent")),
            greeting=fields.get("greeting", "") or extras.get("greeting", ""),
            caller_name=str((lead.name if lead else "") or fields.get("name") or ""),
            caller_notes=str(
                ((lead.metadata_json or {}).get("notes") if lead else "") or fields.get("notes") or ""
            ),
            timezone=str(org_settings.get("timezone") or DEFAULT_TIMEZONE),
            agent_mode=str(extras.get("agent_mode") or "ai_agent"),
            lead_id=lead_id,
            memory_context=memory_to_prompt(mem),
            bharat_greeting=clip,
        )


def _caller_line(caller_name: str) -> list[str]:
    name = " ".join(caller_name.split())
    return [f"You are speaking with {name}. Use their name respectfully now and then."] if name else []


def _local_time(timezone: str) -> datetime:
    try:
        return datetime.now(ZoneInfo(timezone))
    except Exception:
        return datetime.now(ZoneInfo(DEFAULT_TIMEZONE))


def _number(value, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _persona_settings(ctx: CallContext) -> dict:
    return {
        "name": ctx.employee.name or "",
        "speaking_style": str(ctx.extras.get("speaking_style") or "humanized"),
        "creativity": _number(ctx.extras.get("temperature"), 0.85),
        "language_style": str(ctx.extras.get("language_style") or "natural_mix"),
    }


def _start_realtime(ctx: CallContext | None, engine: str | None = None) -> RealtimeSession | None:
    if ctx is None:
        return None
    tier = ctx.employee.voice_tier.value
    if ctx.mode == BHARAT_HANDOFF_MODE and tier == "voice_clone":
        tier = "standard"
    if not factory.use_realtime(tier, ctx.mode):
        return None
    call = {
        "script": ctx.employee.script,
        "language": ctx.employee.language,
        "greeting": ctx.greeting,
        "voice_gender": ctx.extras.get("voice_gender", "female"),
        "speech_rate": _number(ctx.extras.get("speech_rate"), 1.0),
        "caller_name": ctx.caller_name,
        "caller_notes": ctx.caller_notes,
        "local_time": _local_time(ctx.timezone),
        "memory_context": ctx.memory_context,
        **_persona_settings(ctx),
    }
    if ctx.mode == BHARAT_HANDOFF_MODE and ctx.bharat_greeting is not None:
        call.update(language="te", greeting="", prerecorded_greeting=ctx.bharat_greeting.text)
    if (engine or factory.voice_engine()) == "gemini":
        session = GeminiLiveSession(api_key=os.getenv("GEMINI_API_KEY", ""), model=GEMINI_MODEL, **call)
    else:
        model = MODEL_BY_TIER.get(tier, MODEL)
        session = RealtimeSession(api_key=os.environ["OPENAI_API_KEY"], model=model, **call)
    session.connect()
    return session


async def _wait_for_realtime(session: RealtimeSession) -> bool:
    ready = False
    try:
        ready = await session.wait_ready(timeout=4.0)
        return ready
    finally:
        if not ready:
            await session.cancel()


async def _select_ready_realtime(
    initial: RealtimeSession | None,
    fallback: Callable[[], RealtimeSession | None],
) -> RealtimeSession | None:
    if initial is None:
        return None
    if await _wait_for_realtime(initial):
        return initial
    if isinstance(initial, GeminiLiveSession) and os.getenv("OPENAI_API_KEY"):
        print("[WS] Gemini unavailable; retrying the call on OpenAI Realtime")
        alternate = fallback()
        if alternate is not None and await _wait_for_realtime(alternate):
            return alternate
    return None


def _classic_script(ctx: CallContext) -> str:
    persona_settings = {k: v for k, v in _persona_settings(ctx).items() if k != "language_style"}
    return "\n\n".join(
        part
        for part in (
            ctx.employee.script,
            call_details(ctx.caller_name, ctx.caller_notes, _local_time(ctx.timezone)),
            "\n".join(persona(**persona_settings) + _caller_line(ctx.caller_name)),
            ctx.memory_context,
        )
        if part
    )


async def _prepare_classic(ctx: CallContext) -> dict:
    stt, llm, tts = factory.build_providers(ctx.employee, extras=ctx.extras)
    text = ctx.greeting.strip()
    if not text:
        written = ""
        async for item in llm.stream_reply(_classic_script(ctx), [], ""):
            if isinstance(item, str):
                written += item
        sentences, rest = pop_sentences(written + " ")
        text = (sentences[0] if sentences else rest).strip()
    pcm = await tts.synthesize(text, ctx.employee.language, ctx.employee.voice_tier.value) if text else b""
    print(f"[WS] opening line ready before pickup: {text!r}")
    return {"type": "classic", "ctx": ctx, "providers": (stt, llm, tts), "opening": (text, pcm)}


def _stream_session(
    ctx: CallContext, stream_sid: str, send, end, providers=None, opening=None
) -> StreamSession:
    stt, llm, tts = providers or factory.build_providers(ctx.employee, extras=ctx.extras)
    return StreamSession(
        stt=stt,
        llm=llm,
        tts=tts,
        script=_classic_script(ctx),
        language=ctx.employee.language,
        voice_tier=ctx.employee.voice_tier.value,
        stream_sid=stream_sid,
        send=send,
        on_end=end,
        mode=ctx.mode,
        greeting=ctx.greeting,
        opening=opening,
    )


def _bharat_audio(clip: BharatGreeting) -> dict:
    return {
        "pcm": clip.pcm,
        "filename": f"bharat-{clip.voice}.wav",
        "language": "te",
        "greeting_text": clip.text,
        "keypad_only": True,
    }


def _bharat_session(
    ctx: CallContext, stream_sid: str, send, end
) -> RecordedAudioSession | BharatHandoffSession:
    clip = ctx.bharat_greeting
    if clip is None:
        raise RuntimeError("Saved campaign audio is unavailable")
    audio = _bharat_audio(clip)
    if ctx.mode == BHARAT_HANDOFF_MODE:

        async def connect_live() -> RealtimeSession | None:
            return await _select_ready_realtime(
                _start_realtime(ctx), lambda: _start_realtime(ctx, engine="openai")
            )

        return BharatHandoffSession(
            stream_sid=stream_sid, send=send, on_end=end, connect_live=connect_live, **audio
        )
    return RecordedAudioSession(stream_sid=stream_sid, send=send, on_end=end, **audio)


def prepare_call(call_id: int) -> None:
    if call_id in _prepared:
        return

    async def prepare() -> RealtimeSession | dict | None:
        ctx = await asyncio.to_thread(_load_context, call_id)
        if ctx is not None:
            _call_lead_ids[call_id] = ctx.lead_id
            if ctx.bharat_greeting is not None:
                return {"type": "bharat", "ctx": ctx}
        if ctx is not None and ctx.agent_mode == "recorded_audio":
            audio = ctx.extras.get("audio_greeting")
            if audio and audio.get("data"):
                raw = base64.b64decode(audio["data"])
                pcm = await asyncio.to_thread(_to_pcm_8k, raw, audio.get("content_type", "audio/mpeg"))
                print(f"[WS] prepared recorded audio: {len(pcm)} bytes PCM")
                return {
                    "type": "recorded",
                    "pcm": pcm,
                    "filename": audio.get("filename", "greeting.mp3"),
                    "language": ctx.employee.language,
                }
            return None
        realtime = _start_realtime(ctx)
        if realtime is not None or ctx is None or ctx.mode == "broadcast":
            return realtime
        try:
            return await _prepare_classic(ctx)
        except Exception as e:
            print(
                f"[WS] could not prepare the opening line ({type(e).__name__}: {e}); it will be made on pickup"
            )
            return None

    task = asyncio.create_task(prepare())
    _prepared[call_id] = task
    asyncio.get_running_loop().call_later(PREPARED_TTL_SECONDS, _discard_unclaimed, call_id, task)


def discard_prepared(call_id: int) -> None:
    task = _prepared.get(call_id)
    if task is not None:
        _discard_unclaimed(call_id, task)


def _discard_unclaimed(call_id: int, task: asyncio.Task) -> None:
    if _prepared.get(call_id) is not task:
        return
    del _prepared[call_id]

    async def close() -> None:
        result = await task
        if isinstance(result, RealtimeSession):
            await result.cancel()
            print(f"[Cost] call {call_id} not answered, greeting only: {result.usage_report()}")

    asyncio.create_task(close())


@router.websocket("/v1/stream/{call_id}")
async def media_stream(websocket: WebSocket, call_id: int, token: str = ""):
    if not hmac.compare_digest(stream_token(call_id), token):
        await websocket.close(code=4401)
        return
    await websocket.accept()

    session: VoiceSession | None = None
    try:
        while True:
            raw = await websocket.receive_text()
            event = parse_event(raw)
            if session is None and event.kind != "start":
                print(f"[WS] pre-session event: {event.kind}")
            if event.kind == "start" and session is None:
                print(
                    f"[WS] START event, stream_sid={event.stream_sid}, raw_start={event.raw.get('start', {})}"
                )
                session = await _open_session(call_id, event.stream_sid or "", websocket)
            elif event.kind == "media" and session is not None and event.audio:
                await session.on_audio(event.audio)
            elif event.kind == "dtmf":
                print(f"[WS] keypress {event.digit!r}: {event.raw}")
                if session is not None and hasattr(session, "on_dtmf"):
                    await session.on_dtmf(event.digit)
            elif event.kind == "stop":
                break
    except WebSocketDisconnect:
        return
    except RuntimeError as error:
        print(f"[WS] call {call_id} stream stopped: {error}")
        return
    finally:
        _call_modes.pop(call_id, None)
        if session is not None:
            await session.cancel()
        await asyncio.to_thread(_persist, call_id, session)
        _call_lead_ids.pop(call_id, None)

    with suppress(RuntimeError, WebSocketDisconnect):
        await websocket.close()


async def _open_session(call_id: int, stream_sid: str, websocket: WebSocket) -> VoiceSession:
    holder: dict[str, VoiceSession] = {}

    async def send(message: str) -> None:
        await websocket.send_text(message)

    async def end() -> None:
        current = holder["session"]
        await asyncio.to_thread(_persist, call_id, current, enqueue_recording=False)
        current.recording_ready = threading.Event()
        _queue_recording(call_id, current)
        try:
            await websocket.close()
        finally:
            current.recording_ready.set()

    prepared = _prepared.pop(call_id, None)
    result = await prepared if prepared is not None else None

    if isinstance(result, dict) and result.get("type") == "bharat":
        session = _bharat_session(result["ctx"], stream_sid, send, end)
        holder["session"] = session
        await session.start()
        return session

    if isinstance(result, dict) and result.get("type") == "recorded":
        print(f"[WS] recorded_audio mode (prepared) — playing {result['filename']}")
        session = RecordedAudioSession(
            pcm=result["pcm"],
            filename=result["filename"],
            language=result.get("language", "te"),
            stream_sid=stream_sid,
            send=send,
            on_end=end,
        )
        holder["session"] = session
        await session.start()
        return session

    if isinstance(result, dict) and result.get("type") == "classic":
        session = _stream_session(
            result["ctx"], stream_sid, send, end, result["providers"], result["opening"]
        )
        holder["session"] = session
        await session.start()
        return session

    realtime = result if isinstance(result, RealtimeSession) else None

    ctx: CallContext | None = None
    if realtime is None:
        ctx = _load_context(call_id)
        if ctx is not None:
            _call_lead_ids[call_id] = ctx.lead_id
            if ctx.bharat_greeting is not None:
                session = _bharat_session(ctx, stream_sid, send, end)
                holder["session"] = session
                await session.start()
                return session
        if ctx is not None and ctx.agent_mode == "recorded_audio":
            audio = ctx.extras.get("audio_greeting")
            if audio and audio.get("data"):
                print(f"[WS] recorded_audio mode (inline) — playing {audio.get('filename', 'audio')}")
                session = RecordedAudioSession(
                    audio_b64=audio["data"],
                    content_type=audio.get("content_type", "audio/mpeg"),
                    filename=audio.get("filename", "greeting.mp3"),
                    language=ctx.employee.language,
                    stream_sid=stream_sid,
                    send=send,
                    on_end=end,
                )
                holder["session"] = session
                await session.start()
                return session
            print("[WS] recorded_audio mode but no audio file — falling back to AI")
        realtime = _start_realtime(ctx)

    if realtime is not None:
        ready = await _select_ready_realtime(
            realtime, lambda: _start_realtime(ctx or _load_context(call_id), engine="openai")
        )
        if ready is not None:
            holder["session"] = ready
            await ready.attach(stream_sid, send, end)
            return ready
        print("[WS] realtime voice unavailable, falling back to the STT/LLM/TTS pipeline")

    ctx = ctx or _load_context(call_id)
    if ctx is None:
        raise RuntimeError(f"unknown call {call_id}")
    session = _stream_session(ctx, stream_sid, send, end)
    holder["session"] = session
    await session.start()
    return session


def _persist(call_id: int, session: VoiceSession | None, *, enqueue_recording=True) -> None:
    if session is not None and session.persisted:
        if enqueue_recording:
            _queue_recording(call_id, session)
        return
    with SessionLocal() as db:
        call = db.get(Call, call_id)
        if call is None:
            return
        if session is None:
            call.status = CallStatus.FAILED
            call.outcome = call.outcome or "stream_failed"
            call.summary = call.summary or "Voice session failed before startup"
            lead = db.get(Lead, call.lead_id) if call.lead_id else None
            if lead and lead.status == LeadStatus.CALLING:
                lead.status = LeadStatus.FAILED
            db.commit()
            return

        for role, text in session.turns:
            db.add(CallTurn(call_id=call.id, role=role, text=text))

        lead = db.get(Lead, call.lead_id) if call.lead_id else None
        employee = db.get(AIEmployee, call.employee_id)
        summary = f"{len(session.turns)} turns; outcome={session.outcome()}"
        live = session.realtime if isinstance(session, BharatHandoffSession) else session
        if isinstance(live, RealtimeSession):
            print(f"[Cost] call {call_id} {live.usage_report()}")
            cost = live.cost_usd()
            if cost is not None:
                provider = "Gemini" if isinstance(live, GeminiLiveSession) else "OpenAI"
                summary += f"; {provider} ${cost:.4f}"
        appointment_at = live.appointment_at() if isinstance(live, RealtimeSession) else None
        result = CallResult(
            outcome=session.outcome(), summary=summary, actions=session.actions, appointment_at=appointment_at
        )
        connected_seconds = session.frames_received * FRAME_MS // 1000
        finalize_call(
            db, call, employee, lead, result, connected_seconds=connected_seconds, now=datetime.utcnow()
        )
        db.commit()
        if session is not None:
            session.persisted = True
            locale = (
                {"te": "te-IN", "hi": "hi-IN", "en": "en-IN"}.get(employee.language, "te-IN")
                if employee
                else "te-IN"
            )
            session.postcall_context = (call.id, call.tenant_id, locale)

    if enqueue_recording:
        _queue_recording(call_id, session)

    lead_id = _call_lead_ids.pop(call_id, None)
    if session is not None and lead_id and session.turns:
        try:
            update_memory(lead_id, session.turns, session.outcome())
        except Exception as e:
            print(f"[WS] memory update error: {e}")


def _queue_recording(call_id, session):
    if session is None or getattr(session, "recording_submitted", False):
        return
    context = getattr(session, "postcall_context", None)
    if context is None:
        return
    session.recording_submitted = True
    call_id, tenant_id, locale = context
    submit_recording(
        call_id,
        tenant_id,
        getattr(session, "recorder", None),
        locale,
        ready=getattr(session, "recording_ready", None),
    )
