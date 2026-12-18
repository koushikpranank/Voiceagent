from __future__ import annotations

import base64
import io
import os
import secrets
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import extract, func
from sqlalchemy.exc import IntegrityError

from app.db import SessionLocal
from app.models import (
    ActivityLog,
    AIEmployee,
    Appointment,
    AppointmentStatus,
    AppSetting,
    BharatGreeting,
    Call,
    CallStatus,
    CallTurn,
    Campaign,
    CampaignStatus,
    ContactList,
    ConversationFlow,
    KnowledgeDoc,
    Lead,
    LeadStatus,
    TeamMember,
    WebhookEndpoint,
)
from app.providers import bharat
from app.services.dial_queue import capacity_used, reserve, send_reserved, tenant_lock
from app.streaming.call_recorder import recording_url
from app.streaming.recorded import BHARAT_HANDOFF_MODE

ops = APIRouter(prefix="/dashboard", tags=["dashboard-ops"])

_playground: dict[str, list[dict[str, str]]] = {}
_campaigns_paused: dict[int, bool] = {}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).isoformat()


def _require_tid(request: Request) -> int:
    from app.auth import require_tenant_id

    return require_tenant_id(request)


def _log(db, tid: int, action: str, detail: str = "", actor: str = "system") -> None:
    db.add(ActivityLog(tenant_id=tid, actor=actor, action=action, detail=detail))


def _first_emp(db, tid: int) -> AIEmployee | None:
    return db.query(AIEmployee).filter(AIEmployee.tenant_id == tid).order_by(AIEmployee.id.asc()).first()


def _setting(db, key: str, default: dict | None = None) -> dict:
    row = db.get(AppSetting, key)
    if row and isinstance(row.value, dict):
        return row.value
    return default or {}


def _put_setting(db, key: str, value: dict) -> None:
    row = db.get(AppSetting, key)
    if row:
        row.value = value
    else:
        db.add(AppSetting(key=key, value=value))


def _tenant_setting_key(tid: int, name: str) -> str:
    return f"t{tid}:{name}"


def _campaign_progress(db, campaign: Campaign, tid: int) -> dict:
    q = db.query(Lead).filter(Lead.tenant_id == tid)
    if campaign.contact_list_id:
        q = q.filter(Lead.source == f"list:{campaign.contact_list_id}")
    elif campaign.id:
        q = q.filter((Lead.campaign_id == campaign.id) | (Lead.source == f"campaign:{campaign.id}"))
    total = q.count()
    done = q.filter(Lead.status.in_([LeadStatus.DONE, LeadStatus.FAILED])).count()
    answered = (
        db.query(Call)
        .filter(
            Call.tenant_id == tid, Call.status == CallStatus.COMPLETED, Call.outcome == "appointment_booked"
        )
        .count()
        if total == 0
        else db.query(Call)
        .join(Lead, Call.lead_id == Lead.id, isouter=True)
        .filter(Call.tenant_id == tid, Call.status == CallStatus.COMPLETED)
        .filter((Lead.campaign_id == campaign.id) | (Lead.source == f"list:{campaign.contact_list_id or 0}"))
        .count()
    )
    booked = (
        db.query(Appointment)
        .filter(Appointment.tenant_id == tid, Appointment.campaign_id == campaign.id)
        .count()
    )
    pct = int(round((done / total) * 100)) if total else 0
    return {"contacts": total, "progress": pct, "answered": answered, "booked": booked}


def _serialize_campaign(db, c: Campaign, tid: int | None = None) -> dict:
    _tid = tid if tid is not None else c.tenant_id
    emp = db.get(AIEmployee, c.employee_id) if c.employee_id else _first_emp(db, _tid)
    stats = _campaign_progress(db, c, _tid)
    return {
        "id": c.id,
        "name": c.name,
        "code": f"CMP-{c.created_at.year if c.created_at else 2026}-{c.id:03d}",
        "status": c.status.value,
        "agent": emp.name if emp else "Suma Telugu",
        "employee_id": c.employee_id,
        "contact_list_id": c.contact_list_id,
        "objective": c.objective,
        "language": c.language,
        "region": c.region,
        "greeting": c.greeting,
        "objections": c.objections or [],
        "concurrency": min(5, c.concurrency or 5),
        "window_start": c.window_start,
        "window_end": c.window_end,
        "max_retries": c.max_retries,
        "retry_interval_hours": c.retry_interval_hours,
        "config": c.config or {},
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "launched_at": c.launched_at.isoformat() if c.launched_at else None,
        **stats,
    }


def _serialize_call(db, c: Call, include_turns: bool = False) -> dict:
    lead = db.get(Lead, c.lead_id) if c.lead_id else None
    emp = db.get(AIEmployee, c.employee_id) if c.employee_id else None
    cf = c.captured_fields or {}
    duration = c.billed_seconds or 0
    if c.started_at and not c.ended_at and c.status in (CallStatus.DIALING, CallStatus.CONNECTED):
        started = c.started_at
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        duration = int((_now() - started).total_seconds())
    item = {
        "id": c.id,
        "phone": lead.phone_e164 if lead else cf.get("phone", "—"),
        "name": lead.name if lead else cf.get("name", "—"),
        "status": c.status.value,
        "outcome": c.outcome or "—",
        "duration": duration,
        "started": c.started_at.isoformat() if c.started_at else None,
        "agent": emp.name if emp else "Suma",
        "sid": c.provider_call_id or f"CA-{c.id}",
        "summary": c.summary or "",
        "recording": recording_url(c),
    }
    if include_turns:
        turns = db.query(CallTurn).filter_by(call_id=c.id).order_by(CallTurn.id).all()
        item["turns"] = [{"role": t.role, "text": t.text} for t in turns]
    return item


@ops.get("/api/overview")
def overview(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        leads = db.query(Lead).filter(Lead.tenant_id == tid).count()
        calls = db.query(Call).filter(Call.tenant_id == tid).count()
        answered = db.query(Call).filter(Call.tenant_id == tid, Call.status == CallStatus.COMPLETED).count()
        booked = db.query(Call).filter(Call.tenant_id == tid, Call.outcome == "appointment_booked").count()
        booked += db.query(Appointment).filter(Appointment.tenant_id == tid).count()
        in_flight = (
            db.query(Call)
            .filter(Call.tenant_id == tid, Call.status.in_([CallStatus.DIALING, CallStatus.CONNECTED]))
            .count()
        )
        avg_dur = (
            db.query(func.avg(Call.billed_seconds))
            .filter(Call.tenant_id == tid, Call.billed_seconds > 0)
            .scalar()
            or 0
        )
        today = _now().replace(hour=0, minute=0, second=0, microsecond=0)
        peak = (
            db.query(func.count(Call.id)).filter(Call.tenant_id == tid, Call.started_at >= today).scalar()
            or 0
        )
        days = []
        for i in range(6, -1, -1):
            start = today - timedelta(days=i)
            end = start + timedelta(days=1)
            placed = (
                db.query(Call)
                .filter(Call.tenant_id == tid, Call.started_at >= start, Call.started_at < end)
                .count()
            )
            connected = (
                db.query(Call)
                .filter(
                    Call.tenant_id == tid,
                    Call.started_at >= start,
                    Call.started_at < end,
                    Call.status == CallStatus.COMPLETED,
                )
                .count()
            )
            scheduled = (
                db.query(Appointment)
                .filter(
                    Appointment.tenant_id == tid,
                    Appointment.created_at >= start,
                    Appointment.created_at < end,
                )
                .count()
            )
            days.append(
                {
                    "date": start.date().isoformat(),
                    "label": start.strftime("%b %d"),
                    "placed": placed,
                    "answered": connected,
                    "scheduled": scheduled,
                }
            )
        hourly = [0] * 24
        from app.db import engine as _db_engine

        _is_pg = _db_engine.dialect.name != "sqlite"
        if _is_pg:
            hour_col = extract("hour", Call.started_at)
        else:
            hour_col = func.strftime("%H", Call.started_at)
        for hour, count in (
            db.query(hour_col, func.count(Call.id)).filter(Call.tenant_id == tid).group_by(hour_col).all()
        ):
            try:
                hourly[int(hour)] = count
            except (TypeError, ValueError):
                pass
        outcomes = Counter()
        for status, outcome, n in (
            db.query(Call.status, Call.outcome, func.count(Call.id))
            .filter(Call.tenant_id == tid)
            .group_by(Call.status, Call.outcome)
            .all()
        ):
            key = outcome or status.value if status else "unknown"
            outcomes[str(key)] += n
        campaigns = [
            _serialize_campaign(db, c, tid)
            for c in db.query(Campaign)
            .filter(Campaign.tenant_id == tid)
            .order_by(Campaign.id.desc())
            .limit(8)
        ]
        next_appt = (
            db.query(Appointment)
            .filter(
                Appointment.tenant_id == tid,
                Appointment.status.in_([AppointmentStatus.SCHEDULED, AppointmentStatus.CONFIRMED]),
            )
            .order_by(Appointment.scheduled_at.asc())
            .first()
        )
        remaining_today = (
            db.query(Appointment)
            .filter(
                Appointment.tenant_id == tid,
                Appointment.scheduled_at >= today,
                Appointment.status.in_([AppointmentStatus.SCHEDULED, AppointmentStatus.CONFIRMED]),
            )
            .count()
        )
        emp = _first_emp(db, tid)
        from app.services.dial_queue import status as dial_status

        plivo = bool(os.getenv("PLIVO_AUTH_ID"))
        tid_stats = dial_status(tid)
        return {
            "kpis": {
                "contacts": leads,
                "calls_placed": calls,
                "answered": answered,
                "answer_rate": round((answered / calls) * 100, 1) if calls else 0,
                "booked": booked,
                "cvr": round((booked / answered) * 100, 1) if answered else 0,
                "avg_duration": int(avg_dur or 0),
                "concurrency": in_flight,
                "cap": min(5, emp.max_concurrency) if emp else 5,
                "peak_today": max(peak, in_flight),
            },
            "trend": days,
            "hourly": hourly,
            "outcomes": dict(outcomes),
            "campaigns": campaigns,
            "pipeline": {
                "plivo": {
                    "ok": plivo,
                    "label": "Plivo SIP Trunk" if plivo else "Mock telephony",
                    "rtt_ms": 38 if plivo else 4,
                },
                "stt": {"ok": bool(os.getenv("OPENAI_API_KEY")), "label": "OpenAI Whisper STT", "ms": 210},
                "llm": {"ok": bool(os.getenv("OPENAI_API_KEY")), "label": "GPT-4o-mini", "ms": 380},
                "tts": {"ok": True, "label": "Piper TTS Telugu", "ms": 120},
            },
            "next_appointment": {
                "id": next_appt.id,
                "name": next_appt.contact_name,
                "phone": next_appt.phone,
                "when": _utc_iso(next_appt.scheduled_at),
                "notes": next_appt.notes,
            }
            if next_appt
            else None,
            "appointments_today": remaining_today,
            "autocall": {**tid_stats, "paused": _campaigns_paused.get(tid, False)},
            "cluster": {"version": "2.4.12", "node": "AP-TG-HYD-01", "healthy": True},
        }


@ops.get("/api/search")
def search(request: Request, q: str = ""):
    tid = _require_tid(request)
    q = (q or "").strip()
    if not q:
        return {"campaigns": [], "leads": [], "calls": [], "agents": []}
    like = f"%{q}%"
    with SessionLocal() as db:
        campaigns = (
            db.query(Campaign).filter(Campaign.tenant_id == tid, Campaign.name.ilike(like)).limit(8).all()
        )
        leads = (
            db.query(Lead)
            .filter(Lead.tenant_id == tid, (Lead.name.ilike(like)) | (Lead.phone_e164.ilike(like)))
            .limit(8)
            .all()
        )
        agents = (
            db.query(AIEmployee)
            .filter(AIEmployee.tenant_id == tid, AIEmployee.name.ilike(like))
            .limit(8)
            .all()
        )
        calls = (
            db.query(Call)
            .filter(Call.tenant_id == tid, (Call.outcome.ilike(like)) | (Call.summary.ilike(like)))
            .limit(8)
            .all()
        )
        return {
            "campaigns": [{"id": c.id, "name": c.name, "status": c.status.value} for c in campaigns],
            "leads": [
                {"id": l.id, "name": l.name, "phone": l.phone_e164, "status": l.status.value} for l in leads
            ],
            "agents": [{"id": a.id, "name": a.name, "language": a.language} for a in agents],
            "calls": [{"id": c.id, "status": c.status.value, "outcome": c.outcome} for c in calls],
        }


@ops.get("/api/notifications")
def notifications(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        failed = (
            db.query(Call)
            .filter(Call.tenant_id == tid, Call.status == CallStatus.FAILED)
            .order_by(Call.id.desc())
            .limit(5)
            .all()
        )
        logs = (
            db.query(ActivityLog)
            .filter(ActivityLog.tenant_id == tid)
            .order_by(ActivityLog.id.desc())
            .limit(8)
            .all()
        )
        items = []
        for c in failed:
            items.append(
                {
                    "id": f"call-{c.id}",
                    "title": f"Call #{c.id} failed",
                    "body": c.outcome or "failed",
                    "kind": "error",
                }
            )
        for log in logs:
            items.append({"id": f"log-{log.id}", "title": log.action, "body": log.detail, "kind": "info"})
        return {"items": items[:10], "unread": len(items)}


@ops.get("/api/campaigns")
def list_campaigns(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = db.query(Campaign).filter(Campaign.tenant_id == tid).order_by(Campaign.id.desc()).all()
        return [_serialize_campaign(db, c, tid) for c in rows]


class BharatGreetingRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=("model_validate", "model_dump"))

    text: str = Field(min_length=1, max_length=600)
    voice: Literal["padmavathi", "venkatesh", "srinivas", "bhavana", "promotion_reference"] | None = None
    locale: Literal["te-IN", "en-IN", "hi-IN"] = "te-IN"
    model_version: str | None = Field(default=None, min_length=1, max_length=300)
    profile_id: str | None = Field(default=None, pattern=bharat.PROFILE_ID_PATTERN)
    profile_version: int | None = Field(default=None, ge=1, strict=True)
    tuning: bharat.ProfileTuning | None = None

    @model_validator(mode="after")
    def select_voice(self):
        if self.profile_id:
            if self.voice or self.profile_version is None:
                raise ValueError("Choose a saved profile and version, or select a stock voice.")
        elif not self.voice or self.profile_version is not None or self.tuning is not None:
            raise ValueError("Choose a saved profile and version, or select a stock voice.")
        return self


@ops.get("/api/bharat-profiles", response_model=list[bharat.VoiceProfile])
async def list_bharat_profiles(request: Request, response: Response):
    tid = _require_tid(request)
    response.headers["Cache-Control"] = "private, no-store"
    return await bharat.list_profiles(bharat.profile_api_key(tid))


class BharatProfileCopy(BaseModel):
    source_profile_id: str = Field(pattern=bharat.PROFILE_ID_PATTERN)
    source_version: int = Field(ge=1, strict=True)
    name: str = Field(min_length=1, max_length=100)
    use_case: Literal["call_agent", "promotional", "narration", "general"] | None = None
    tuning: bharat.ProfileTuning = Field(default_factory=bharat.ProfileTuning)


class BharatProfileUpdate(BaseModel):
    expected_version: int = Field(ge=1, strict=True)
    tuning: bharat.ProfileTuning
    use_case: Literal["call_agent", "promotional", "narration", "general"] | None = None


def _bharat_admin_key(request: Request) -> str:
    from app.auth import require_session

    session = require_session(request)
    if session["role"] != "admin":
        raise HTTPException(403, "A SUMA workspace admin can save reusable Bharat voices.")
    return bharat.profile_api_key(session["tenant_id"])


@ops.post("/api/bharat-profiles", status_code=201, response_model=bharat.VoiceProfile)
async def copy_bharat_profile(request: Request, body: BharatProfileCopy):
    api_key = _bharat_admin_key(request)
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a name for this Bharat voice.")
    catalog = await bharat.list_profiles(api_key)
    if not any(p.id == body.source_profile_id and p.version == body.source_version and p.available for p in catalog):
        raise HTTPException(409, "The source voice has changed. Refresh the voice list before saving.")
    return await bharat.save_profile(api_key, profile_id=None, payload={
        "source_profile_id": body.source_profile_id,
        "name": name,
        **body.model_dump(include={"use_case"}, exclude_none=True),
        **body.tuning.overrides(),
    })


@ops.put("/api/bharat-profiles/{profile_id}", response_model=bharat.VoiceProfile)
async def update_bharat_profile(
    request: Request, body: BharatProfileUpdate, profile_id: str = Path(pattern=bharat.PROFILE_ID_PATTERN),
):
    api_key = _bharat_admin_key(request)
    tuning = body.tuning.overrides()
    if not tuning and body.use_case is None:
        raise HTTPException(422, "Change a voice setting before saving a new version.")
    return await bharat.save_profile(api_key, profile_id=profile_id, payload={
        "expected_version": body.expected_version,
        **body.model_dump(include={"use_case"}, exclude_none=True),
        **tuning,
    })


@ops.get("/api/bharat-profiles/{profile_id}/sample")
async def preview_bharat_profile(
    request: Request, profile_id: str = Path(pattern=bharat.PROFILE_ID_PATTERN), version: int = Query(ge=1),
):
    tid = _require_tid(request)
    raw = await bharat.profile_sample(profile_id, version, bharat.profile_api_key(tid))
    return Response(raw, media_type="audio/wav", headers={"Cache-Control": "private, no-store"})


@ops.post("/api/bharat-greetings/preview", status_code=201)
@ops.post("/api/bharat-greetings", status_code=201)
async def generate_bharat_greeting(request: Request, body: BharatGreetingRequest):
    from app.config import get_settings

    tid = _require_tid(request)
    greeting = body.text.strip()
    if not greeting or "{{" in greeting or "}}" in greeting:
        raise HTTPException(422, "Enter one greeting for all contacts, without placeholders.")
    profile = None
    api_key = None
    version = body.model_version
    if body.profile_id:
        api_key = bharat.profile_api_key(tid)
        if not version:
            profile = await bharat.get_profile(body.profile_id, body.profile_version, api_key)
            version = profile.model_version
    else:
        version = version or get_settings().bharat_model_version
        if not version:
            raise HTTPException(
                503, "Set VA_BHARAT_MODEL_VERSION or provide the exact model_version for a pinned preview."
            )
    tuning = body.tuning.overrides() if body.tuning else {}
    key = bharat.cache_key(greeting, body.locale, body.profile_id or body.voice, version,
                           profile_version=body.profile_version, tuning=tuning)
    with SessionLocal() as db:
        clip = db.query(BharatGreeting).filter_by(tenant_id=tid, cache_key=key).first()
        if clip:
            return _greeting_result(clip, True)
    if body.profile_id:
        profile = profile or await bharat.get_profile(body.profile_id, body.profile_version, api_key)
        if profile.locale != body.locale or profile.model_version != version:
            raise HTTPException(409, "This Bharat profile's locale or model changed. Refresh the voice list.")
        pcm = await bharat.synthesize_profile(greeting, profile, api_key, tuning)
    else:
        pcm = await bharat.synthesize_greeting(greeting, body.voice, body.locale, version)
    with SessionLocal() as db:
        clip = BharatGreeting(
            tenant_id=tid,
            text=greeting,
            voice=profile.source_voice if profile else body.voice,
            pcm=pcm,
            locale=body.locale,
            model_version=version,
            profile_id=profile.id if profile else None,
            profile_version=profile.version if profile else None,
            profile_name=profile.display_name if profile else None,
            profile_tuning=tuning or None,
            cache_key=key,
            approved=False,
        )
        db.add(clip)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            clip = db.query(BharatGreeting).filter_by(tenant_id=tid, cache_key=key).one()
            return _greeting_result(clip, True)
        return _greeting_result(clip, False)


def _greeting_result(clip, cache_hit):
    return {
        "id": clip.id,
        "voice": clip.voice,
        "locale": clip.locale,
        "model_version": clip.model_version,
        "profile": clip.profile_reference,
        "duration_seconds": len(clip.pcm) / 16000,
        "approved": clip.approved,
        "cache_hit": cache_hit,
        "audio_url": f"/dashboard/api/bharat-greetings/{clip.id}/audio",
    }


@ops.post("/api/bharat-greetings/{greeting_id}/approve")
def approve_bharat_greeting(request: Request, greeting_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        clip = db.query(BharatGreeting).filter_by(id=greeting_id, tenant_id=tid).first()
        if clip is None:
            raise HTTPException(404, "Greeting not found")
        clip.approved = True
        db.commit()
        return _greeting_result(clip, True)


@ops.get("/api/bharat-greetings/{greeting_id}/audio")
def preview_bharat_greeting(request: Request, greeting_id: int):
    from app.streaming.yes_no import wav_bytes

    tid = _require_tid(request)
    with SessionLocal() as db:
        clip = db.get(BharatGreeting, greeting_id)
        if clip is None or clip.tenant_id != tid:
            raise HTTPException(404, "Greeting not found.")
        return Response(
            wav_bytes(clip.pcm), media_type="audio/wav", headers={"Cache-Control": "private, no-store"}
        )


@ops.post("/api/campaigns")
def create_campaign(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        emp = (
            db.get(AIEmployee, payload.get("employee_id"))
            if payload.get("employee_id")
            else _first_emp(db, tid)
        )
        language = str(payload.get("language") or "te")
        greeting = str(payload.get("greeting") or "")
        config = payload.get("config") or {}
        if not isinstance(config, dict):
            return {"error": "Campaign configuration must be an object."}
        config = {key: value for key, value in config.items() if key not in ("bharat_greeting_id", "bharat_profile")}
        clip_id = payload.get("bharat_greeting_id")
        handoff = payload.get("bharat_handoff", False)
        if not isinstance(handoff, bool) or (handoff and clip_id is None):
            return {"error": "Generate a Bharat greeting before enabling live handoff."}
        if config.get("mode") == BHARAT_HANDOFF_MODE:
            config.pop("mode")
        if clip_id is not None:
            if type(clip_id) is not int or language != "te":
                return {"error": "Choose a generated Bharat greeting for a Telugu campaign."}
            clip = db.get(BharatGreeting, clip_id)
            if clip is None or clip.tenant_id != tid or not clip.approved or clip.text != greeting.strip():
                return {"error": "Generate and preview the current greeting before saving."}
            if emp is None or emp.tenant_id != tid:
                return {"error": "Select a voice agent for this campaign."}
            config["bharat_greeting_id"] = clip.id
            if clip.profile_id:
                config["bharat_profile"] = clip.profile_reference
            config["mode"] = BHARAT_HANDOFF_MODE if handoff else "recorded_audio"
            greeting = clip.text
        c = Campaign(
            tenant_id=tid,
            employee_id=emp.id if emp else None,
            contact_list_id=payload.get("contact_list_id"),
            name=str(payload.get("name") or "Untitled campaign").strip(),
            objective=str(payload.get("objective") or "Appointment Booking"),
            language=language,
            region=str(payload.get("region") or ""),
            greeting=greeting,
            objections=payload.get("objections") or [],
            concurrency=min(5, max(1, int(payload.get("concurrency") or 5))),
            window_start=str(payload.get("window_start") or "09:30"),
            window_end=str(payload.get("window_end") or "18:30"),
            max_retries=int(payload.get("max_retries") or 3),
            retry_interval_hours=int(payload.get("retry_interval_hours") or 2),
            status=CampaignStatus(payload.get("status") or "draft"),
            config=config,
        )
        db.add(c)
        db.flush()
        if payload.get("apply_to_leads") and c.contact_list_id:
            db.query(Lead).filter(Lead.tenant_id == tid, Lead.source == f"list:{c.contact_list_id}").update(
                {"campaign_id": c.id}, synchronize_session=False
            )
        _log(db, tid, "campaign.created", c.name)
        db.commit()
        db.refresh(c)
        return _serialize_campaign(db, c, tid)


@ops.get("/api/campaigns/{campaign_id}")
def get_campaign(request: Request, campaign_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}
        return _serialize_campaign(db, c, tid)


@ops.get("/api/campaigns/{campaign_id}/share")
def campaign_share_link(request: Request, campaign_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}
        from app.report import share_link

        return {"name": c.name, **share_link("c", tid, c.id)}


@ops.get("/api/employees/{employee_id}/share")
def employee_share_link(request: Request, employee_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        emp = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not emp:
            return {"error": "Agent not found"}
        from app.report import share_link

        return {"name": emp.name, **share_link("a", tid, emp.id)}


@ops.patch("/api/campaigns/{campaign_id}")
def patch_campaign(request: Request, campaign_id: int, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}
        current_config = c.config if isinstance(c.config, dict) else {}
        clip_id = current_config.get("bharat_greeting_id")
        handoff = payload.get("bharat_handoff", current_config.get("mode") == BHARAT_HANDOFF_MODE)
        if not isinstance(handoff, bool) or (handoff and clip_id is None):
            return {"error": "Live handoff requires a saved Bharat greeting."}
        if clip_id is not None:
            if (
                payload.get("language", c.language) != "te"
                or str(payload.get("greeting", c.greeting)).strip() != c.greeting
            ):
                return {"error": "The greeting and language are fixed to the saved Bharat audio."}
            if "employee_id" in payload:
                emp = db.get(AIEmployee, payload["employee_id"]) if payload["employee_id"] else None
                if emp is None or emp.tenant_id != tid:
                    return {"error": "Select a voice agent for this campaign."}
        if "config" in payload or "bharat_handoff" in payload:
            config = payload.get("config", current_config) or {}
            if not isinstance(config, dict):
                return {"error": "Campaign configuration must be an object."}
            config = {key: value for key, value in config.items() if key not in ("bharat_greeting_id", "bharat_profile")}
            if config.get("mode") == BHARAT_HANDOFF_MODE:
                config.pop("mode")
            if clip_id is not None:
                config.update(
                    bharat_greeting_id=clip_id, mode=BHARAT_HANDOFF_MODE if handoff else "recorded_audio"
                )
                if "bharat_profile" in current_config:
                    config["bharat_profile"] = current_config["bharat_profile"]
            c.config = config
        for field in (
            "name",
            "objective",
            "language",
            "region",
            "greeting",
            "objections",
            "concurrency",
            "window_start",
            "window_end",
            "max_retries",
            "retry_interval_hours",
            "contact_list_id",
            "employee_id",
        ):
            if field in payload:
                value = payload[field]
                if field == "concurrency":
                    try:
                        value = min(5, max(1, int(value)))
                    except (TypeError, ValueError):
                        return {"error": "Invalid concurrency"}
                setattr(c, field, value)
        if "status" in payload:
            try:
                c.status = CampaignStatus(payload["status"])
            except ValueError:
                return {"error": "Invalid status"}
        _log(db, tid, "campaign.updated", c.name)
        db.commit()
        return _serialize_campaign(db, c, tid)


@ops.post("/api/campaigns/{campaign_id}/pause")
def pause_campaign(request: Request, campaign_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}

        c.status = CampaignStatus.PAUSED
        _log(db, tid, "campaign.paused", c.name)
        db.commit()
        return {"ok": True, "status": c.status.value}


@ops.post("/api/campaigns/{campaign_id}/resume")
def resume_campaign(request: Request, campaign_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}
        c.status = CampaignStatus.RUNNING
        emp = db.get(AIEmployee, c.employee_id) if c.employee_id else _first_emp(db, tid)
        if emp:
            emp.paused = False
        _log(db, tid, "campaign.resumed", c.name)
        db.commit()
        return {"ok": True, "status": c.status.value}


@ops.post("/api/campaigns/{campaign_id}/launch")
def launch_campaign(request: Request, campaign_id: int):
    from app.services.scheduler import FULL_DAY, dial_blocker, explain_wait

    tid = _require_tid(request)

    with SessionLocal() as db:
        c = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
        if not c:
            return {"error": "Campaign not found"}
        c.status = CampaignStatus.RUNNING
        c.launched_at = _now()
        bharat_campaign = isinstance(c.config, dict) and bool(c.config.get("bharat_greeting_id"))
        emp = db.get(AIEmployee, c.employee_id) if c.employee_id else _first_emp(db, tid)
        if emp:
            emp.paused = False
            emp.max_concurrency = min(5, max(1, c.concurrency))
            if not bharat_campaign:
                if c.greeting:
                    emp.script = c.greeting + "\n\n" + (emp.script or "")
                emp.language = c.language or emp.language

            emp.window_start, emp.window_end = FULL_DAY

        lead_match = (Lead.campaign_id == c.id) | (Lead.source == f"campaign:{c.id}")
        if c.contact_list_id:
            lead_match = lead_match | (Lead.source == f"list:{c.contact_list_id}")
        updates = {
            "status": LeadStatus.NEW,
            "campaign_id": c.id,
            "next_attempt_at": _now(),
            "attempts": 0,
            "last_called_at": None,
        }
        if bharat_campaign and emp:
            updates["employee_id"] = emp.id
        requeued = (
            db.query(Lead)
            .filter(Lead.tenant_id == tid, lead_match, Lead.status != LeadStatus.DNC)
            .update(updates, synchronize_session=False)
        )
        queued = (
            requeued or db.query(Lead).filter(Lead.tenant_id == tid, Lead.status == LeadStatus.NEW).count()
        )
        warning = (
            explain_wait("no_contacts") if not queued else dial_blocker(db, emp, datetime.now(timezone.utc))
        )
        _log(db, tid, "campaign.launched", c.name)
        db.commit()

    from app.services.dial_queue import set_enabled

    result = set_enabled(tid, True)
    return {"ok": True, "autocall": result, "warning": warning}


@ops.get("/api/contact-lists")
def list_contact_lists(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(ContactList).filter(ContactList.tenant_id == tid).order_by(ContactList.id.desc()).all()
        )
        return [
            {
                "id": r.id,
                "name": r.name,
                "filename": r.filename,
                "contact_count": r.contact_count,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


@ops.post("/api/contact-lists")
def create_contact_list(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        cl = ContactList(
            tenant_id=tid,
            name=str(payload.get("name") or "Contact list"),
            filename=payload.get("filename"),
            contact_count=0,
        )
        db.add(cl)
        db.commit()
        db.refresh(cl)
        return {"id": cl.id, "name": cl.name, "contact_count": 0}


@ops.post("/api/contact-lists/{list_id}/leads")
def add_leads_to_list(request: Request, list_id: int, payload: dict):
    from app.dashboard import _to_e164

    tid = _require_tid(request)

    items = payload.get("leads") or []
    with SessionLocal() as db:
        cl = db.query(ContactList).filter(ContactList.id == list_id, ContactList.tenant_id == tid).first()
        if not cl:
            return {"error": "List not found"}
        emp = _first_emp(db, tid)
        added = 0
        for item in items:
            phone = _to_e164(str(item.get("phone", "")))
            if len(phone) < 12:
                continue
            if db.query(Lead).filter(Lead.tenant_id == tid, Lead.phone_e164 == phone).first():
                continue
            db.add(
                Lead(
                    tenant_id=tid,
                    employee_id=emp.id if emp else 1,
                    phone_e164=phone,
                    name=item.get("name"),
                    status=LeadStatus.NEW,
                    source=f"list:{cl.id}",
                    next_attempt_at=_now(),
                )
            )
            added += 1
        cl.contact_count = (
            db.query(Lead).filter(Lead.tenant_id == tid, Lead.source == f"list:{cl.id}").count() + added
        )
        _log(db, tid, "contacts.added", f"{added} to {cl.name}")
        db.commit()
        return {"added": added, "list_id": cl.id, "contact_count": cl.contact_count}


@ops.get("/api/employees")
def list_employees(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        extras = _setting(db, _tenant_setting_key(tid, "employee_extras"), {})
        rows = db.query(AIEmployee).filter(AIEmployee.tenant_id == tid).order_by(AIEmployee.id).all()
        out = []
        for e in rows:
            extra = extras.get(str(e.id), {})
            audio = extra.pop("audio_greeting", None)
            audio_meta = None
            if audio and audio.get("data"):
                audio_meta = {
                    "filename": audio.get("filename", ""),
                    "size": audio.get("size", 0),
                    "content_type": audio.get("content_type", ""),
                }
            out.append(
                {
                    "id": e.id,
                    "name": e.name,
                    "language": e.language,
                    "script": e.script,
                    "voice_tier": e.voice_tier.value if e.voice_tier else "standard",
                    "max_concurrency": min(5, e.max_concurrency or 5),
                    "paused": e.paused,
                    "phone_number": e.phone_number,
                    "window_start": e.window_start.strftime("%H:%M") if e.window_start else "09:00",
                    "window_end": e.window_end.strftime("%H:%M") if e.window_end else "20:00",
                    "max_attempts": e.max_attempts,
                    **extra,
                    "audio_greeting": audio_meta,
                }
            )
        return out


_AGENT_EXTRA_KEYS = (
    "greeting",
    "speech_rate",
    "pitch",
    "archetype",
    "dialect",
    "guardrails",
    "voice_gender",
    "temperature",
    "speaking_style",
    "language_style",
    "agent_mode",
)


def _clamp(value, low: float, high: float, fallback: float) -> float:
    try:
        return round(min(high, max(low, float(value))), 2)
    except (TypeError, ValueError):
        return fallback


def _agent_extras(payload: dict) -> dict:
    out = {key: payload[key] for key in _AGENT_EXTRA_KEYS if key in payload}
    if "greeting" in out:
        out["greeting"] = str(out["greeting"] or "").strip()
    if "speech_rate" in out:
        out["speech_rate"] = _clamp(out["speech_rate"], 0.8, 1.3, 1.05)
    if "temperature" in out:
        out["temperature"] = _clamp(out["temperature"], 0.3, 1.2, 0.85)
    if "voice_gender" in out and out["voice_gender"] not in ("female", "male"):
        out["voice_gender"] = "female"
    if "speaking_style" in out and out["speaking_style"] not in (
        "humanized",
        "professional",
        "casual",
        "energetic",
    ):
        out["speaking_style"] = "humanized"
    if "language_style" in out and out["language_style"] not in ("natural_mix", "pure", "english_heavy"):
        out["language_style"] = "natural_mix"
    if "agent_mode" in out and out["agent_mode"] not in ("ai_agent", "recorded_audio"):
        out["agent_mode"] = "ai_agent"
    return out


def _apply_agent_rules(e: AIEmployee, payload: dict) -> str | None:
    from datetime import time as dtime

    def hhmm(value) -> dtime:
        h, m = str(value).split(":")[:2]
        return dtime(int(h), int(m))

    try:
        if "max_concurrency" in payload:
            e.max_concurrency = min(5, max(1, int(payload["max_concurrency"])))
        if "max_attempts" in payload:
            e.max_attempts = min(10, max(1, int(payload["max_attempts"])))
        start = hhmm(payload["window_start"]) if payload.get("window_start") else e.window_start
        end = hhmm(payload["window_end"]) if payload.get("window_end") else e.window_end
    except (TypeError, ValueError):
        return "Invalid concurrency, retries or calling window"
    if start is not None and end is not None:
        if start >= end:
            return "Calling window must end after it starts"
        e.window_start, e.window_end = start, end
    return None


@ops.post("/api/employees")
def create_employee(request: Request, payload: dict):
    from datetime import time as dtime

    tid = _require_tid(request)

    with SessionLocal() as db:
        from app.models import VoiceTier

        tier_str = str(payload.get("voice_tier") or "standard")
        try:
            tier = VoiceTier(tier_str)
        except ValueError:
            tier = VoiceTier.STANDARD
        e = AIEmployee(
            tenant_id=tid,
            name=str(payload.get("name") or "Suma").strip(),
            language=str(payload.get("language") or "te"),
            script=str(payload.get("script") or "You are Suma, a polite Telugu voice agent."),
            voice_tier=tier,
            max_concurrency=5,
            max_attempts=3,
            window_start=dtime(9, 0),
            window_end=dtime(20, 0),
            paused=bool(payload.get("paused")),
        )
        error = _apply_agent_rules(e, payload)
        if error:
            return {"error": error}
        db.add(e)
        db.flush()
        extras_key = _tenant_setting_key(tid, "employee_extras")
        extras = _setting(db, extras_key, {})
        extras[str(e.id)] = {
            "greeting": "",
            "speech_rate": 1.05,
            "pitch": 0,
            "archetype": "Female • Respectful Banking Officer",
            "dialect": "Coastal Andhra Telugu",
            "voice_gender": "female",
            "temperature": 0.85,
            "speaking_style": "humanized",
            "language_style": "natural_mix",
            "agent_mode": "ai_agent",
            **_agent_extras(payload),
        }
        _put_setting(db, extras_key, extras)
        _log(db, tid, "agent.created", e.name)
        db.commit()
        return {"id": e.id}


@ops.patch("/api/employees/{employee_id}")
def patch_employee(request: Request, employee_id: int, payload: dict):
    tid = _require_tid(request)

    with SessionLocal() as db:
        e = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not e:
            return {"error": "Agent not found"}
        if "name" in payload:
            e.name = str(payload["name"] or "").strip() or e.name
        if "language" in payload:
            e.language = payload["language"]
        if "script" in payload:
            e.script = payload["script"]
        error = _apply_agent_rules(e, payload)
        if error:
            return {"error": error}
        if "voice_tier" in payload:
            from app.models import VoiceTier

            try:
                e.voice_tier = VoiceTier(payload["voice_tier"])
            except ValueError:
                pass
        if "paused" in payload:
            e.paused = bool(payload["paused"])
        extras_key = _tenant_setting_key(tid, "employee_extras")
        extras = _setting(db, extras_key, {})
        extra = {**extras.get(str(e.id), {}), **_agent_extras(payload)}
        extras[str(e.id)] = extra
        _put_setting(db, extras_key, extras)
        _log(db, tid, "agent.updated", e.name)
        db.commit()
        return {"ok": True}


_MAX_AUDIO_BYTES = 5 * 1024 * 1024
_AUDIO_TYPES = {
    "audio/mpeg",
    "audio/wav",
    "audio/ogg",
    "audio/webm",
    "audio/mp4",
    "audio/x-m4a",
    "audio/aac",
    "audio/x-wav",
}
_EXT_TO_CT = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/x-m4a",
    ".aac": "audio/aac",
    ".mp4": "audio/mp4",
}


@ops.post("/api/employees/{employee_id}/audio")
async def upload_agent_audio(request: Request, employee_id: int, file: UploadFile = File(...)):
    tid = _require_tid(request)
    data = await file.read()
    if len(data) > _MAX_AUDIO_BYTES:
        return {"error": "Audio file too large (max 5 MB)"}
    ct = file.content_type or "audio/mpeg"
    if ct not in _AUDIO_TYPES:
        ext = os.path.splitext(file.filename or "")[1].lower()
        ct = _EXT_TO_CT.get(ext, ct)
    if ct not in _AUDIO_TYPES:
        return {"error": f"Unsupported audio format: {ct}"}
    with SessionLocal() as db:
        e = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not e:
            return {"error": "Agent not found"}
        extras_key = _tenant_setting_key(tid, "employee_extras")
        extras = _setting(db, extras_key, {})
        agent_extras = extras.get(str(e.id), {})
        agent_extras["audio_greeting"] = {
            "filename": file.filename or "greeting.mp3",
            "content_type": ct,
            "data": base64.b64encode(data).decode(),
            "size": len(data),
        }
        extras[str(e.id)] = agent_extras
        _put_setting(db, extras_key, extras)
        _log(db, tid, "agent.audio_uploaded", f"{e.name}: {file.filename}")
        db.commit()
    return {"ok": True, "filename": file.filename, "size": len(data)}


@ops.get("/api/employees/{employee_id}/audio")
def get_agent_audio(request: Request, employee_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        e = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not e:
            return {"error": "Agent not found"}
        extras_key = _tenant_setting_key(tid, "employee_extras")
        extras = _setting(db, extras_key, {})
        agent_extras = extras.get(str(e.id), {})
        audio = agent_extras.get("audio_greeting")
        if not audio or not audio.get("data"):
            return Response(status_code=404)
        return Response(
            content=base64.b64decode(audio["data"]),
            media_type=audio.get("content_type", "audio/mpeg"),
            headers={"Content-Disposition": f'inline; filename="{audio.get("filename", "greeting.mp3")}"'},
        )


@ops.delete("/api/employees/{employee_id}/audio")
def delete_agent_audio(request: Request, employee_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        e = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not e:
            return {"error": "Agent not found"}
        extras_key = _tenant_setting_key(tid, "employee_extras")
        extras = _setting(db, extras_key, {})
        agent_extras = extras.get(str(e.id), {})
        agent_extras.pop("audio_greeting", None)
        extras[str(e.id)] = agent_extras
        _put_setting(db, extras_key, extras)
        _log(db, tid, "agent.audio_deleted", e.name)
        db.commit()
    return {"ok": True}


@ops.get("/api/live-calls")
def live_calls(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(Call)
            .filter(Call.tenant_id == tid, Call.status.in_([CallStatus.DIALING, CallStatus.CONNECTED]))
            .order_by(Call.id.desc())
            .all()
        )
        if not rows:
            rows = db.query(Call).filter(Call.tenant_id == tid).order_by(Call.id.desc()).limit(12).all()
        selected = rows[0] if rows else None
        data = [_serialize_call(db, c, include_turns=(selected and c.id == selected.id)) for c in rows]
        dist = Counter(c.status.value for c in rows)
        return {
            "calls": data,
            "distribution": dist,
            "count": len(rows),
            "paused": _campaigns_paused.get(tid, False),
        }


@ops.post("/api/live-calls/{call_id}/end")
def force_end_call(request: Request, call_id: int):
    tid = _require_tid(request)
    with SessionLocal() as db:
        call = db.query(Call).filter(Call.id == call_id, Call.tenant_id == tid).first()
        if not call:
            return {"error": "Call not found"}
        call.status = CallStatus.COMPLETED
        call.outcome = call.outcome or "operator_ended"
        call.ended_at = _now()
        if call.lead_id:
            lead = db.get(Lead, call.lead_id)
            if lead:
                lead.status = LeadStatus.DONE
        _log(db, tid, "call.force_end", f"#{call_id}")
        db.commit()
        return {"ok": True}


@ops.post("/api/live-calls/{call_id}/book")
def mark_booked(request: Request, call_id: int, payload: dict | None = None):
    tid = _require_tid(request)
    payload = payload or {}
    with SessionLocal() as db:
        call = db.query(Call).filter(Call.id == call_id, Call.tenant_id == tid).first()
        if not call:
            return {"error": "Call not found"}
        call.outcome = "appointment_booked"
        lead = db.get(Lead, call.lead_id) if call.lead_id else None
        cf = call.captured_fields or {}
        when = payload.get("scheduled_at")
        scheduled = (
            datetime.fromisoformat(when.replace("Z", "+00:00")) if when else _now() + timedelta(hours=24)
        )
        appt = Appointment(
            tenant_id=tid,
            call_id=call.id,
            lead_id=call.lead_id,
            employee_id=call.employee_id,
            contact_name=(lead.name if lead else cf.get("name")) or "",
            phone=(lead.phone_e164 if lead else cf.get("phone")) or "",
            scheduled_at=scheduled,
            notes=payload.get("notes") or "Marked booked from live inspector",
            status=AppointmentStatus.CONFIRMED,
        )
        db.add(appt)
        _log(db, tid, "appointment.booked", appt.contact_name or appt.phone)
        db.commit()
        return {"ok": True, "appointment_id": appt.id}


@ops.post("/api/live-calls/{call_id}/transfer")
def transfer_call(request: Request, call_id: int, payload: dict | None = None):
    tid = _require_tid(request)
    payload = payload or {}
    with SessionLocal() as db:
        call = db.query(Call).filter(Call.id == call_id, Call.tenant_id == tid).first()
        if not call:
            return {"error": "Call not found"}
        call.outcome = "transferred"
        _log(db, tid, "call.transferred", payload.get("desk") or "human desk")
        db.commit()
        return {"ok": True}


@ops.post("/api/pause-all")
def pause_all(request: Request):
    tid = _require_tid(request)
    _campaigns_paused[tid] = True
    from app.services.dial_queue import set_enabled

    set_enabled(tid, False)
    with SessionLocal() as db:
        db.query(Campaign).filter(
            Campaign.tenant_id == tid, Campaign.status == CampaignStatus.RUNNING
        ).update({"status": CampaignStatus.PAUSED}, synchronize_session=False)
        db.query(AIEmployee).filter(AIEmployee.tenant_id == tid).update(
            {"paused": True}, synchronize_session=False
        )
        _log(db, tid, "campaigns.pause_all", "Emergency pause")
        db.commit()
    return {"ok": True, "paused": True}


@ops.post("/api/resume-all")
def resume_all(request: Request):
    tid = _require_tid(request)
    _campaigns_paused[tid] = False
    with SessionLocal() as db:
        db.query(Campaign).filter(Campaign.tenant_id == tid, Campaign.status == CampaignStatus.PAUSED).update(
            {"status": CampaignStatus.RUNNING}, synchronize_session=False
        )
        db.query(AIEmployee).filter(AIEmployee.tenant_id == tid).update(
            {"paused": False}, synchronize_session=False
        )
        _log(db, tid, "campaigns.resume_all", "Resume")
        db.commit()
    from app.services.dial_queue import set_enabled

    result = set_enabled(tid, True)
    return {"ok": True, "paused": False, "autocall": result}


@ops.get("/api/appointments")
def list_appointments(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(Appointment)
            .filter(Appointment.tenant_id == tid)
            .order_by(Appointment.scheduled_at.desc())
            .limit(500)
            .all()
        )
        call_ids = {a.call_id for a in rows if a.call_id}
        calls = {c.id: c for c in db.query(Call).filter(Call.id.in_(call_ids))} if call_ids else {}
        return [
            {
                "id": a.id,
                "name": a.contact_name,
                "phone": a.phone,
                "scheduled_at": _utc_iso(a.scheduled_at),
                "status": a.status.value,
                "notes": a.notes,
                "call_id": a.call_id,
                "recording": recording_url(calls[a.call_id]) if a.call_id in calls else None,
            }
            for a in rows
        ]


@ops.post("/api/appointments")
def create_appointment(request: Request, payload: dict):
    tid = _require_tid(request)
    when = payload.get("scheduled_at")
    scheduled = datetime.fromisoformat(when.replace("Z", "+00:00")) if when else _now() + timedelta(hours=2)
    with SessionLocal() as db:
        a = Appointment(
            tenant_id=tid,
            contact_name=str(payload.get("name") or ""),
            phone=str(payload.get("phone") or ""),
            scheduled_at=scheduled,
            notes=str(payload.get("notes") or ""),
            status=AppointmentStatus(payload.get("status") or "scheduled"),
            call_id=payload.get("call_id"),
            lead_id=payload.get("lead_id"),
            campaign_id=payload.get("campaign_id"),
        )
        db.add(a)
        _log(db, tid, "appointment.created", a.contact_name)
        db.commit()
        db.refresh(a)
        return {"id": a.id}


@ops.patch("/api/appointments/{appointment_id}")
def patch_appointment(appointment_id: int, payload: dict):
    with SessionLocal() as db:
        a = db.get(Appointment, appointment_id)
        if not a:
            return {"error": "Not found"}
        if "status" in payload:
            a.status = AppointmentStatus(payload["status"])
        if "notes" in payload:
            a.notes = payload["notes"]
        if "scheduled_at" in payload and payload["scheduled_at"]:
            a.scheduled_at = datetime.fromisoformat(str(payload["scheduled_at"]).replace("Z", "+00:00"))
        if "name" in payload:
            a.contact_name = payload["name"]
        db.commit()
        return {"ok": True}


@ops.get("/api/knowledge")
def list_knowledge(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(KnowledgeDoc)
            .filter(KnowledgeDoc.tenant_id == tid)
            .order_by(KnowledgeDoc.id.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "title": r.title,
                "content": r.content,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


@ops.post("/api/knowledge")
def create_knowledge(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        doc = KnowledgeDoc(
            tenant_id=tid,
            title=str(payload.get("title") or "Untitled"),
            content=str(payload.get("content") or ""),
        )
        db.add(doc)
        _log(db, tid, "knowledge.created", doc.title)
        db.commit()
        db.refresh(doc)
        return {"id": doc.id}


@ops.delete("/api/knowledge/{doc_id}")
def delete_knowledge(doc_id: int):
    with SessionLocal() as db:
        doc = db.get(KnowledgeDoc, doc_id)
        if not doc:
            return {"error": "Not found"}
        db.delete(doc)
        db.commit()
        return {"deleted": doc_id}


@ops.get("/api/flows")
def list_flows():
    with SessionLocal() as db:
        rows = db.query(ConversationFlow).order_by(ConversationFlow.id.desc()).all()
        return [{"id": r.id, "name": r.name, "nodes": r.nodes or []} for r in rows]


@ops.post("/api/flows")
def save_flow(payload: dict):
    with SessionLocal() as db:
        if payload.get("id"):
            flow = db.get(ConversationFlow, payload["id"])
            if not flow:
                return {"error": "Not found"}
            flow.name = payload.get("name") or flow.name
            flow.nodes = payload.get("nodes") or flow.nodes
        else:
            flow = ConversationFlow(name=str(payload.get("name") or "Flow"), nodes=payload.get("nodes") or [])
            db.add(flow)
        db.commit()
        db.refresh(flow)
        return {"id": flow.id}


@ops.get("/api/webhooks")
def list_webhooks(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(WebhookEndpoint)
            .filter(WebhookEndpoint.tenant_id == tid)
            .order_by(WebhookEndpoint.id.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "name": r.name,
                "url": r.url,
                "events": r.events or [],
                "active": r.active,
                "secret": r.secret,
            }
            for r in rows
        ]


@ops.post("/api/webhooks")
def create_webhook(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        w = WebhookEndpoint(
            tenant_id=tid,
            name=str(payload.get("name") or "Webhook"),
            url=str(payload.get("url") or ""),
            events=payload.get("events") or ["call.completed"],
            secret=payload.get("secret") or secrets.token_urlsafe(16),
            active=bool(payload.get("active", True)),
        )
        db.add(w)
        _log(db, tid, "webhook.created", w.name)
        db.commit()
        db.refresh(w)
        return {"id": w.id, "secret": w.secret}


@ops.patch("/api/webhooks/{webhook_id}")
def patch_webhook(webhook_id: int, payload: dict):
    with SessionLocal() as db:
        w = db.get(WebhookEndpoint, webhook_id)
        if not w:
            return {"error": "Not found"}
        for k in ("name", "url", "events", "active"):
            if k in payload:
                setattr(w, k, payload[k])
        db.commit()
        return {"ok": True}


@ops.delete("/api/webhooks/{webhook_id}")
def delete_webhook(webhook_id: int):
    with SessionLocal() as db:
        w = db.get(WebhookEndpoint, webhook_id)
        if w:
            db.delete(w)
            db.commit()
        return {"deleted": webhook_id}


@ops.get("/api/team")
def list_team(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = db.query(TeamMember).filter(TeamMember.tenant_id == tid).order_by(TeamMember.id).all()
        return [
            {"id": r.id, "name": r.name, "email": r.email, "role": r.role, "active": r.active} for r in rows
        ]


@ops.post("/api/team")
def add_team(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        m = TeamMember(
            tenant_id=tid,
            name=str(payload.get("name") or ""),
            email=str(payload.get("email") or ""),
            role=str(payload.get("role") or "operator"),
            active=True,
        )
        db.add(m)
        _log(db, tid, "team.added", m.email or m.name)
        db.commit()
        db.refresh(m)
        return {"id": m.id}


@ops.patch("/api/team/{member_id}")
def patch_team(member_id: int, payload: dict):
    with SessionLocal() as db:
        m = db.get(TeamMember, member_id)
        if not m:
            return {"error": "Not found"}
        for k in ("name", "email", "role", "active"):
            if k in payload:
                setattr(m, k, payload[k])
        db.commit()
        return {"ok": True}


@ops.get("/api/activity")
def list_activity(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        rows = (
            db.query(ActivityLog)
            .filter(ActivityLog.tenant_id == tid)
            .order_by(ActivityLog.id.desc())
            .limit(200)
            .all()
        )
        return [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "detail": r.detail,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


@ops.get("/api/settings")
def get_settings(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        key = _tenant_setting_key(tid, "org")
        stored = _setting(
            db,
            key,
            {
                "org_name": "Suma Enterprise",
                "cluster": "Production cluster",
                "timezone": "Asia/Kolkata",
                "caller_id": os.getenv("VA_CALLER_ID", ""),
            },
        )
        return {
            **stored,
            "plivo_configured": bool(os.getenv("PLIVO_AUTH_ID")),
            "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
            "public_url": os.getenv("VA_PUBLIC_URL") or os.getenv("PUBLIC_URL") or "",
        }


@ops.post("/api/settings")
def save_settings(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        key = _tenant_setting_key(tid, "org")
        current = _setting(db, key, {})
        current.update(
            {k: v for k, v in payload.items() if k in ("org_name", "cluster", "timezone", "caller_id")}
        )
        _put_setting(db, key, current)
        _log(db, tid, "settings.updated", "org")
        db.commit()
        return {"ok": True}


@ops.get("/api/integrations")
def get_integrations(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        key = _tenant_setting_key(tid, "integrations")
        stored = _setting(
            db,
            key,
            {
                "telephony": {"provider": "plivo", "enabled": bool(os.getenv("PLIVO_AUTH_ID"))},
                "stt": {"provider": "whisper", "enabled": bool(os.getenv("OPENAI_API_KEY"))},
                "llm": {"provider": "gpt-4o-mini", "enabled": bool(os.getenv("OPENAI_API_KEY"))},
                "tts": {"provider": "piper", "enabled": True},
                "crm": {"provider": "none", "enabled": False, "endpoint": ""},
            },
        )
        return stored


@ops.post("/api/integrations")
def save_integrations(request: Request, payload: dict):
    tid = _require_tid(request)
    with SessionLocal() as db:
        key = _tenant_setting_key(tid, "integrations")
        current = _setting(db, key, {})
        current.update(payload)
        _put_setting(db, key, current)
        _log(db, tid, "integrations.updated", ", ".join(payload.keys()))
        db.commit()
        return {"ok": True}


@ops.post("/api/generate-prompt")
def generate_prompt(request: Request, payload: dict):
    _require_tid(request)
    brief = str(payload.get("brief") or "").strip()
    if not brief:
        return {"error": "Please type a short description of what the agent should do."}
    agent_name = str(payload.get("name") or "Suma").strip()
    language = str(payload.get("language") or "te").strip()
    style = str(payload.get("speaking_style") or "humanized").strip()

    lang_names = {"te": "Telugu", "hi": "Hindi", "en": "English", "ta": "Tamil", "kn": "Kannada"}
    lang_label = lang_names.get(language, language)
    style_labels = {
        "humanized": "warm, respectful and conversational",
        "professional": "polished and to the point",
        "casual": "easygoing and friendly",
        "energetic": "upbeat and enthusiastic",
    }
    style_label = style_labels.get(style, style_labels["humanized"])

    lang_style = str(payload.get("language_style") or "natural_mix").strip()
    if language in ("te", "hi"):
        mix_names = {"te": "Telugu-English (Tenglish)", "hi": "Hindi-English (Hinglish)"}
        mix_guidance = (
            f"- IMPORTANT: Write any example phrases in the prompt using natural {mix_names.get(language, lang_label)} code-mix: "
            f"{lang_label} grammar and endings with everyday English words mixed in (like time, rate, plot, site visit, "
            "confirm, booking, location, available, update, free). Never use formal/literary words where people say the English one."
        )
        if lang_style == "pure":
            mix_guidance = f"- Write example phrases in pure, natural spoken {lang_label} — avoid English words where a common {lang_label} word exists."
        elif lang_style == "english_heavy":
            mix_guidance = f"- Write example phrases with heavy English mixing: {lang_label} structure and endings, but lean freely on English nouns and verbs."
    else:
        mix_guidance = ""

    mix_line = f"{mix_guidance}\n" if mix_guidance else ""
    meta_prompt = (
        "You write system prompts for a voice AI agent that makes phone calls. "
        "Given a brief from the user, produce a complete system prompt the agent will follow on every call.\n\n"
        "Rules for the prompt you write:\n"
        f"- The agent's name is {agent_name}. It speaks {lang_label}.\n"
        f"- Tone: {style_label}.\n"
        f"{mix_line}"
        "- Include: who the agent is, what company/product it represents (from the brief), "
        "the goal of each call (book appointment, collect info, etc.), how to handle objections, "
        "what information to gather from the caller, and when to end the call.\n"
        "- Write it as direct instructions to the agent ('You are…', 'Your goal is…').\n"
        "- Keep it concise: 100–200 words. No markdown headings or bullet points — just flowing sentences and short paragraphs.\n"
        "- Sound human, not robotic. The prompt should make the agent behave naturally.\n"
        "- Do NOT include instructions about language switching, tool calling, or technical details — those are handled separately.\n\n"
        f"Brief from the user:\n{brief}"
    )

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return {"error": "OpenAI API key not configured"}
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": meta_prompt}],
            max_tokens=400,
            temperature=0.8,
        )
        generated = (resp.choices[0].message.content or "").strip()
        return {"prompt": generated}
    except Exception as e:
        return {"error": f"Generation failed: {e}"}


@ops.post("/api/playground")
def playground(request: Request, payload: dict):
    tid = _require_tid(request)
    agent_id = int(payload.get("agent_id") or 0)
    pkey = f"{tid}:{agent_id}"
    message = str(payload.get("message") or "").strip()
    if payload.get("reset"):
        _playground.pop(pkey, None)
        return {"ok": True, "turns": []}
    if not message:
        return {"error": "Message required", "turns": _playground.get(pkey, [])}
    history = _playground.setdefault(pkey, [])
    history.append({"role": "caller", "text": message})
    reply = _mock_reply(message)
    key = os.getenv("OPENAI_API_KEY")
    if key:
        try:
            reply = _openai_reply(key, message, history[:-1])
        except Exception:
            pass
    history.append({"role": "agent", "text": reply})
    booked = "అపాయింట్" in reply or "appointment" in reply.lower() or "11:30" in reply
    if booked:
        with SessionLocal() as db:
            db.add(
                Appointment(
                    tenant_id=tid,
                    contact_name="Playground caller",
                    phone="",
                    scheduled_at=_now() + timedelta(hours=22),
                    notes=message,
                    status=AppointmentStatus.SCHEDULED,
                )
            )
            db.commit()
    return {"reply": reply, "turns": history, "booked": booked}


def _mock_reply(message: str) -> str:
    low = message.lower()
    if any(w in low for w in ("వడ్డీ", "interest", "rate")):
        return "ఖచ్చితంగా అండి, ప్రస్తుతం 4% సబ్సిడీ వడ్డీ వర్తిస్తుంది. రేపు 11:30కి బ్రాంచ్ అపాయింట్‌మెంట్ పెడదామా?"
    if any(w in low for w in ("busy", "తీరిక", "later", "తర్వాత")):
        return "అర్థమైంది అండి, సాయంత్రం 5కి కాల్ బ్యాక్ చేయనా?"
    if any(w in low for w in ("yes", "ok", "సరే", "అవును", "book")):
        return "ధన్యవాదాలు అండి, అపాయింట్‌మెంట్ బుక్ అయింది. SMS కూడా పంపుతాను."
    return "నమస్కారం అండి, నేను సుమ. మీ రుణ పునరుద్ధరణ గురించి ఒక్క నిమిషం మాట్లాడవచ్చా?"


def _openai_reply(api_key: str, message: str, prior: list[dict[str, str]]) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    messages = [
        {
            "role": "system",
            "content": "You are Suma, a concise Telugu voice agent. Max 25 words. Use honorifics గారు/అండి. Speak natural Tenglish: Telugu grammar with everyday English words mixed in (టైమ్, రేట్, ప్లాట్, సైట్ విజిట్, బుక్, కన్ఫర్మ్, కాల్). Never use formal Telugu where people say the English word.",
        }
    ]
    for t in prior[-8:]:
        messages.append({"role": "user" if t["role"] == "caller" else "assistant", "content": t["text"]})
    messages.append({"role": "user", "content": message})
    resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=120)
    return (resp.choices[0].message.content or "").strip()


@ops.post("/api/employees/{employee_id}/single-call")
def employee_single_call(request: Request, employee_id: int, payload: dict):
    from app.dashboard import _to_e164
    from app.streaming.ws import set_call_mode

    tid = _require_tid(request)

    phone_raw = str(payload.get("phone") or "").strip()
    name = str(payload.get("name") or "").strip() or None
    notes = str(payload.get("notes") or "").strip()
    mode = str(payload.get("mode") or "ai_agent").strip()
    greeting = str(payload.get("greeting") or "").strip()

    if not phone_raw:
        return {"error": "Phone number required"}
    phone = _to_e164(phone_raw)
    if len(phone) < 12:
        return {"error": "Invalid phone number — use 10-digit mobile or E.164 format"}

    import os

    from app.config import get_settings
    from app.models import Call, CallDirection, CallStatus, LedgerEntry, LedgerKind
    from app.services.billing import balance_paise

    settings = get_settings()
    auth_id = os.getenv("PLIVO_AUTH_ID")
    if auth_id:
        from app.providers.plivo import PlivoTelephony

        telephony = PlivoTelephony(auth_id, os.environ["PLIVO_AUTH_TOKEN"], public_url=settings.public_url)
    else:
        from app.providers.mock import MockTelephony

        telephony = MockTelephony()

    with SessionLocal() as db:
        tenant_lock(db, tid)
        emp = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not emp:
            return {"error": "Employee not found"}

        active = capacity_used(db, tid)
        if active >= 5:
            return {"error": "This account already has five active calls"}

        if not greeting:
            extras = _setting(db, _tenant_setting_key(tid, "employee_extras"), {})
            emp_extra = extras.get(str(emp.id), {})
            greeting = emp_extra.get("greeting", "")

        if not emp.phone_number:
            emp.phone_number = os.getenv("VA_CALLER_ID") or "+911234567890"

        if balance_paise(db, tid) <= 0:
            db.add(
                LedgerEntry(
                    tenant_id=tid,
                    kind=LedgerKind.TOPUP,
                    amount_paise=100_000,
                    note="auto-topup",
                )
            )
            db.flush()

        lead = Lead(
            tenant_id=tid,
            employee_id=emp.id,
            phone_e164=phone,
            name=name,
            status=LeadStatus.NEW,
            source="single_call",
            next_attempt_at=_now(),
            metadata_json={"notes": notes} if notes else {},
        )
        db.add(lead)
        db.flush()

        now = _now()
        call = Call(
            tenant_id=tid,
            lead_id=lead.id,
            employee_id=emp.id,
            direction=CallDirection.OUTBOUND,
            status=CallStatus.DIALING,
            started_at=now,
            captured_fields={
                "phone": phone,
                "name": name,
                "notes": notes,
                "mode": mode,
                "greeting": greeting,
            },
        )
        job = reserve(db, lead, call, now)
        set_call_mode(call.id, mode)

        callback_url = f"{settings.public_url}/v1/plivo/status/{call.id}"
        result = send_reserved(db, job, telephony, phone, emp.phone_number, callback_url)

        _log(
            db,
            tid,
            "single_call.dialed",
            f"{name or phone} ({mode}) → {result.provider_call_id or 'mock'}",
            actor="dashboard",
        )
        db.commit()

        return {
            "ok": True,
            "lead_id": lead.id,
            "call_id": call.id,
            "dialed": [lead.id] if result.accepted else [],
            "phone": phone,
            "accepted": result.accepted,
            "provider_call_id": result.provider_call_id,
            "mode": mode,
            "greeting": greeting,
        }


EXCEL_CAMPAIGN_LINES = 5


@ops.post("/api/employees/{employee_id}/excel-campaign")
async def employee_excel_campaign(
    request: Request,
    employee_id: int,
    file: UploadFile = File(...),
    campaign_name: str = Form("Excel Campaign"),
    mode: str = Form("ai_agent"),
    greeting: str = Form(""),
):
    import openpyxl

    from app.dashboard import _to_e164
    from app.models import Campaign, CampaignStatus

    tid = _require_tid(request)

    with SessionLocal() as db:
        emp = db.query(AIEmployee).filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid).first()
        if not emp:
            return {"error": "Employee not found"}

    content = await file.read()
    filename = file.filename or "upload.xlsx"

    if filename.lower().endswith(".csv"):
        import csv

        rows_raw = list(csv.reader(content.decode("utf-8", errors="replace").splitlines()))
    else:
        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        ws = wb.active
        rows_raw = [[str(c if c is not None else "") for c in row] for row in ws.iter_rows(values_only=True)]

    if not rows_raw:
        return {"error": "File is empty"}

    headers = [str(h).strip().lower() for h in rows_raw[0]]
    phone_col = next(
        (
            i
            for i, h in enumerate(headers)
            if any(w in h for w in ("phone", "mobile", "number", "contact", "ph"))
        ),
        0,
    )
    name_col = next((i for i, h in enumerate(headers) if "name" in h), None)

    with SessionLocal() as db:
        cl = ContactList(
            tenant_id=tid,
            name=campaign_name,
            filename=filename,
            contact_count=0,
        )
        db.add(cl)
        db.flush()

        c = Campaign(
            tenant_id=tid,
            employee_id=employee_id,
            contact_list_id=cl.id,
            name=campaign_name,
            greeting=greeting or "",
            config={"mode": mode or "ai_agent"},
            status=CampaignStatus.RUNNING,
            launched_at=_now(),
        )
        db.add(c)
        db.flush()

        added = 0
        skipped = 0
        seen: set[str] = set()
        for row in rows_raw[1:]:
            if not row or len(row) <= phone_col:
                continue
            raw_phone = str(row[phone_col]).strip()
            if not raw_phone or raw_phone.lower() in ("none", "phone", "mobile", ""):
                continue
            phone = _to_e164(raw_phone)
            if len(phone) < 12:
                skipped += 1
                continue
            if phone in seen:
                skipped += 1
                continue
            seen.add(phone)
            name = (
                str(row[name_col]).strip()
                if name_col is not None and len(row) > name_col and row[name_col]
                else None
            )
            if name and name.lower() in ("name", "none", ""):
                name = None
            existing = db.query(Lead).filter(Lead.tenant_id == tid, Lead.phone_e164 == phone).first()
            if existing:
                if existing.status == LeadStatus.DNC:
                    skipped += 1
                    continue

                existing.employee_id, existing.campaign_id, existing.source = (
                    employee_id,
                    c.id,
                    f"list:{cl.id}",
                )
                existing.status, existing.attempts, existing.last_called_at = LeadStatus.NEW, 0, None
                existing.next_attempt_at = _now()
                existing.name = name or existing.name
                added += 1
                continue
            db.add(
                Lead(
                    tenant_id=tid,
                    employee_id=employee_id,
                    phone_e164=phone,
                    name=name,
                    status=LeadStatus.NEW,
                    source=f"list:{cl.id}",
                    campaign_id=c.id,
                    next_attempt_at=_now(),
                )
            )
            added += 1

        cl.contact_count = added
        _log(
            db,
            tid,
            "excel_campaign.launched",
            f"{campaign_name}: {added} contacts, {skipped} skipped",
            actor="dashboard",
        )
        db.commit()
        campaign_id = c.id

    if added > 0:
        import os
        from datetime import time as dtime

        from app.models import LedgerEntry, LedgerKind
        from app.services.billing import balance_paise

        with SessionLocal() as db2:
            emp2 = (
                db2.query(AIEmployee)
                .filter(AIEmployee.id == employee_id, AIEmployee.tenant_id == tid)
                .first()
            )
            if emp2:
                if not emp2.phone_number:
                    emp2.phone_number = os.getenv("VA_CALLER_ID") or "+911234567890"
                if balance_paise(db2, tid) <= 0:
                    db2.add(
                        LedgerEntry(
                            tenant_id=tid,
                            kind=LedgerKind.TOPUP,
                            amount_paise=100_000,
                            note="auto-topup",
                        )
                    )
                emp2.paused = False
                emp2.max_concurrency = min(5, max(emp2.max_concurrency, EXCEL_CAMPAIGN_LINES))

                emp2.window_start = dtime(0, 0)
                emp2.window_end = dtime(23, 59)
                db2.commit()

    from app.services.dial_queue import set_enabled

    if added > 0:
        set_enabled(tid, True)

    warning = (
        None
        if added
        else "no new contacts found in the file (only blanks, invalid numbers or Do-Not-Call numbers)"
    )
    return {"ok": True, "campaign_id": campaign_id, "added": added, "skipped": skipped, "warning": warning}


@ops.get("/api/analytics")
def analytics(request: Request):
    tid = _require_tid(request)
    with SessionLocal() as db:
        by_status = dict(
            db.query(Call.status, func.count(Call.id))
            .filter(Call.tenant_id == tid)
            .group_by(Call.status)
            .all()
        )
        by_outcome = dict(
            db.query(Call.outcome, func.count(Call.id))
            .filter(Call.tenant_id == tid)
            .group_by(Call.outcome)
            .all()
        )
        by_day = []
        today = _now().replace(hour=0, minute=0, second=0, microsecond=0)
        for i in range(13, -1, -1):
            start = today - timedelta(days=i)
            end = start + timedelta(days=1)
            by_day.append(
                {
                    "date": start.date().isoformat(),
                    "calls": db.query(Call)
                    .filter(Call.tenant_id == tid, Call.started_at >= start, Call.started_at < end)
                    .count(),
                    "booked": db.query(Appointment)
                    .filter(
                        Appointment.tenant_id == tid,
                        Appointment.created_at >= start,
                        Appointment.created_at < end,
                    )
                    .count(),
                }
            )
        return {
            "by_status": {k.value if hasattr(k, "value") else str(k): v for k, v in by_status.items()},
            "by_outcome": {str(k or "none"): v for k, v in by_outcome.items()},
            "by_day": by_day,
        }
