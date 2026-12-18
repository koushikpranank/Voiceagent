from types import SimpleNamespace

from fastapi import HTTPException
from sqlalchemy import and_, func, select

from app.db import SessionLocal
from app.models import Call, CallSecondaryTranscript, CallTurn, Lead
from app.streaming.call_recorder import recording_url


def call_summaries(tenant_id, response, page, page_size):
    with SessionLocal() as db:
        total = db.scalar(select(func.count(Call.id)).where(Call.tenant_id == tenant_id))
        turns = (
            select(func.count(CallTurn.id))
            .where(CallTurn.call_id == Call.id)
            .correlate(Call)
            .scalar_subquery()
        )
        rows = db.execute(
            select(
                Call.id,
                Call.status,
                Call.outcome,
                Call.billed_seconds,
                Call.started_at,
                Call.ended_at,
                Call.recording_file,
                Lead.phone_e164,
                Lead.name,
                Call.captured_fields["phone"].as_string().label("phone"),
                Call.captured_fields["name"].as_string().label("contact_name"),
                turns.label("turn_count"),
            )
            .outerjoin(Lead, and_(Lead.id == Call.lead_id, Lead.tenant_id == tenant_id))
            .where(Call.tenant_id == tenant_id)
            .order_by(Call.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
        response.headers.update(
            {
                "X-Total-Count": str(total),
                "X-Page": str(page),
                "X-Page-Size": str(page_size),
                "X-Has-More": str(page * page_size < total).lower(),
            }
        )
        return [
            {
                "id": c.id,
                "phone": c.phone_e164 or c.phone or "—",
                "name": c.name or c.contact_name or "—",
                "status": c.status.value,
                "outcome": c.outcome or "—",
                "duration": c.billed_seconds or 0,
                "started": c.started_at.isoformat() if c.started_at else None,
                "started_at": c.started_at.isoformat() if c.started_at else None,
                "ended": c.ended_at.isoformat() if c.ended_at else None,
                "turn_count": c.turn_count,
                "recording": recording_url(SimpleNamespace(id=c.id, recording_file=c.recording_file)),
            }
            for c in rows
        ]


def call_details(tenant_id, call_id):
    with SessionLocal() as db:
        call = db.scalar(select(Call).where(Call.id == call_id, Call.tenant_id == tenant_id))
        if call is None:
            raise HTTPException(404, "Call not found")
        lead = (
            db.scalar(select(Lead).where(Lead.id == call.lead_id, Lead.tenant_id == tenant_id))
            if call.lead_id
            else None
        )
        turns = db.scalars(select(CallTurn).where(CallTurn.call_id == call.id).order_by(CallTurn.id)).all()
        qa = db.scalar(
            select(CallSecondaryTranscript).where(
                CallSecondaryTranscript.call_id == call.id, CallSecondaryTranscript.tenant_id == tenant_id
            )
        )
        captured = call.captured_fields or {}
        return {
            "id": call.id,
            "phone": lead.phone_e164 if lead else captured.get("phone", "—"),
            "name": lead.name if lead else captured.get("name", "—"),
            "status": call.status.value,
            "outcome": call.outcome or "—",
            "duration": call.billed_seconds or 0,
            "started": call.started_at.isoformat() if call.started_at else None,
            "summary": call.summary,
            "bharat_profile": captured.get("bharat_profile"),
            "turns": [{"role": t.role, "text": t.text} for t in turns],
            "recording": recording_url(call),
            "secondary_transcript": {
                "text": qa.text,
                "locale": qa.locale,
                "status": qa.status,
                "model_version": qa.model_version,
            }
            if qa
            else None,
        }
