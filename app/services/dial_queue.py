from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import exists, func, or_, select, update

from app.config import get_settings
from app.models import Call, CallStatus, DialJob, DialQueueState, Lead, LeadStatus, Tenant

ACTIVE_CALLS = (CallStatus.DIALING, CallStatus.CONNECTED)
ACTIVE_JOBS = ("uncertain", "accepted")


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def tenant_lock(db, tenant_id):
    if type(tenant_id) is not int or tenant_id <= 0:
        raise ValueError("A positive tenant_id is required")
    db.flush()
    result = db.execute(update(Tenant).where(Tenant.id == tenant_id).values(id=Tenant.id))
    if not result.rowcount:
        raise ValueError("Tenant not found")


def capacity_used(db, tenant_id):
    uncertain = exists(
        select(DialJob.id).where(
            DialJob.call_id == Call.id, DialJob.tenant_id == tenant_id, DialJob.state == "uncertain"
        )
    )
    return db.scalar(
        select(func.count(Call.id)).where(
            Call.tenant_id == tenant_id, or_(Call.status.in_(ACTIVE_CALLS), uncertain)
        )
    )


def queue_state(db, tenant_id):
    tenant_lock(db, tenant_id)
    state = db.get(DialQueueState, tenant_id)
    if state is None:
        state = DialQueueState(tenant_id=tenant_id, enabled=False, total_dialed=0, waiting="")
        db.add(state)
        db.flush()
    return state


def set_enabled(tenant_id, enabled):
    from app.db import SessionLocal

    with SessionLocal() as db:
        state = queue_state(db, tenant_id)
        previous = state.enabled
        state.enabled = enabled
        db.commit()
    return {
        "status": "already_running" if enabled and previous else "started" if enabled else "stopped",
        **status(tenant_id),
    }


def status(tenant_id):
    from app.db import SessionLocal

    with SessionLocal() as db:
        state = db.get(DialQueueState, tenant_id)
        remaining = db.scalar(
            select(func.count(Lead.id)).where(
                Lead.tenant_id == tenant_id, Lead.status.in_((LeadStatus.NEW, LeadStatus.QUEUED))
            )
        )
        active = capacity_used(db, tenant_id)
        uncertain = db.scalar(
            select(func.count(DialJob.id)).where(DialJob.tenant_id == tenant_id, DialJob.state == "uncertain")
        )
        return {
            "active": bool(state and state.enabled),
            "remaining": remaining,
            "in_flight": active,
            "total_dialed": state.total_dialed if state else 0,
            "waiting": state.waiting if state else "",
            "uncertain": uncertain,
        }


def reserve(db, lead, call, now):
    job = db.scalar(select(DialJob).where(DialJob.lead_id == lead.id))
    if job and job.state == "uncertain":
        return None
    if job and job.state == "accepted":
        previous = db.get(Call, job.call_id)
        if previous and previous.status in ACTIVE_CALLS:
            return None
    db.add(call)
    db.flush()
    if job is None:
        job = DialJob(tenant_id=lead.tenant_id, lead_id=lead.id)
        db.add(job)
    job.call_id, job.token, job.state, job.error, job.updated_at = call.id, uuid4().hex, "uncertain", "", now
    lead.attempts += 1
    lead.last_called_at = now
    lead.status = LeadStatus.CALLING
    db.flush()
    return job


def send_reserved(db, job, telephony, phone, caller_id, callback_url, *, retry_delay_minutes=None):
    from app.providers.base import DialResult

    call_id, job_id, token, tenant_id = job.call_id, job.id, job.token, job.tenant_id
    db.commit()
    try:
        result = telephony.dial(phone, caller_id, callback_url, custom_field=str(call_id))
    except Exception:
        result = DialResult("", False, "dial_uncertain", uncertain=True)
    tenant_lock(db, tenant_id)
    db.expire_all()
    job = db.get(DialJob, job_id)
    call = db.get(Call, call_id)
    lead = db.get(Lead, job.lead_id)
    if job.token != token:
        db.rollback()
        return result
    if result.provider_call_id and not call.provider_call_id:
        call.provider_call_id = result.provider_call_id
    job.updated_at = utcnow()
    job.error = (result.reason or "")[:100]
    if call.status not in ACTIVE_CALLS:
        job.state = "finished"
    elif result.uncertain:
        job.state = "uncertain"
    elif result.accepted:
        job.state = "accepted"
        state = queue_state(db, tenant_id)
        state.total_dialed += 1
    else:
        job.state = "rejected"
        call.status = CallStatus.REFUSED
        call.ended_at = utcnow()
        if lead.status == LeadStatus.CALLING:
            lead.status = LeadStatus.QUEUED
            lead.next_attempt_at = utcnow() + timedelta(
                minutes=retry_delay_minutes
                if retry_delay_minutes is not None
                else get_settings().retry_delay_minutes
            )
        if result.reason == "refused":
            from app.models import AIEmployee

            employee = db.get(AIEmployee, call.employee_id)
            if employee and employee.tenant_id == tenant_id:
                employee.paused = True
    db.commit()
    return result


def reconcile(db, telephony, tenant_id):
    cutoff = utcnow() - timedelta(seconds=get_settings().dial_reconcile_seconds)
    jobs = db.scalars(
        select(DialJob)
        .where(DialJob.tenant_id == tenant_id, DialJob.state.in_(ACTIVE_JOBS), DialJob.updated_at <= cutoff)
        .limit(50)
    ).all()
    for job in jobs:
        call = db.get(Call, job.call_id)
        if not call or call.tenant_id != tenant_id:
            continue
        if call.status not in ACTIVE_CALLS and job.state == "accepted":
            job.state = "finished"
            db.commit()
            continue
        lookup = getattr(telephony, "reconcile", None)
        result = lookup(call) if lookup else None
        if not result or result.status == "unknown":
            job.updated_at = utcnow()
            db.commit()
            continue
        tenant_lock(db, tenant_id)
        db.refresh(call)
        db.refresh(job)
        if result.provider_call_id:
            call.provider_call_id = result.provider_call_id
        if result.status == "completed":
            if call.status in ACTIVE_CALLS:
                call.status = CallStatus.COMPLETED
                call.ended_at = utcnow()
            lead = db.get(Lead, job.lead_id)
            if lead and lead.tenant_id == tenant_id and lead.status == LeadStatus.CALLING:
                lead.status = LeadStatus.DONE
            job.state = "finished"
        elif result.status == "active":
            job.state = "accepted"
        job.updated_at = utcnow()
        db.commit()


def delete_dependencies(db, tenant_id, call_ids):
    from fastapi import HTTPException

    from app.models import CallSecondaryTranscript

    tenant_lock(db, tenant_id)
    uncertain = db.scalar(
        select(DialJob.id)
        .where(DialJob.tenant_id == tenant_id, DialJob.call_id.in_(call_ids), DialJob.state == "uncertain")
        .limit(1)
    )
    active = db.scalar(
        select(Call.id)
        .where(Call.tenant_id == tenant_id, Call.id.in_(call_ids), Call.status.in_(ACTIVE_CALLS))
        .limit(1)
    )
    if uncertain or active:
        raise HTTPException(
            409, "End active calls and reconcile uncertain dials before deleting their history"
        )
    db.query(CallSecondaryTranscript).filter(
        CallSecondaryTranscript.tenant_id == tenant_id, CallSecondaryTranscript.call_id.in_(call_ids)
    ).delete(synchronize_session=False)
    db.query(DialJob).filter(DialJob.tenant_id == tenant_id, DialJob.call_id.in_(call_ids)).delete(
        synchronize_session=False
    )
