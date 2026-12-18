from dataclasses import dataclass
from datetime import datetime, time, timezone

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import (
    AIEmployee,
    BharatGreeting,
    Call,
    CallDirection,
    CallStatus,
    Campaign,
    CampaignStatus,
    Lead,
    LeadStatus,
    Tenant,
)
from app.providers.base import TelephonyProvider
from app.services.billing import balance_paise
from app.services.compliance import DNDRegistry, check_lead, within_calling_window
from app.services.dial_queue import capacity_used, reserve, send_reserved, tenant_lock
from app.streaming.ws import set_call_mode


@dataclass
class DispatchReport:
    dialed: list[int]
    skipped: dict[int, str]


def dispatch_due(
    session: Session,
    telephony: TelephonyProvider,
    dnd: DNDRegistry,
    now: datetime,
    callback_url: str,
    retry_delay_minutes: int,
    batch_size: int = 50,
    *,
    tenant_id: int,
    capacity_limit: int = 5,
    require_enabled: bool = False,
) -> DispatchReport:
    tenant_lock(session, tenant_id)
    now = now.astimezone(timezone.utc).replace(tzinfo=None) if now.tzinfo else now
    ids = session.scalars(
        select(Lead.id)
        .outerjoin(Campaign, (Lead.campaign_id == Campaign.id) & (Campaign.tenant_id == tenant_id))
        .where(
            Lead.tenant_id == tenant_id,
            Lead.status.in_([LeadStatus.NEW, LeadStatus.QUEUED]),
            Lead.next_attempt_at <= now,
        )
        .where(or_(Lead.campaign_id.is_(None), Campaign.status == CampaignStatus.RUNNING))
        .order_by(Lead.next_attempt_at, Lead.id)
        .limit(max(batch_size * LOOKAHEAD_FACTOR, MIN_LOOKAHEAD))
    ).all()
    report = DispatchReport(dialed=[], skipped={})
    for lead_id in ids:
        if len(report.dialed) >= batch_size:
            break
        tenant_lock(session, tenant_id)
        session.expire_all()
        if require_enabled:
            from app.models import DialQueueState

            state = session.get(DialQueueState, tenant_id)
            if not state or not state.enabled:
                break
        lead = session.get(Lead, lead_id)
        if not lead or lead.tenant_id != tenant_id or lead.status not in (LeadStatus.NEW, LeadStatus.QUEUED):
            continue
        employee = session.get(AIEmployee, lead.employee_id)
        tenant = session.get(Tenant, tenant_id)
        camp = session.get(Campaign, lead.campaign_id) if lead.campaign_id else None
        if not employee or employee.tenant_id != tenant_id or not tenant:
            report.skipped[lead.id] = "missing_employee_or_tenant"
            continue
        if lead.campaign_id and (
            not camp or camp.tenant_id != tenant_id or camp.status != CampaignStatus.RUNNING
        ):
            continue
        if not employee.phone_number:
            report.skipped[lead.id] = "no_phone_number_assigned"
            continue
        if balance_paise(session, tenant_id) <= 0:
            report.skipped[lead.id] = "no_credits"
            continue
        in_flight = capacity_used(session, tenant_id)
        if in_flight >= min(employee.max_concurrency, capacity_limit, 5):
            report.skipped[lead.id] = "concurrency_limit"
            continue
        decision = check_lead(lead, employee, now, dnd, retry_delay_minutes)
        if not decision.allowed:
            report.skipped[lead.id] = decision.reason
            continue
        config = camp.config if camp and isinstance(camp.config, dict) else {}
        clip = None
        if config.get("bharat_greeting_id") is not None:
            clip = session.scalar(
                select(BharatGreeting).where(
                    BharatGreeting.id == config["bharat_greeting_id"],
                    BharatGreeting.tenant_id == tenant_id,
                    BharatGreeting.approved.is_(True),
                    BharatGreeting.locale == "te-IN",
                )
            )
            if clip is None or clip.text != (camp.greeting or "").strip():
                report.skipped[lead.id] = "unapproved_greeting"
                continue
        call_mode = config.get("mode", "ai_agent")
        captured = {
            "phone": lead.phone_e164,
            "name": lead.name,
            "mode": call_mode,
            "greeting": camp.greeting or "" if camp else "",
        }
        if clip is not None:
            captured["bharat_greeting_id"] = clip.id
            if clip.profile_id:
                captured["bharat_profile"] = clip.profile_reference
        call = Call(
            tenant_id=tenant_id,
            lead_id=lead.id,
            employee_id=employee.id,
            direction=CallDirection.OUTBOUND,
            status=CallStatus.DIALING,
            started_at=now,
            captured_fields=captured,
        )
        job = reserve(session, lead, call, now)
        if job is None:
            report.skipped[lead.id] = "lead_already_claimed"
            continue
        set_call_mode(call.id, call_mode)
        result = send_reserved(
            session,
            job,
            telephony,
            lead.phone_e164,
            employee.phone_number,
            callback_url,
            retry_delay_minutes=retry_delay_minutes,
        )
        if result.accepted:
            report.dialed.append(lead_id)
        else:
            report.skipped[lead_id] = "dial_uncertain" if result.uncertain else result.reason or "dial_failed"
    session.flush()
    return report


LOOKAHEAD_FACTOR = 10
MIN_LOOKAHEAD = 200


FULL_DAY = (time(0, 0), time(23, 59))

_WAIT_REASONS = {
    "unapproved_greeting": "review and approve the saved greeting before dialing",
    "outside_calling_window": "outside calling hours ({window}); calls start automatically when the window opens",
    "no_credits": "no credits left; add credits to start dialing",
    "no_phone_number_assigned": "the agent has no phone number assigned",
    "concurrency_limit": "all lines are busy; waiting for calls to finish",
    "max_attempts_reached": "these contacts have used all their call attempts",
    "too_soon_since_last_call": "waiting for the retry gap since the last call",
    "campaign_paused": "the agent is paused",
    "dnd_registry": "the numbers are on the Do-Not-Call list",
    "missing_employee_or_tenant": "the contacts have no agent assigned",
    "no_contacts": "there are no contacts to call",
}


def explain_wait(reason: str, employee: AIEmployee | None = None) -> str:
    window = "9:00-20:00"
    if employee is not None:
        window = f"{employee.window_start:%H:%M}-{employee.window_end:%H:%M} {employee.timezone}"
    return _WAIT_REASONS.get(reason, reason.replace("_", " ")).format(window=window)


def dial_blocker(session: Session, employee: AIEmployee | None, now: datetime) -> str | None:
    if employee is None:
        return explain_wait("missing_employee_or_tenant")
    if employee.paused:
        return explain_wait("campaign_paused")
    if not employee.phone_number:
        return explain_wait("no_phone_number_assigned")
    if balance_paise(session, employee.tenant_id) <= 0:
        return explain_wait("no_credits")
    if not within_calling_window(employee, now):
        return explain_wait("outside_calling_window", employee)
    return None


def employee_for_number(session: Session, phone_number: str) -> AIEmployee | None:
    return session.scalar(select(AIEmployee).where(AIEmployee.phone_number == phone_number))
