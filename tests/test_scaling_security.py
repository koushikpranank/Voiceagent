import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from types import SimpleNamespace

import httpx
from sqlalchemy import event

from app.api.deps import hash_key
from app.db import SessionLocal, engine
from app.models import (
    AIEmployee,
    Call,
    CallStatus,
    CallTurn,
    Campaign,
    CampaignStatus,
    DialJob,
    Lead,
    LeadStatus,
    LedgerEntry,
    LedgerKind,
    Tenant,
)
from app.providers.mock import MockTelephony
from app.providers.plivo import PlivoTelephony
from app.services.compliance import InMemoryDNDRegistry
from app.services.dial_queue import reconcile, set_enabled, status
from app.services.scheduler import dispatch_due


def seed(db, name="one", concurrency=1, leads=1):
    tenant = Tenant(name=name, api_key_hash=hash_key(name), webhook_secret=name)
    db.add(tenant)
    db.flush()
    employee = AIEmployee(
        tenant_id=tenant.id,
        name=name,
        script="Test",
        phone_number="+918012345678",
        max_concurrency=concurrency,
        window_start=time(0),
        window_end=time(23, 59),
    )
    db.add(employee)
    db.add(LedgerEntry(tenant_id=tenant.id, kind=LedgerKind.TOPUP, amount_paise=10000))
    db.flush()
    for number in range(leads):
        db.add(
            Lead(
                tenant_id=tenant.id,
                employee_id=employee.id,
                phone_e164=f"+91900000{tenant.id:02}{number:02}",
                next_attempt_at=datetime.utcnow() - timedelta(minutes=1),
            )
        )
    db.commit()
    return tenant.id, employee.id


def dispatch(db, tid, provider):
    return dispatch_due(
        db, provider, InMemoryDNDRegistry(), datetime.utcnow(), "https://local/status", 30, tenant_id=tid
    )


def test_scheduler_and_dispatch_route_cannot_dial_other_tenants(client):
    with SessionLocal() as db:
        first, employee = seed(db)
        second, _ = seed(db, "two")
    result = client.post("/v1/dispatch", headers={"X-API-Key": "one"})
    assert result.status_code == 200
    with SessionLocal() as db:
        assert {c.tenant_id for c in db.query(Call).all()} == {first}
        assert db.query(Lead).filter_by(tenant_id=second).one().status == LeadStatus.NEW
        assert len(result.json()["dialed"]) == 1
    with SessionLocal() as db:
        corrupted = db.query(Lead).filter_by(tenant_id=second).one()
        corrupted.employee_id = employee
        db.commit()
        assert dispatch(db, second, MockTelephony()).dialed == []
        assert db.query(Call).filter_by(tenant_id=second).count() == 0


def test_cross_tenant_campaign_reference_is_never_dispatched(session):
    first, _ = seed(session)
    second, _ = seed(session, "two")
    campaign = Campaign(tenant_id=second, name="Foreign", status=CampaignStatus.RUNNING)
    session.add(campaign)
    session.flush()
    session.query(Lead).filter_by(tenant_id=first).one().campaign_id = campaign.id
    session.commit()
    assert dispatch(session, first, MockTelephony()).dialed == []
    assert session.query(Call).count() == 0


def test_atomic_claim_and_capacity_survive_simultaneous_workers(session):
    tid, _ = seed(session, leads=2)
    entered, release = threading.Event(), threading.Event()

    class BlockingProvider(MockTelephony):
        def dial(self, *args, **kwargs):
            with SessionLocal() as db:
                assert db.query(Call).filter_by(tenant_id=tid, status=CallStatus.DIALING).count() == 1
                assert db.query(DialJob).filter_by(tenant_id=tid, state="uncertain").count() == 1
            entered.set()
            assert release.wait(5)
            return super().dial(*args, **kwargs)

    provider = BlockingProvider()

    def run():
        with SessionLocal() as db:
            return dispatch(db, tid, provider)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(run)
        assert entered.wait(5)
        try:
            second = workers.submit(run).result(timeout=5)
            assert not second.dialed
        finally:
            release.set()
        assert len(first.result(timeout=5).dialed) == 1
    session.expire_all()
    assert session.query(Call).count() == 1
    assert len(provider.dialed) == 1


def test_uncertain_attempt_is_not_redialed_after_restart_or_requeue(session):
    tid, _ = seed(session)

    class LostResponse(MockTelephony):
        def dial(self, *args, **kwargs):
            raise httpx.ReadTimeout("response was lost")

    result = dispatch(session, tid, LostResponse())
    assert list(result.skipped.values()) == ["dial_uncertain"]
    job = session.query(DialJob).one()
    assert job.state == "uncertain"
    lead = session.query(Lead).one()
    lead.status = LeadStatus.NEW
    session.query(Call).one().status = CallStatus.FAILED
    session.commit()
    other = MockTelephony()
    assert dispatch(session, tid, other).dialed == []
    assert other.dialed == []
    assert session.query(Call).count() == 1
    call = session.query(Call).one()
    call.provider_call_id = "actual-call-uuid"
    job.updated_at = datetime.utcnow() - timedelta(minutes=5)
    session.commit()
    requests = []

    def cdr(request):
        requests.append(request)
        return httpx.Response(200, json={"call_uuid": "actual-call-uuid", "end_time": "2026-12-18 12:00:00"})

    provider = PlivoTelephony(
        "test", "test", "https://local", client=httpx.Client(transport=httpx.MockTransport(cdr))
    )
    reconcile(session, provider, tid)
    session.expire_all()
    assert requests
    assert session.query(Call).one().status == CallStatus.FAILED
    assert session.query(DialJob).one().state == "finished"


def test_plivo_unknown_and_server_failures_preserve_uncertainty():
    provider = PlivoTelephony(
        "test",
        "test",
        "https://local",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))),
    )
    assert provider.dial("+919000000001", "+918000000001", "status", "1").uncertain
    assert provider.reconcile(SimpleNamespace(provider_call_id="request-not-call-uuid")).status == "unknown"
    assert provider.reconcile(SimpleNamespace(provider_call_id=None)).status == "unknown"


def test_queue_enablement_is_durable_and_tenant_scoped(session):
    first, _ = seed(session)
    second, _ = seed(session, "two")
    set_enabled(first, True)
    assert status(first)["active"] is True
    assert status(second)["active"] is False
    set_enabled(first, False)
    assert status(first)["active"] is False


def test_history_is_paginated_lightweight_and_detail_is_tenant_scoped(client):
    assert (
        client.post(
            "/dashboard/api/auth/login", json={"email": "admin@suma.ai", "password": "suma2026"}
        ).status_code
        == 200
    )
    tid = client.get("/dashboard/api/auth/me").json()["tenant_id"]
    with SessionLocal() as db:
        employee = AIEmployee(tenant_id=tid, name="History", script="Test")
        db.add(employee)
        db.flush()
        for _ in range(7):
            call = Call(
                tenant_id=tid,
                employee_id=employee.id,
                status=CallStatus.COMPLETED,
                summary="large summary" * 1000,
            )
            db.add(call)
            db.flush()
            db.add(CallTurn(call_id=call.id, role="caller", text="Private full transcript" * 500))
        other, agent = seed(db, "other-history", leads=0)
        foreign = Call(tenant_id=other, employee_id=agent, status=CallStatus.COMPLETED)
        db.add(foreign)
        db.commit()
        foreign_id = foreign.id
    statements = []

    def query(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", query)
    try:
        first = client.get("/dashboard/api/calls?page=1&page_size=3")
    finally:
        event.remove(engine, "before_cursor_execute", query)
    second = client.get("/dashboard/api/calls?page=2&page_size=3")
    assert len(first.json()) == len(second.json()) == 3
    assert first.headers["x-total-count"] == "7"
    assert first.headers["x-has-more"] == "true"
    assert not ({c["id"] for c in first.json()} & {c["id"] for c in second.json()})
    assert all("turns" not in c and "summary" not in c and c["turn_count"] == 1 for c in first.json())
    assert not any("call_turns.text" in q or "calls.summary" in q for q in statements)
    detail = client.get(f"/dashboard/api/calls/{first.json()[0]['id']}")
    assert detail.json()["turns"][0]["text"].startswith("Private full transcript")
    assert client.get(f"/dashboard/api/calls/{foreign_id}").status_code == 404
    assert client.get("/dashboard/api/calls?page=0").status_code == 422
    assert client.get("/dashboard/api/calls?page_size=1000").status_code == 422


def test_auto_worker_obeys_durable_stop_between_claims(session):
    tid, _ = seed(session, concurrency=3, leads=3)
    set_enabled(tid, True)

    class StopsQueue(MockTelephony):
        def dial(self, *args, **kwargs):
            set_enabled(tid, False)
            return super().dial(*args, **kwargs)

    provider = StopsQueue()
    report = dispatch_due(
        session,
        provider,
        InMemoryDNDRegistry(),
        datetime.utcnow(),
        "status",
        30,
        tenant_id=tid,
        require_enabled=True,
    )
    assert len(report.dialed) == 1 and len(provider.dialed) == 1
    assert not status(tid)["active"]


def test_scheduler_requires_approved_matching_static_greeting(session):
    from app.models import BharatGreeting

    tid, employee = seed(session)
    clip = BharatGreeting(tenant_id=tid, text="approved text", voice="bhavana", pcm=b"unit", approved=False)
    session.add(clip)
    session.flush()
    campaign = Campaign(
        tenant_id=tid,
        employee_id=employee,
        name="Approval gate",
        status=CampaignStatus.RUNNING,
        greeting=clip.text,
        config={"mode": "recorded_audio", "bharat_greeting_id": clip.id},
    )
    session.add(campaign)
    session.flush()
    session.query(Lead).one().campaign_id = campaign.id
    session.commit()
    report = dispatch(session, tid, MockTelephony())
    assert not report.dialed and list(report.skipped.values()) == ["unapproved_greeting"]
    assert session.query(Call).count() == 0
    clip.approved = True
    session.commit()
    assert len(dispatch(session, tid, MockTelephony()).dialed) == 1


def test_definitive_rejection_uses_the_requested_retry_delay(session):
    from app.providers.base import DialResult

    tid, _ = seed(session)

    class Rejected(MockTelephony):
        def dial(self, *args, **kwargs):
            return DialResult("", False, "http_400")

    before = datetime.utcnow()
    result = dispatch_due(session, Rejected(), InMemoryDNDRegistry(), before, "status", 7, tenant_id=tid)
    lead = session.query(Lead).one()
    assert not result.dialed and lead.status == LeadStatus.QUEUED
    assert before + timedelta(minutes=7) <= lead.next_attempt_at < before + timedelta(minutes=8)
