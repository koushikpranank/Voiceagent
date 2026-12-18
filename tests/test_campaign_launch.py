from datetime import datetime, time, timedelta, timezone

from app.db import SessionLocal
from app.models import AIEmployee, ContactList, Lead, LeadStatus, LedgerEntry, LedgerKind
from app.services.scheduler import FULL_DAY, dial_blocker, explain_wait


def login(client):
    assert (
        client.post(
            "/dashboard/api/auth/login", json={"email": "admin@suma.ai", "password": "suma2026"}
        ).status_code
        == 200
    )


def stop_dialer(tid: int) -> None:
    from app.services.dial_queue import set_enabled

    set_enabled(tid, False)


def agent_with_list(client, *, window: tuple[time, time], attempts: int) -> tuple[int, int, int]:
    eid = client.post("/dashboard/api/employees", json={"name": "Suma"}).json()["id"]
    with SessionLocal() as db:
        emp = db.get(AIEmployee, eid)
        emp.phone_number, emp.window_start, emp.window_end = "+914000000000", *window
        db.add(LedgerEntry(tenant_id=emp.tenant_id, kind=LedgerKind.TOPUP, amount_paise=10_000))
        cl = ContactList(tenant_id=emp.tenant_id, name="List", filename="list.csv", contact_count=2)
        db.add(cl)
        db.flush()
        for n in range(2):
            db.add(
                Lead(
                    tenant_id=emp.tenant_id,
                    employee_id=eid,
                    phone_e164=f"+9199999000{n}",
                    status=LeadStatus.DONE,
                    source=f"list:{cl.id}",
                    attempts=attempts,
                    next_attempt_at=datetime.utcnow(),
                )
            )
        db.commit()
        return eid, cl.id, emp.tenant_id


def test_launch_opens_calling_to_any_hour_and_resets_attempts(client):
    login(client)
    now_ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    closed = (time((now_ist.hour + 2) % 24, 0), time((now_ist.hour + 3) % 24, 0))
    eid, list_id, tid = agent_with_list(client, window=closed, attempts=3)
    cid = client.post(
        "/dashboard/api/campaigns", json={"name": "Night", "employee_id": eid, "contact_list_id": list_id}
    ).json()["id"]
    try:
        r = client.post(f"/dashboard/api/campaigns/{cid}/launch").json()
    finally:
        stop_dialer(tid)
    assert r["ok"] and r["warning"] is None
    with SessionLocal() as db:
        assert (db.get(AIEmployee, eid).window_start, db.get(AIEmployee, eid).window_end) == FULL_DAY
        leads = db.query(Lead).filter(Lead.source == f"list:{list_id}").all()
        assert {(lead.status, lead.attempts) for lead in leads} == {(LeadStatus.NEW, 0)}


def test_blocked_contacts_do_not_starve_a_newer_campaign(session):
    from app.models import Tenant
    from app.providers.mock import MockTelephony
    from app.services.compliance import InMemoryDNDRegistry
    from app.services.scheduler import dispatch_due

    tenant = Tenant(name="T", api_key_hash="h-starve", webhook_secret="s")
    session.add(tenant)
    session.flush()
    blocked = AIEmployee(tenant_id=tenant.id, name="Old", script="", phone_number=None, max_concurrency=40)
    ready = AIEmployee(
        tenant_id=tenant.id,
        name="New",
        script="",
        phone_number="+914000000000",
        max_concurrency=40,
        window_start=time(0, 0),
        window_end=time(23, 59),
    )
    session.add_all(
        [blocked, ready, LedgerEntry(tenant_id=tenant.id, kind=LedgerKind.TOPUP, amount_paise=10_000)]
    )
    session.flush()
    old = datetime.utcnow() - timedelta(hours=1)
    for n in range(5):
        session.add(
            Lead(
                tenant_id=tenant.id,
                employee_id=blocked.id,
                phone_e164=f"+9188888000{n}",
                status=LeadStatus.NEW,
                next_attempt_at=old,
            )
        )
    session.add(
        Lead(
            tenant_id=tenant.id,
            employee_id=ready.id,
            phone_e164="+917777700000",
            status=LeadStatus.NEW,
            next_attempt_at=datetime.utcnow(),
        )
    )
    session.commit()
    report = dispatch_due(
        session,
        telephony=MockTelephony(),
        dnd=InMemoryDNDRegistry(),
        now=datetime.now(timezone.utc),
        callback_url="http://x/status",
        retry_delay_minutes=30,
        batch_size=2,
        tenant_id=tenant.id,
    )
    assert len(report.dialed) == 1 and len(report.skipped) == 5


def test_only_contacts_of_running_campaigns_are_dialed(session):
    from app.models import Campaign, CampaignStatus, Tenant
    from app.providers.mock import MockTelephony
    from app.services.compliance import InMemoryDNDRegistry
    from app.services.scheduler import dispatch_due

    tenant = Tenant(name="T", api_key_hash="h-running", webhook_secret="s")
    session.add(tenant)
    session.flush()
    agent = AIEmployee(
        tenant_id=tenant.id,
        name="A",
        script="",
        phone_number="+914000000000",
        max_concurrency=40,
        window_start=time(0, 0),
        window_end=time(23, 59),
    )
    session.add_all([agent, LedgerEntry(tenant_id=tenant.id, kind=LedgerKind.TOPUP, amount_paise=10_000)])
    session.flush()
    live = Campaign(tenant_id=tenant.id, employee_id=agent.id, name="Live", status=CampaignStatus.RUNNING)
    paused = Campaign(tenant_id=tenant.id, employee_id=agent.id, name="Old", status=CampaignStatus.PAUSED)
    session.add_all([live, paused])
    session.flush()
    due = datetime.utcnow() - timedelta(minutes=1)
    for phone, campaign in (("+917000000001", live), ("+917000000002", paused), ("+917000000003", None)):
        session.add(
            Lead(
                tenant_id=tenant.id,
                employee_id=agent.id,
                phone_e164=phone,
                status=LeadStatus.NEW,
                campaign_id=campaign.id if campaign else None,
                next_attempt_at=due,
            )
        )
    session.commit()
    report = dispatch_due(
        session,
        telephony=MockTelephony(),
        dnd=InMemoryDNDRegistry(),
        now=datetime.now(timezone.utc),
        callback_url="http://x/status",
        retry_delay_minutes=30,
        tenant_id=tenant.id,
    )
    dialed = {session.get(Lead, lead_id).phone_e164 for lead_id in report.dialed}
    assert dialed == {"+917000000001", "+917000000003"}


def test_pausing_one_campaign_leaves_the_agent_free_for_others(client):
    login(client)
    eid = client.post("/dashboard/api/employees", json={"name": "Suma"}).json()["id"]
    old = client.post(
        "/dashboard/api/campaigns", json={"name": "Old", "employee_id": eid, "status": "running"}
    ).json()["id"]
    assert client.post(f"/dashboard/api/campaigns/{old}/pause").json()["status"] == "paused"
    with SessionLocal() as db:
        assert not db.get(AIEmployee, eid).paused


def test_outside_calling_hours_is_explained_in_plain_words():
    emp = AIEmployee(
        tenant_id=1,
        name="A",
        script="",
        window_start=time(9, 0),
        window_end=time(20, 0),
        timezone="Asia/Kolkata",
    )
    assert explain_wait("outside_calling_window", emp).startswith(
        "outside calling hours (09:00-20:00 Asia/Kolkata)"
    )


def test_launch_with_nobody_to_call_says_so(client):
    login(client)
    cid = client.post("/dashboard/api/campaigns", json={"name": "Empty"}).json()["id"]
    r = client.post(f"/dashboard/api/campaigns/{cid}/launch").json()
    assert r["warning"] == explain_wait("no_contacts")


def test_excel_upload_requeues_a_number_that_was_called_before(client):
    login(client)
    eid, _, tid = agent_with_list(client, window=(time(0, 0), time(23, 59)), attempts=3)
    csv = b"name,phone\nRavi,+919999900000\n"
    try:
        r = client.post(
            f"/dashboard/api/employees/{eid}/excel-campaign",
            files={"file": ("list.csv", csv, "text/csv")},
            data={"campaign_name": "Again"},
        ).json()
    finally:
        stop_dialer(tid)
    assert r["added"] == 1 and r["warning"] is None
    with SessionLocal() as db:
        lead = db.query(Lead).filter(Lead.phone_e164 == "+919999900000").one()
        assert (lead.status, lead.attempts, lead.campaign_id) == (LeadStatus.NEW, 0, r["campaign_id"])


def test_dial_blocker_names_the_first_thing_in_the_way(session):
    emp = AIEmployee(
        tenant_id=1,
        name="A",
        script="",
        window_start=time(0, 0),
        window_end=time(23, 59),
        timezone="Asia/Kolkata",
        paused=False,
        phone_number=None,
    )
    assert dial_blocker(session, emp, datetime.now(timezone.utc)) == explain_wait("no_phone_number_assigned")
    emp.phone_number = "+914000000000"
    assert dial_blocker(session, emp, datetime.now(timezone.utc)) == explain_wait("no_credits")
