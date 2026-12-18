import logging
import os
import signal
import threading

from sqlalchemy import select

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.models import DialQueueState
from app.providers.mock import MockTelephony
from app.services.compliance import InMemoryDNDRegistry
from app.services.dial_queue import reconcile, utcnow
from app.services.scheduler import dispatch_due, explain_wait

logger = logging.getLogger(__name__)


def run_once(telephony):
    settings = get_settings()
    with SessionLocal() as db:
        tenants = db.scalars(select(DialQueueState.tenant_id).where(DialQueueState.enabled.is_(True))).all()
    for tenant_id in tenants:
        try:
            with SessionLocal() as db:
                reconcile(db, telephony, tenant_id)
                state = db.get(DialQueueState, tenant_id)
                if not state or not state.enabled:
                    continue
                report = dispatch_due(
                    db,
                    telephony,
                    InMemoryDNDRegistry(),
                    utcnow(),
                    f"{settings.public_url}/v1/plivo/status",
                    settings.retry_delay_minutes,
                    batch_size=5,
                    tenant_id=tenant_id,
                    require_enabled=True,
                    capacity_limit=min(5, max(1, int(os.getenv("VA_AUTO_CALL_LINES", "4")))),
                )
                state = db.get(DialQueueState, tenant_id)
                state.waiting = (
                    explain_wait(next(iter(report.skipped.values())))
                    if report.skipped and not report.dialed
                    else ""
                )
                db.commit()
        except Exception:
            logger.exception("Dial pass failed for tenant %s", tenant_id)


def main():
    logging.basicConfig(level=logging.INFO)
    init_db()
    settings = get_settings()
    if os.getenv("PLIVO_AUTH_ID"):
        from app.providers.plivo import PlivoTelephony

        telephony = PlivoTelephony(
            os.environ["PLIVO_AUTH_ID"], os.environ["PLIVO_AUTH_TOKEN"], settings.public_url
        )
    elif os.getenv("TESTING") == "1" or os.getenv("VA_DIAL_MOCK") == "1":
        telephony = MockTelephony()
    else:
        raise SystemExit("Configure Plivo credentials or explicitly set VA_DIAL_MOCK=1")
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    while not stop.is_set():
        run_once(telephony)
        stop.wait(settings.dial_poll_seconds)


if __name__ == "__main__":
    main()
