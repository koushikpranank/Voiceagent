import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, wait

from app.config import get_settings
from app.db import SessionLocal
from app.models import Call, CallSecondaryTranscript
from app.services.dial_queue import ACTIVE_CALLS
from app.streaming.call_recorder import save_recording

logger = logging.getLogger(__name__)
_recordings = ThreadPoolExecutor(max_workers=2, thread_name_prefix="call-recordings")
_qa = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bharat-postcall-qa")
_recording_slots = threading.BoundedSemaphore(get_settings().recording_pending_limit)
_qa_slots = threading.BoundedSemaphore(4)
_futures = set()
_lock = threading.Lock()


def _submit(pool, slots, function, *args):
    if not slots.acquire(blocking=False):
        logger.error("Post-call queue is full: %s", function.__name__)
        return False
    try:
        future = pool.submit(function, *args)
    except RuntimeError:
        slots.release()
        logger.exception("Post-call executor is unavailable")
        return False
    with _lock:
        _futures.add(future)

    def done(future):
        slots.release()
        with _lock:
            _futures.discard(future)
        if future.exception():
            logger.error("Post-call job failed: %s", function.__name__, exc_info=future.exception())

    future.add_done_callback(done)
    return True


def submit_recording(call_id, tenant_id, recorder, locale, *, ready=None):
    if recorder is None or not recorder.has_audio():
        return False
    return _submit(
        _recordings, _recording_slots, _store_recording, call_id, tenant_id, recorder, locale, ready
    )


def _store_recording(call_id, tenant_id, recorder, locale, ready):
    if ready is not None and not ready.wait(30):
        raise TimeoutError("Call teardown did not complete")
    name = save_recording(call_id, recorder, tenant_id=tenant_id)
    if not name:
        return
    with SessionLocal() as db:
        call = db.query(Call).filter_by(id=call_id, tenant_id=tenant_id).first()
        if call is None or call.status in ACTIVE_CALLS:
            return
        call.recording_file = name
        db.commit()
    if get_settings().bharat_postcall_qa:
        _submit(_qa, _qa_slots, _secondary_transcript, call_id, tenant_id, recorder.wav(), locale)


def _secondary_transcript(call_id, tenant_id, audio, locale):
    from sqlalchemy.exc import IntegrityError

    from app.providers.bharat import transcribe_recording

    with SessionLocal() as db:
        if db.query(CallSecondaryTranscript).filter_by(call_id=call_id).first():
            return
        call = db.query(Call).filter_by(id=call_id, tenant_id=tenant_id).first()
        if call is None or call.status in ACTIVE_CALLS:
            return
        db.add(CallSecondaryTranscript(call_id=call_id, tenant_id=tenant_id, locale=locale, status="pending"))
        try:
            db.commit()
        except IntegrityError:
            return

    async def recognize():
        async with asyncio.timeout(get_settings().bharat_qa_timeout_seconds):
            return await transcribe_recording(audio, locale)

    try:
        text, status = asyncio.run(recognize()), "completed"
    except Exception:
        logger.exception("Optional Bharat QA failed for call %s", call_id)
        text, status = "", "failed"
    with SessionLocal() as db:
        row = db.query(CallSecondaryTranscript).filter_by(call_id=call_id, tenant_id=tenant_id).one()
        row.text, row.status = text, status
        db.commit()


def drain():
    while True:
        with _lock:
            pending = tuple(_futures)
        if not pending:
            return
        wait(pending)
