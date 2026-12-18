import io
import threading
from types import SimpleNamespace

import pytest

from app.db import SessionLocal
from app.models import AIEmployee, Call, CallSecondaryTranscript, CallStatus, CallTurn, Tenant
from app.services import postcall, recording_store
from app.streaming.call_recorder import RATE, CallRecorder


def ended_call():
    with SessionLocal() as db:
        tenant = Tenant(name="Recording", api_key_hash="recording-key", webhook_secret="test")
        db.add(tenant)
        db.flush()
        employee = AIEmployee(tenant_id=tenant.id, name="Test", script="Test")
        db.add(employee)
        db.flush()
        call = Call(
            tenant_id=tenant.id,
            employee_id=employee.id,
            status=CallStatus.COMPLETED,
            outcome="appointment_booked",
            summary="Primary outcome",
        )
        db.add(call)
        db.flush()
        db.add(CallTurn(call_id=call.id, role="caller", text="Primary transcript"))
        db.commit()
        return call.id, tenant.id


def recorder():
    result = CallRecorder()
    result.start(0)
    result.caller((500).to_bytes(2, "little", signed=True) * RATE)
    return result


def test_postcall_storage_and_secondary_transcript_preserve_primary_data(monkeypatch, tmp_path):
    call_id, tid = ended_call()
    monkeypatch.setenv("VA_RECORDINGS_DIR", str(tmp_path))
    monkeypatch.setenv("VA_RECORDING_STORAGE", "local")
    monkeypatch.setattr(
        postcall,
        "get_settings",
        lambda: SimpleNamespace(bharat_postcall_qa=True, bharat_qa_timeout_seconds=1),
    )
    from app.providers import bharat

    async def recognize(audio, locale):
        assert audio.startswith(b"RIFF") and locale == "te-IN"
        return "Secondary QA transcript"

    monkeypatch.setattr(bharat, "transcribe_recording", recognize)
    ready = threading.Event()
    assert postcall.submit_recording(call_id, tid, recorder(), "te-IN", ready=ready)
    assert not list(tmp_path.rglob("*.wav"))
    ready.set()
    postcall.drain()
    with SessionLocal() as db:
        call = db.get(Call, call_id)
        assert call.outcome == "appointment_booked" and call.summary == "Primary outcome"
        assert db.query(CallTurn).filter_by(call_id=call_id).one().text == "Primary transcript"
        assert call.recording_file == f"tenant_{tid}/call_{call_id}.wav"
        qa = db.get(CallSecondaryTranscript, call_id)
        assert qa.text == "Secondary QA transcript" and qa.status == "completed" and qa.tenant_id == tid
        assert (tmp_path / call.recording_file).read_bytes().startswith(b"RIFF")


def test_optional_qa_failure_does_not_touch_booking_or_live_transcript(monkeypatch):
    call_id, tid = ended_call()
    from app.providers import bharat

    async def unavailable(*args):
        raise TimeoutError("Bharat unavailable")

    monkeypatch.setattr(bharat, "transcribe_recording", unavailable)
    monkeypatch.setattr(postcall, "get_settings", lambda: SimpleNamespace(bharat_qa_timeout_seconds=0.1))
    postcall._secondary_transcript(call_id, tid, b"unit-fixture", "te-IN")
    with SessionLocal() as db:
        assert db.get(CallSecondaryTranscript, call_id).status == "failed"
        assert db.get(Call, call_id).outcome == "appointment_booked"
        assert db.query(CallTurn).filter_by(call_id=call_id).one().text == "Primary transcript"


def test_recording_jobs_are_bounded_and_do_not_wait_on_storage(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow_save(*args, **kwargs):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(postcall, "save_recording", slow_save)
    monkeypatch.setattr(postcall, "_recording_slots", threading.BoundedSemaphore(1))
    try:
        assert postcall.submit_recording(1, 1, recorder(), "te-IN")
        assert entered.wait(3)
        assert not postcall.submit_recording(2, 1, recorder(), "te-IN")
    finally:
        release.set()
        postcall.drain()


def test_private_s3_keys_encryption_streaming_and_local_path_safety(monkeypatch, tmp_path):
    writes = []

    class Body:
        def iter_chunks(self, chunk_size):
            yield b"private-wav"

        def close(self):
            pass

    fake = SimpleNamespace(
        put_object=lambda **kwargs: writes.append(kwargs), get_object=lambda **kwargs: {"Body": Body()}
    )
    monkeypatch.setattr(recording_store, "s3_client", lambda *args: fake)
    settings = SimpleNamespace(
        recording_s3_bucket="private-test",
        recording_s3_prefix="calls",
        recording_s3_kms_key="",
        recording_s3_endpoint="https://storage.test",
        recording_s3_region="test-region",
    )
    store = recording_store.S3RecordingStore(settings)
    store.put("tenant_2/call_3.wav", b"private-wav")
    assert writes[0]["Key"] == "calls/tenant_2/call_3.wav"
    assert writes[0]["ServerSideEncryption"] == "AES256"
    assert writes[0].get("ACL") is None
    assert store.response("tenant_2/call_3.wav", "call_3.wav").headers["cache-control"] == "private, no-store"
    with pytest.raises(ValueError):
        store.put("../call_3.wav", b"no")
    local = recording_store.LocalRecordingStore(tmp_path)
    assert local.path("../../private.wav") is None
    local.put("tenant_2/call_3.wav", b"private-wav")
    assert (tmp_path / "tenant_2/call_3.wav").read_bytes() == b"private-wav"


def test_s3_adapter_uses_real_sdk_with_private_encrypted_objects(monkeypatch):
    pytest.importorskip("boto3")
    import asyncio

    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unit-test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit-test")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    settings = SimpleNamespace(
        recording_s3_bucket="private-unit-test",
        recording_s3_prefix="recordings",
        recording_s3_kms_key="",
        recording_s3_endpoint="https://s3.unit-test.invalid",
        recording_s3_region="us-east-1",
    )
    store = recording_store.S3RecordingStore(settings)
    payload = b"private-wav"
    key = "recordings/tenant_1/call_2.wav"
    with Stubber(store.client) as stub:
        stub.add_response(
            "put_object",
            {},
            {
                "Bucket": settings.recording_s3_bucket,
                "Key": key,
                "Body": payload,
                "ContentType": "audio/wav",
                "ServerSideEncryption": "AES256",
            },
        )
        stub.add_response(
            "get_object",
            {"Body": StreamingBody(io.BytesIO(payload), len(payload))},
            {"Bucket": settings.recording_s3_bucket, "Key": key},
        )
        store.put("tenant_1/call_2.wav", payload)
        response = store.response("tenant_1/call_2.wav", "call_2.wav")

        async def consume():
            return b"".join([chunk async for chunk in response.body_iterator])

        assert asyncio.run(consume()) == payload
        stub.assert_no_pending_responses()
