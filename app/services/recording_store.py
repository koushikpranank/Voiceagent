import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.config import get_settings


class RecordingStore(Protocol):
    def put(self, key: str, audio: bytes) -> None: ...
    def response(self, key: str, filename: str): ...


def valid_key(key):
    return isinstance(key, str) and bool(re.fullmatch(r"(?:tenant_[1-9][0-9]*/)?call_[1-9][0-9]*\.wav", key))


class LocalRecordingStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, key):
        if not valid_key(key):
            return None
        path = (self.root / key).resolve()
        return path if path.is_relative_to(self.root) else None

    def put(self, key, audio):
        path = self.path(key)
        if path is None:
            raise ValueError("Invalid recording key")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = path.with_suffix("." + uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as output:
                os.chmod(temporary, 0o600)
                output.write(audio)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def response(self, key, filename):
        path = self.path(key)
        if path is None or not path.is_file():
            raise HTTPException(404, "No recording for this call")
        return FileResponse(
            path, media_type="audio/wav", filename=filename, headers={"Cache-Control": "private, no-store"}
        )


@lru_cache(maxsize=4)
def s3_client(endpoint, region):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint or None,
        region_name=region,
        config=Config(connect_timeout=2, read_timeout=5, retries={"max_attempts": 1}),
    )


class S3RecordingStore:
    def __init__(self, settings):
        if not settings.recording_s3_bucket:
            raise ValueError("VA_RECORDING_S3_BUCKET is required")
        self.bucket = settings.recording_s3_bucket
        self.prefix = settings.recording_s3_prefix.strip("/")
        self.kms_key = settings.recording_s3_kms_key
        self.endpoint = settings.recording_s3_endpoint
        self.region = settings.recording_s3_region

    @property
    def client(self):
        return s3_client(self.endpoint, self.region)

    def object_key(self, key):
        if not valid_key(key):
            raise ValueError("Invalid recording key")
        return "/".join(part for part in (self.prefix, key) if part)

    def put(self, key, audio):
        encryption = (
            {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": self.kms_key}
            if self.kms_key
            else {"ServerSideEncryption": "AES256"}
        )
        self.client.put_object(
            Bucket=self.bucket, Key=self.object_key(key), Body=audio, ContentType="audio/wav", **encryption
        )

    def response(self, key, filename):
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=self.object_key(key))["Body"]
        except Exception:
            raise HTTPException(404, "No recording for this call") from None

        def chunks():
            try:
                yield from body.iter_chunks(chunk_size=65536)
            finally:
                body.close()

        return StreamingResponse(
            chunks(),
            media_type="audio/wav",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )


def recording_store():
    settings = get_settings()
    backend = os.getenv("VA_RECORDING_STORAGE", settings.recording_storage)
    if backend == "off":
        return None
    if backend == "s3":
        return S3RecordingStore(settings)
    if backend != "local":
        raise ValueError("Invalid VA_RECORDING_STORAGE")
    root = os.getenv("VA_RECORDINGS_DIR", "").strip()
    return LocalRecordingStore(root) if root else None
