from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def _make_engine(url: str):
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    pool_args = {}
    if not url.startswith("sqlite"):
        pool_args = {"pool_pre_ping": True, "pool_recycle": 300}
    return create_engine(url, connect_args=connect_args, future=True, **pool_args)


_url = get_settings().database_url
print(f"[DB] Using database: {_url.split('@')[-1] if '@' in _url else _url}")
engine = _make_engine(_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    _ensure_columns()


def _ensure_columns() -> None:
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    tables = inspector.get_table_names()

    added = (
        ("leads", "campaign_id", "INTEGER"),
        ("calls", "recording_file", "VARCHAR(100)"),
        ("bharat_greetings", "locale", "VARCHAR(20) NOT NULL DEFAULT 'te-IN'"),
        ("bharat_greetings", "model_version", "VARCHAR(300) NOT NULL DEFAULT 'legacy'"),
        ("bharat_greetings", "profile_id", "VARCHAR(64)"),
        ("bharat_greetings", "profile_version", "INTEGER"),
        ("bharat_greetings", "profile_name", "VARCHAR(100)"),
        ("bharat_greetings", "profile_tuning", "JSON"),
        ("bharat_greetings", "cache_key", "VARCHAR(64)"),
        ("bharat_greetings", "approved", "BOOLEAN NOT NULL DEFAULT FALSE"),
    )
    for table, column, kind in added:
        if table not in tables or column in {c["name"] for c in inspector.get_columns(table)}:
            continue
        exists = "" if engine.dialect.name == "sqlite" else "IF NOT EXISTS "
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {exists}{column} {kind}"))

    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_bharat_greeting_cache_idx "
                "ON bharat_greetings (tenant_id, cache_key)"
            )
        )


def get_session() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
