from sqlalchemy import inspect, text

from app import db


def test_existing_database_gains_greeting_metadata_and_durable_queue(monkeypatch, tmp_path):
    engine = db._make_engine(f"sqlite:///{tmp_path / 'upgrade.db'}")
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE bharat_greetings (id INTEGER PRIMARY KEY,tenant_id INTEGER,text TEXT,voice VARCHAR(24),pcm BLOB)"
            )
        )
        connection.execute(text("INSERT INTO bharat_greetings VALUES (1,1,'old','padmavathi',X'0000')"))
    monkeypatch.setattr(db, "engine", engine)
    db.init_db()
    db.init_db()
    columns = {c["name"] for c in inspect(engine).get_columns("bharat_greetings")}
    assert {"locale", "model_version", "cache_key", "approved", "profile_id", "profile_version", "profile_name",
            "profile_tuning"} <= columns
    assert {"dial_jobs", "dial_queue_states", "call_secondary_transcripts"} <= set(
        inspect(engine).get_table_names()
    )
    with engine.connect() as connection:
        row = connection.execute(text(
            "SELECT locale,model_version,approved,profile_id,profile_version,profile_tuning FROM bharat_greetings"
        )).one()
        assert row == ("te-IN", "legacy", 0, None, None, None)
    engine.dispose()
