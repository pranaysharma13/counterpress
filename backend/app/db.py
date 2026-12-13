"""Database setup: SQLite through SQLAlchemy 2.0.

The database file lives at backend/counterpress.db by default (it's gitignored
by the *.db rule). Set COUNTERPRESS_DB_URL to use a different database.

The default path is absolute, built from this file's location, so starting the server
from another folder doesn't quietly create a second, empty database there.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent  # .../backend


def default_database_url() -> str:
    """COUNTERPRESS_DB_URL if set, otherwise backend/counterpress.db as an absolute path."""
    return os.environ.get("COUNTERPRESS_DB_URL") or f"sqlite:///{BACKEND_DIR / 'counterpress.db'}"


DATABASE_URL = default_database_url()


class Base(DeclarativeBase):
    pass


def make_engine(url: str = DATABASE_URL, **kwargs) -> Engine:
    # check_same_thread=False: FastAPI may use the connection from different threads.
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, **kwargs)


@event.listens_for(Engine, "connect")
def _sqlite_foreign_keys(dbapi_connection, _record) -> None:
    """SQLite ignores foreign keys unless you switch them on for every connection."""
    if dbapi_connection.__class__.__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables(bind: Engine = engine) -> None:
    # Import models so they're registered on Base before creating tables.
    from app import models  # noqa: F401

    Base.metadata.create_all(bind)
