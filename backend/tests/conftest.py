import os

# Tests must never touch the real database file. Set this before `app` is imported.
os.environ["COUNTERPRESS_DB_URL"] = "sqlite://"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.db import create_tables, get_db, make_engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture
def client():
    """A test client backed by a fresh, empty in-memory database for each test."""
    # StaticPool keeps one connection, so the in-memory database survives between requests.
    engine = make_engine("sqlite://", poolclass=StaticPool)
    create_tables(engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)
    app.dependency_overrides.clear()
    engine.dispose()
