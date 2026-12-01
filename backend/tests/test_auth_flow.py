"""Integration tests for username-based auth flow: setup, register, login."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.routes.auth import _login_rate_limiter
from backend.utils import auth as auth_module
from backend.utils.db import AppDB


@pytest.fixture(autouse=True)
def _reset_login_limiter():
    _login_rate_limiter._events.clear()
    yield
    _login_rate_limiter._events.clear()


@pytest.fixture
def client(tmp_path):
    """Create a test client with a fresh database."""
    # Save the old singleton
    old_db = auth_module._db

    # Create a fresh AppDB pointing to the temp directory and assign it as the singleton
    db_path = tmp_path / "test_auth.db"
    new_db = AppDB(db_path)

    # We need to init the DB synchronously for the TestClient
    import asyncio
    loop = asyncio.new_event_loop()
    loop.run_until_complete(new_db.init())
    loop.close()

    # Override the singleton so get_db() returns our test DB
    auth_module._db = new_db

    from backend.main import app
    client = TestClient(app)
    yield client

    # Restore
    auth_module._db = old_db


class TestAuthFlow:
    def test_setup_register_login(self, client):
        """Full flow: setup admin, register user, login."""
        # 1. Setup admin (no email)
        resp = client.post("/api/auth/setup/admin", json={"username": "boss", "password": "adminpass123"})
        assert resp.status_code == 201

        # 2. Login as admin with username
        resp = client.post("/api/auth/login", json={"username": "boss", "password": "adminpass123"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["username"] == "boss"
        assert data["role"] == "admin"
        assert data["access_token"] != ""

        # 3. Register a user with username only (no email)
        resp = client.post("/api/auth/register", json={"username": "testuser", "password": "userpass123"})
        assert resp.status_code == 201
        data = resp.json()["data"]
        assert data["username"] == "testuser"
        assert data["status"] == "pending"
        assert "access_token" not in resp.json()

        # 4. Duplicate username should fail
        resp = client.post("/api/auth/register", json={"username": "testuser", "password": "otherpass123"})
        assert resp.status_code == 409

        # 5. Pending user cannot login
        resp = client.post("/api/auth/login", json={"username": "testuser", "password": "userpass123"})
        assert resp.status_code == 403

        # 6. Wrong password should fail
        resp = client.post("/api/auth/login", json={"username": "boss", "password": "wrong"})
        assert resp.status_code == 401


    def test_username_validation(self, client):
        """Username must be 3-64 chars, alphanumeric/underscore/hyphen only."""
        client.post("/api/auth/setup/admin", json={"username": "boss", "password": "adminpass123"})

        # Too short
        resp = client.post("/api/auth/register", json={"username": "ab", "password": "userpass123"})
        assert resp.status_code == 422

        # Invalid characters
        resp = client.post("/api/auth/register", json={"username": "user@name", "password": "userpass123"})
        assert resp.status_code == 422


def _run(coro):
    return asyncio.run(coro)


def _setup(client, username, password, email=None):
    body = {"username": username, "password": password}
    if email is not None:
        body["email"] = email
    return client.post("/api/auth/setup/admin", json=body)


class TestSetupAdminInitialization:
    """Setup creates the admin and its flag in one authoritative transaction."""

    def test_fresh_setup_creates_account_and_flag_together(self, client):
        resp = _setup(client, "boss", "adminpass123", "boss@example.com")
        assert resp.status_code == 201

        db = auth_module._db
        admin = _run(db.get_user_by_username("boss"))
        assert admin is not None
        assert admin.role == "admin"
        assert admin.status == "active"
        assert _run(db.get_meta("admin_initialized")) == "1"
        assert _run(db.count_admins()) == 1
        assert client.get("/api/auth/setup/status").json() == {"initialized": True}

    def test_legacy_admin_without_flag_is_repaired_without_rotating_credentials(
        self, client,
    ):
        db = auth_module._db
        original_hash = auth_module.hash_password("userpass123")
        admin_id = _run(
            db.create_user(
                username="legacy",
                password_hash=original_hash,
                email="legacy@example.com",
                role="admin",
                status="active",
            )
        )
        before = _run(db.get_user_by_id(admin_id))

        resp = _setup(client, "newboss", "adminpass123", "new@example.com")

        assert resp.status_code == 409
        assert resp.json()["detail"] == "Admin already initialized"
        after = _run(db.get_user_by_id(admin_id))
        # Every stored field survives the repair untouched.
        assert after.username == before.username
        assert after.email == before.email
        assert after.password_hash == before.password_hash
        assert after.created_at == before.created_at
        assert after.role == before.role
        assert after.status == before.status
        assert _run(db.get_meta("admin_initialized")) == "1"
        assert _run(db.get_user_by_username("newboss")) is None

        # The original credential still authenticates; the one supplied by the
        # repair attempt was never installed.
        login = client.post(
            "/api/auth/login",
            json={"username": "legacy", "password": "userpass123"},
        )
        assert login.status_code == 200
        rejected = client.post(
            "/api/auth/login",
            json={"username": "legacy", "password": "adminpass123"},
        )
        assert rejected.status_code == 401

    def test_set_flag_refuses_creation_even_without_an_admin_row(self, client):
        db = auth_module._db
        _run(db.set_meta("admin_initialized", "1"))

        resp = _setup(client, "boss", "adminpass123")

        assert resp.status_code == 409
        assert resp.json()["detail"] == "Admin already initialized"
        assert _run(db.get_user_by_username("boss")) is None
        assert _run(db.count_admins()) == 0

    def test_unrelated_conflicts_roll_back_and_leave_the_flag_unset(self, client):
        db = auth_module._db
        _run(
            db.create_user(
                username="taken",
                password_hash="h",
                email="taken@example.com",
                status="active",
            )
        )

        username_conflict = _setup(
            client, "taken", "adminpass123", "fresh@example.com",
        )
        assert username_conflict.status_code == 409
        assert username_conflict.json()["detail"] == "Username already taken"
        assert _run(db.get_meta("admin_initialized")) is None
        assert _run(db.count_admins()) == 0

        email_conflict = _setup(
            client, "fresh", "userpass123", "taken@example.com",
        )
        assert email_conflict.status_code == 409
        assert email_conflict.json()["detail"] == "Email already registered"
        assert _run(db.get_meta("admin_initialized")) is None
        assert _run(db.get_user_by_username("fresh")) is None
        assert _run(db.count_admins()) == 0


@pytest.mark.asyncio
async def test_concurrent_initialize_admin_creates_exactly_one_account(tmp_path):
    """Two connections race from an empty state; exactly one insert wins."""
    db = AppDB(tmp_path / "race.db")
    await db.init()
    other = AppDB(db.path)
    first, second = "adminpass123", "userpass123"
    hashes = {"first": auth_module.hash_password(first),
              "second": auth_module.hash_password(second)}
    outcomes = await asyncio.gather(
        db.initialize_admin(username="first", password_hash=hashes["first"], email="first@example.com"),
        other.initialize_admin(username="second", password_hash=hashes["second"], email="second@example.com"),
    )
    assert sorted(outcomes) == ["already_initialized", "created"]
    assert await db.get_meta("admin_initialized") == "1"
    assert await db.count_admins() == 1
    users = await db.list_users()
    assert len(users) == 1
    winner = users[0]
    assert winner.password_hash == hashes[winner.username]
    loser = "second" if winner.username == "first" else "first"
    assert await db.get_user_by_username(loser) is None
