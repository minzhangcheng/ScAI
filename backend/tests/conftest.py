"""Backend test-package conftest."""

import os

# The bootstrap plugin (scripts/scai_test_bootstrap.py, enabled by pytest.ini)
# guarantees a writable SCAI_DATA_DIR before ``backend`` is imported. Keep this
# defensive default for standalone imports of this module.
os.environ.setdefault("SCAI_DATA_DIR", "/tmp/scai_test_data")

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_registries():
    """Keep the process-wide session and workflow registries test-local."""
    from backend.services import session_store
    from backend.state import last_save_times, sessions, workflows

    def clear_savers() -> None:
        for session_id in list(session_store._SESSION_SAVERS):
            session_store.discard_session_saver(session_id)
        last_save_times.clear()

    clear_savers()
    sessions.clear()
    workflows.clear()
    yield
    clear_savers()
    sessions.clear()
    workflows.clear()


@pytest_asyncio.fixture
async def app_db(tmp_path):
    """Provide an initialized AppDB instance for testing."""
    from backend.utils.db import AppDB

    db = AppDB(tmp_path / "app.db")
    await db.init()
    return db
