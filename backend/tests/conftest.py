"""Backend test-package conftest."""

import os

# The bootstrap plugin (scripts/scai_test_bootstrap.py, enabled by pytest.ini)
# guarantees a writable SCAI_DATA_DIR before ``backend`` is imported. Keep this
# defensive default for standalone imports of this module.
os.environ.setdefault("SCAI_DATA_DIR", "/tmp/scai_test_data")

import pytest_asyncio  # noqa: E402


@pytest_asyncio.fixture
async def app_db(tmp_path):
    """Provide an initialized AppDB instance for testing."""
    from backend.utils.db import AppDB

    db = AppDB(tmp_path / "app.db")
    await db.init()
    return db
