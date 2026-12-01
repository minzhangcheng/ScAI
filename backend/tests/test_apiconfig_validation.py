import pytest
from backend.config._config import APIConfig


def test_proxy_url_rejects_garbage():
    with pytest.raises(Exception):
        APIConfig(api_key="k", proxy_url="not-a-url")


def test_proxy_url_accepts_http():
    APIConfig(api_key="k", proxy_url="http://127.0.0.1:8080")


def test_require_key_raises_on_empty():
    cfg = APIConfig(api_key="")
    with pytest.raises(ValueError, match="LLM api_key is not configured"):
        cfg.require_key()


def test_require_key_ok_with_key():
    cfg = APIConfig(api_key="sk-xxx")
    cfg.require_key()  # should not raise


def _installation_config():
    from backend.config._config import SystemConfig
    cfg = SystemConfig()
    cfg.api = APIConfig(
        api_key="install-key",
        llm_base_url="https://install.example/v1",
        proxy_url="http://install-proxy:8080",
    )
    return cfg


@pytest.mark.parametrize(
    ("user_url", "user_proxy", "expected_proxy"),
    [
        # A distinct local endpoint must not inherit the installation proxy.
        ("http://localhost:9000/v1", "", None),
        # A distinct remote endpoint may inherit it.
        ("https://remote.example/v1", "", "http://install-proxy:8080"),
        # An explicit per-user proxy always applies, even to a local target.
        ("http://localhost:9000/v1", "socks5://user-proxy:1080",
         "socks5://user-proxy:1080"),
        # The installation proxy is explicit for its own endpoint.
        ("https://install.example/v1", "", "http://install-proxy:8080"),
    ],
)
def test_per_user_overlay_respects_proxy_provenance(
    user_url, user_proxy, expected_proxy,
):
    from backend.utils.config_resolver import _overlay_user_api

    result = _overlay_user_api(_installation_config(), {
        "api_key": "user-key",
        "llm_base_url": user_url,
        "proxy_url": user_proxy,
    })

    assert result.api.llm_base_url == user_url
    assert result.api.proxy_url == expected_proxy


@pytest.mark.asyncio
async def test_resolve_config_for_user_applies_the_same_proxy_provenance(monkeypatch):
    from backend.utils import config_resolver as cr

    monkeypatch.setitem(cr.system_config, "current", _installation_config())

    async def _local_user(_uid):
        return {
            "api_key": "user-key",
            "llm_base_url": "http://localhost:9000/v1",
            "proxy_url": "",
        }

    monkeypatch.setattr(cr, "_get_cached_user_api", _local_user)
    assert (await cr.resolve_config_for_user("u1")).api.proxy_url is None

    async def _explicit_user(_uid):
        return {
            "api_key": "user-key",
            "llm_base_url": "http://localhost:9000/v1",
            "proxy_url": "socks5://user-proxy:1080",
        }

    monkeypatch.setattr(cr, "_get_cached_user_api", _explicit_user)
    assert (
        await cr.resolve_config_for_user("u1")
    ).api.proxy_url == "socks5://user-proxy:1080"


@pytest.mark.asyncio
async def test_resolve_returns_none_when_no_key(monkeypatch):
    from backend.utils import config_resolver as cr
    from backend.config._config import SystemConfig
    base = SystemConfig()
    base.api.api_key = ""
    monkeypatch.setitem(cr.system_config, "current", base)
    async def _no_user(_uid): return None
    monkeypatch.setattr(cr, "_get_cached_user_api", _no_user)
    result = await cr.resolve_config_for_user("u1")
    assert result is None
