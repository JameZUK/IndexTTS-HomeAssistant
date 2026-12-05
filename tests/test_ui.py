"""The console is served from the package, so a packaging slip must fail a test."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    from indextts_api import config as C
    monkeypatch.setattr(C, "VOICE_DIR", tmp_path / "voices")
    monkeypatch.setattr(C, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(C, "OUT_DIR", tmp_path / "out")
    from indextts_api import app as mod

    async def noop(*a, **k):
        return None
    monkeypatch.setattr(mod.engine, "ensure_loaded", noop)
    monkeypatch.setattr(mod.engine, "warm", noop)
    mod.engine.state = "ready"
    with TestClient(mod.app) as c:
        yield c


def test_root_serves_the_console(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Voice" in r.text and "<canvas" in r.text


def test_console_is_not_cached(client):
    """A stale console after a redeploy is a confusing failure; forbid caching it."""
    assert client.get("/").headers["cache-control"] == "no-store"


def test_ui_alias_redirects(client):
    r = client.get("/ui", follow_redirects=False)
    assert r.status_code in (307, 302)
    assert r.headers["location"] == "/"


def test_static_file_ships_with_the_package():
    from indextts_api import app as mod
    assert (mod.STATIC / "index.html").is_file()


def test_console_only_calls_endpoints_that_exist(client):
    """Guard against the page drifting from the API it drives."""
    html = (Path(mod_static()) / "index.html").read_text()
    import re
    paths = set(re.findall(r"""['"](/(?:v1|health)[A-Za-z0-9/_-]*)""", html))
    routes = {getattr(r, "path", "") for r in client.app.routes}
    for p in paths:
        # strip the templated segments the page builds by concatenation
        base = p.rstrip("/")
        assert any(base == r or r.startswith(base) or base.startswith(r.split("{")[0].rstrip("/"))
                   for r in routes), f"page calls {p}, which the API does not serve"


def mod_static():
    from indextts_api import app as mod
    return mod.STATIC
