"""The public API: contents, limits, headers and subpath behaviour."""
import gzip
import importlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["", "/guardianswarm"], ids=["root", "subpath"])
def site(request, monkeypatch, tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>app</title>")
    (tmp_path / "assets/app-abc.js").write_text("console.log(1)")
    monkeypatch.setenv("GS_BASE_PATH", request.param)
    monkeypatch.setenv("GS_WEB_DIR", str(tmp_path))
    import server.app
    module = importlib.reload(server.app)
    with TestClient(module.app, raise_server_exceptions=False, follow_redirects=False) as client:
        client.base, client.module = request.param, module
        yield client


def test_ready_and_health(site):
    ready = site.get(f"{site.base}/api/ready")
    assert ready.status_code == 200 and ready.json()["ready"] and ready.json()["runs"] == 6
    assert site.get(f"{site.base}/api/health").json()["status"] == "ok"


def test_every_collection_and_item_is_served(site):
    api = f"{site.base}/api"
    for name in ("runs", "models", "evaluation", "replays", "environment", "lab", "lab_policies", "provenance", "reproduction"):
        assert site.get(f"{api}/{name}").status_code == 200, name
    for run in site.get(f"{api}/runs").json():
        assert site.get(f"{api}/runs/{run['id']}").json()["summary"] == run
    first = site.get(f"{api}/replays").json()[0]
    assert site.get(f"{api}/replays/{first['id']}").json()["id"] == first["id"]


def test_csv_export(site):
    r = site.get(f"{site.base}/api/export/ippo-250k.validation.csv")
    assert r.headers["content-type"].startswith("text/csv")
    assert 'filename="guardianswarm-ippo-250k.validation.csv"' in r.headers["content-disposition"]
    assert len(r.text.splitlines()) == 26


@pytest.mark.parametrize("path", ["runs/nope", "replays/..%2f..%2fserver%2fapp.py", "replays/%2e%2e%2fmodels", "export/..%2fx.csv",
                                  "checkpoints", "runs/ippo-250k/extra", "docs", "../server/app.py"])
def test_unknown_or_hostile_paths_are_404_without_details(site, path):
    r = site.get(f"{site.base}/api/{path}")
    assert r.status_code == 404
    assert str(ROOT) not in r.text and "Traceback" not in r.text


def test_read_only(site):
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert site.request(method, f"{site.base}/api/runs").status_code == 405
    assert site.request("GET", f"{site.base}/api/runs", content=b"x" * 10).status_code == 413
    assert site.get(f"{site.base}/api/runs?q=" + "a" * 2000).status_code == 414


def test_security_headers_everywhere(site):
    for path in ("/", "/api/runs", "/api/none", "/assets/app-abc.js"):
        h = site.get(site.base + path).headers
        assert "script-src 'self';" in h["content-security-policy"] and "'unsafe-eval'" not in h["content-security-policy"]
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"


def test_web_routes(site):
    b = site.base
    for route in ("/", "/replay", "/analytics", "/evaluation", "/models", "/lab", "/methodology", "/replay/"):
        assert site.get(b + route).status_code == 200, route
    assert site.get(b + "/nonsense").status_code == 404 and "<title>app" in site.get(b + "/nonsense").text
    assert "immutable" in site.get(b + "/assets/app-abc.js").headers["cache-control"]
    assert site.get(b + "/assets/missing.js").status_code == 404
    if b:
        assert site.get(b).headers["location"] == f"{b}/"
        assert site.get("/api/ready").status_code == 404 and site.get("/").status_code == 404


def test_compression_and_revalidation(site):
    url = f"{site.base}/api/models"
    zipped, plain = site.get(url, headers={"accept-encoding": "gzip"}), site.get(url, headers={"accept-encoding": "identity"})
    assert zipped.headers["content-encoding"] == "gzip" and "content-encoding" not in plain.headers
    assert zipped.json() == plain.json()
    assert site.get(url, headers={"if-none-match": plain.headers["etag"]}).status_code == 304


def test_rate_limit_spares_health_checks(site):
    site.module.limiter = site.module.RateLimiter(30)
    codes = [site.get(f"{site.base}/api/runs").status_code for _ in range(15)]
    assert codes[:10] == [200] * 10 and codes[-1] == 429
    assert int(site.get(f"{site.base}/api/runs").headers["retry-after"]) >= 1
    assert site.get(f"{site.base}/api/ready").status_code == 200


def test_rate_limiter_refills_and_is_bounded():
    from server.app import RateLimiter
    limiter = RateLimiter(60, clients=3)
    assert [limiter.retry_after("a", 0.0) for _ in range(20)] == [0.0] * 20
    assert limiter.retry_after("a", 0.0) > 0 and limiter.retry_after("a", 1.0) == 0.0
    for k in range(10):
        limiter.retry_after(str(k), 2.0)
    assert len(limiter.table) == 3


def test_internal_errors_are_generic(site, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret detail /srv/path")
    monkeypatch.setattr(site.module.store.api["runs"], "respond", boom)
    r = site.get(f"{site.base}/api/runs")
    assert r.status_code == 500 and "secret" not in r.text


def test_missing_data_is_not_ready(monkeypatch, tmp_path):
    monkeypatch.setenv("GS_WEB_DIR", str(tmp_path))
    import server.app
    module = importlib.reload(server.app)
    with TestClient(module.app) as client:
        assert client.get("/api/ready").status_code == 503


def test_replay_files_match_index():
    folder = ROOT / "data/studio/replays"
    index = {r["id"] for r in json.loads((ROOT / "data/studio/replays.json").read_text())}
    assert index == {p.name[:-8] for p in folder.glob("*.json.gz")}
    assert all(json.loads(gzip.decompress(p.read_bytes()))["id"] == p.name[:-8] for p in folder.glob("*.json.gz"))
