"""The live demo is invite-only: invite codes, signed sessions, terms, rate limits, labelled output."""

from __future__ import annotations

import base64
import time
from io import BytesIO

import fakeredis
import httpx
import pytest
from PIL import Image

from app import invites as invites_module
from app.invites import InviteStore, hash_code
from app.session import COOKIE_NAME, LOGIN_ATTEMPTS_PER_IP, TERMS_VERSION, sign_token
from app.watermark import RESEARCH_LABEL

from .conftest import INVITE_PEPPER, PNG_BYTES, SESSION_SECRET
from .test_api import _valid_result
from .test_explain_api import _heatmap_png, _valid_explain_payload

INFERENCE_URL = "http://inference.test/analyze"
EXPLAIN_FORM = {"finding": "Pleural Effusion", "target_class": "positive", "view": "frontal"}


def _gpu(calls: list[str] | None = None, *, provider: str | None = "Example Review Service"):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request.url.path)
        if request.url.path == "/readyz":
            body = {"status": "ready"}
            if provider is not None:
                body["image_review_provider"] = provider
            return httpx.Response(200, json=body)
        if request.url.path == "/explain":
            return httpx.Response(200, json=_valid_explain_payload())
        return httpx.Response(200, json=_valid_result())

    return httpx.MockTransport(handler)


def _analyze(client):
    return client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})


def _explain(client):
    return client.post("/api/explain", files={"file": ("x.png", PNG_BYTES, "image/png")}, data=EXPLAIN_FORM)


def _all_redis_text(client) -> str:
    async def dump() -> str:
        parts = []
        for key in await client.redis.keys("*"):
            parts.append(key)
            kind = await client.redis.type(key)
            if kind == "string":
                parts.append(await client.redis.get(key))
            elif kind == "hash":
                parts.extend(f"{k}={v}" for k, v in (await client.redis.hgetall(key)).items())
            elif kind == "set":
                parts.extend(await client.redis.smembers(key))
            elif kind == "zset":
                parts.extend(await client.redis.zrange(key, 0, -1))
        return "\n".join(parts)

    return client.portal.call(dump)


# --- 401 on the live endpoints ------------------------------------------------------------


@pytest.mark.parametrize("send", [_analyze, _explain])
def test_live_endpoints_need_a_session(remote_client, send):
    calls: list[str] = []
    client = remote_client(_gpu(calls), session=False)
    response = send(client)
    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"
    assert calls == []


@pytest.mark.parametrize("send", [_analyze, _explain])
def test_forged_and_tampered_sessions_are_rejected(remote_client, send):
    calls: list[str] = []
    client = remote_client(_gpu(calls))
    real = client.cookies.get(COOKIE_NAME)
    body, signature = real.split(".")
    forgeries = [
        "not-a-token",
        sign_token("another-secret-0123456789abcdef-xyz", {"sid": "x", "inv": client.invite_id,
                                                           "exp": int(time.time()) + 600}),
        f"{body}.{signature[:-2]}AA",
        # Right secret, but no such session in Redis.
        sign_token(SESSION_SECRET, {"sid": "forged", "inv": client.invite_id, "exp": int(time.time()) + 600}),
        # Right secret, expired.
        sign_token(SESSION_SECRET, {"sid": "forged", "inv": client.invite_id, "exp": int(time.time()) - 1}),
    ]
    for token in forgeries:
        client.cookies.clear()
        client.cookies.set(COOKIE_NAME, token)
        assert send(client).status_code == 401
    assert calls == []


@pytest.mark.parametrize("send", [_analyze, _explain])
def test_revoked_invite_stops_its_session(remote_client, send):
    client = remote_client(_gpu())
    assert send(client).status_code == 200
    assert client.portal.call(InviteStore(client.redis, INVITE_PEPPER).revoke, client.invite_id)
    assert send(client).status_code == 401
    assert client.get("/api/session").json()["active"] is False


@pytest.mark.parametrize("send", [_analyze, _explain])
def test_expired_invite_stops_its_session(remote_client, send):
    client = remote_client(_gpu())
    assert send(client).status_code == 200
    client.portal.call(client.redis.hset, f"merit:invite:{client.invite_id}", "expires_at",
                       int(time.time()) - 5)
    assert send(client).status_code == 401


def test_expired_invite_code_cannot_open_a_session(remote_client):
    client = remote_client(session=False)
    store = InviteStore(client.redis, INVITE_PEPPER)
    invite, code = client.portal.call(store.create, "committee-1", 1)
    client.portal.call(client.redis.hset, f"merit:invite:{invite.id}", "expires_at", int(time.time()) - 5)
    response = client.post("/api/session", json={"code": code})
    assert response.status_code == 401
    assert COOKIE_NAME not in response.cookies


def test_wrong_code_gets_a_generic_401(remote_client):
    client = remote_client(session=False)
    store = InviteStore(client.redis, INVITE_PEPPER)
    revoked, revoked_code = client.portal.call(store.create, "reviewer-2", None)
    client.portal.call(store.revoke, revoked.id)
    answers = [client.post("/api/session", json={"code": code}) for code in ("wrong-code", revoked_code)]
    answers.append(client.post("/api/session", content=b"not json", headers={"content-type": "application/json"}))
    for response in answers:
        assert response.status_code == 401
        assert response.json() == {"error": "invalid_invite", "detail": "This invite code is not valid."}


# --- a valid code opens a session and the request reaches the GPU -------------------------


def test_valid_code_opens_a_session_and_requests_go_through(remote_client):
    calls: list[str] = []
    client = remote_client(_gpu(calls), session=False)
    invite, code = client.portal.call(InviteStore(client.redis, INVITE_PEPPER).create, "advisor", 30)

    response = client.post("/api/session", json={"code": code})
    assert response.status_code == 200
    assert response.json()["active"] is True
    assert response.json()["terms_accepted"] is False
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    for flag in ("HttpOnly", "Secure", "SameSite=strict", "Path=/"):
        assert flag.lower() in cookie.lower()
    max_age = int(cookie.lower().split("max-age=")[1].split(";")[0])
    assert 0 < max_age <= 8 * 60 * 60
    assert response.headers["cache-control"] == "no-store"

    # Terms first: a session alone does not unlock uploads.
    assert _analyze(client).status_code == 403
    assert client.post("/api/session/terms", json={"version": "1999-01-01", "accepted": True}).status_code == 409
    assert client.post("/api/session/terms", json={"version": TERMS_VERSION, "accepted": False}).status_code == 422
    accepted = client.post("/api/session/terms", json={"version": TERMS_VERSION, "accepted": True})
    assert accepted.json()["terms_accepted"] is True
    session_row = client.portal.call(client.redis.keys, "merit:session:*")
    stored = client.portal.call(client.redis.hgetall, session_row[0])
    assert stored["terms_version"] == TERMS_VERSION and int(stored["terms_accepted_at"]) > 0

    assert _analyze(client).status_code == 200
    assert _explain(client).status_code == 200
    assert calls == ["/analyze", "/explain"]
    usage = client.portal.call(InviteStore(client.redis, INVITE_PEPPER).get, invite.id).usage
    assert usage == {"analyze": 1, "explain": 1}

    assert client.delete("/api/session").status_code == 204
    assert _analyze(client).status_code == 401


def test_session_never_outlives_its_invite(remote_client):
    client = remote_client(session=False)
    store = InviteStore(client.redis, INVITE_PEPPER)
    invite, code = client.portal.call(store.create, "reviewer-3", 1)
    client.portal.call(client.redis.hset, f"merit:invite:{invite.id}", "expires_at", int(time.time()) + 120)
    response = client.post("/api/session", json={"code": code})
    assert response.json()["expires_at"] <= int(time.time()) + 120


def test_session_endpoints_are_inert_in_illustrative_mode(client):
    assert client.get("/api/session").json()["active"] is False
    assert client.post("/api/session", json={"code": "anything"}).status_code == 503


# --- what Redis holds ---------------------------------------------------------------------


def test_redis_never_holds_the_raw_code_or_client_ip(remote_client):
    client = remote_client(_gpu(), trust_railway_ip=True)
    headers = {"X-Real-IP": "203.0.113.77"}
    client.post("/api/session", json={"code": "wrong-guess-abc"}, headers=headers)
    client.post("/api/analyze", headers=headers, files={"file": ("x.png", PNG_BYTES, "image/png")})
    text = _all_redis_text(client)
    assert client.invite_code not in text
    assert "wrong-guess-abc" not in text
    assert "203.0.113.77" not in text
    assert hash_code(INVITE_PEPPER, client.invite_code) in text  # only its HMAC
    assert "reviewer-1" in text  # the neutral label is what usage is counted under


# --- brute-force protection ---------------------------------------------------------------


def test_session_creation_is_rate_limited_per_ip(remote_client):
    client = remote_client(session=False, trust_railway_ip=True)
    attacker = {"X-Real-IP": "203.0.113.50"}
    for _ in range(LOGIN_ATTEMPTS_PER_IP):
        assert client.post("/api/session", json={"code": "guess"}, headers=attacker).status_code == 401
    blocked = client.post("/api/session", json={"code": "guess"}, headers=attacker)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    # A correct code from the blocked address is refused too; another address is unaffected.
    _, code = client.portal.call(InviteStore(client.redis, INVITE_PEPPER).create, "reviewer-4", None)
    assert client.post("/api/session", json={"code": code}, headers=attacker).status_code == 429
    assert client.post("/api/session", json={"code": code},
                       headers={"X-Real-IP": "203.0.113.51"}).status_code == 200


def test_vercel_forwarded_address_keys_the_limit_behind_the_rewrite(remote_client):
    client = remote_client(session=False, trust_railway_ip=True)
    # Every request arrives from the same Vercel egress address; clients differ.
    for index in range(LOGIN_ATTEMPTS_PER_IP + 1):
        headers = {"X-Real-IP": "192.0.2.1", "X-Vercel-Forwarded-For": f"203.0.113.{index + 1}"}
        assert client.post("/api/session", json={"code": "guess"}, headers=headers).status_code == 401


def test_global_failure_ceiling_bounds_guessing(remote_client, monkeypatch):
    from app import session as session_module

    monkeypatch.setattr(session_module, "LOGIN_FAILURES_GLOBAL", 3)
    client = remote_client(session=False, trust_railway_ip=True)
    for index in range(3):
        headers = {"X-Real-IP": f"203.0.113.{100 + index}"}
        assert client.post("/api/session", json={"code": "guess"}, headers=headers).status_code == 401
    assert client.post("/api/session", json={"code": "guess"},
                       headers={"X-Real-IP": "203.0.113.200"}).status_code == 429


# --- status ------------------------------------------------------------------------------


def test_status_hides_the_inference_url_and_names_the_review_provider(remote_client):
    client = remote_client(_gpu(provider="Example Review Service"), session=False,
                           inference_token="synthetic-token")
    response = client.get("/api/status")
    body = response.json()
    assert body["live_inference"] is True
    assert body["image_review_provider"] == "Example Review Service"
    assert "inference.test" not in response.text
    assert INFERENCE_URL not in response.text
    assert "synthetic-token" not in response.text


def test_live_stays_off_when_gpu_names_no_review_provider(remote_client):
    client = remote_client(_gpu(provider=""), session=False)
    body = client.get("/api/status").json()
    assert body["live_inference"] is False
    assert body["image_review_provider"] is None
    assert "review provider" in body["message"]


@pytest.mark.parametrize(("review", "live"), [("local", True), ("external", False), (True, False)])
def test_live_without_a_provider_needs_an_explicit_local_review(remote_client, review, live):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"status": "ready", "image_review": review}))
    body = remote_client(transport, session=False).get("/api/status").json()
    assert body["live_inference"] is live
    assert body["image_review_local"] is live
    assert body["image_review_provider"] is None


def test_illustrative_status_has_no_provider(client):
    assert client.get("/api/status").json()["image_review_provider"] is None


# --- the Grad-CAM overlay carries the research label in its pixels and metadata -----------


def test_overlay_png_is_labelled_research_output(remote_client):
    client = remote_client(_gpu())
    response = _explain(client)
    assert response.status_code == 200
    body = response.json()
    assert body["research_label"] == RESEARCH_LABEL
    assert "NOT FOR CLINICAL USE" in RESEARCH_LABEL and RESEARCH_LABEL.startswith("RESEARCH")
    assert body["zero_attribution"] is False
    with Image.open(BytesIO(base64.b64decode(body["heatmap_png_base64"]))) as image:
        assert image.format == "PNG"
        assert image.text["Disclaimer"] == RESEARCH_LABEL
        rgba = image.convert("RGBA")
        assert (body["width"], body["height"]) == rgba.size
        # The input's top half was fully transparent: the label band is now opaque, with white text.
        band = rgba.crop((0, 0, rgba.width, 12))
        assert band.getchannel("A").getextrema() == (255, 255)
        assert max(band.convert("L").getextrema()) == 255


def test_all_zero_map_is_still_reported_as_zero_after_labelling(remote_client):
    payload = _valid_explain_payload()
    payload["heatmap_png_base64"] = base64.b64encode(_heatmap_png(alpha=0)).decode("ascii")
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    body = _explain(client).json()
    assert body["zero_attribution"] is True


def test_unreadable_overlay_png_is_a_502(remote_client):
    payload = _valid_explain_payload()
    payload["heatmap_png_base64"] = base64.b64encode(PNG_BYTES).decode("ascii")
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    response = _explain(client)
    assert response.status_code == 502
    assert response.json()["error"] == "invalid_explanation_response"


# --- the CLI -----------------------------------------------------------------------------


def test_cli_prints_the_code_once_and_never_lists_it(monkeypatch, capsys):
    server = fakeredis.FakeServer()
    monkeypatch.setenv("REDIS_URL", "redis://fake.test/0")
    monkeypatch.setenv("MERIT_INVITE_PEPPER", INVITE_PEPPER)
    monkeypatch.setattr("redis.asyncio.Redis.from_url",
                        lambda *a, **k: fakeredis.FakeAsyncRedis(server=server, decode_responses=True))

    assert invites_module.main(["create", "--label", "reviewer-1", "--expires-days", "14"]) == 0
    created = capsys.readouterr().out
    code = next(line.split()[-1] for line in created.splitlines() if line.startswith("code:"))
    invite_id = next(line.split()[-1] for line in created.splitlines() if line.startswith("id:"))
    assert len(code) == 32  # secrets.token_urlsafe(24)

    assert invites_module.main(["list"]) == 0
    listed = capsys.readouterr().out
    assert "reviewer-1" in listed and "active" in listed and code not in listed

    assert invites_module.main(["revoke", invite_id]) == 0
    capsys.readouterr()
    assert invites_module.main(["list"]) == 0
    assert "revoked" in capsys.readouterr().out
    assert invites_module.main(["revoke", "no-such-id"]) == 1


@pytest.mark.parametrize("label", ["Nguyen Van A", "REVIEWER", "", "a" * 49, "reviewer 1"])
def test_cli_refuses_labels_that_are_not_neutral_slugs(monkeypatch, label):
    monkeypatch.setenv("REDIS_URL", "redis://fake.test/0")
    monkeypatch.setenv("MERIT_INVITE_PEPPER", INVITE_PEPPER)
    monkeypatch.setattr("redis.asyncio.Redis.from_url",
                        lambda *a, **k: fakeredis.FakeAsyncRedis(decode_responses=True))
    assert invites_module.main(["create", "--label", label]) == 2


def test_cli_needs_redis_and_pepper(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("MERIT_INVITE_PEPPER", raising=False)
    assert invites_module.main(["list"]) == 2
