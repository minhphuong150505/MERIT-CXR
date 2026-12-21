"""Signed session cookies for invited users of the live demo.

The cookie carries ``base64url(json{sid, inv, exp}) + "." + base64url(HMAC-SHA256)`` signed with
``MERIT_SESSION_SECRET``. A request is authorised only when the signature holds, the cookie has not
expired, the session record still exists in Redis and its invite is neither revoked nor expired.
"""

from __future__ import annotations

import base64
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from hashlib import sha256
from ipaddress import ip_address

from .invites import Invite, InviteStore

COOKIE_NAME = "__Host-merit_session"
# Bump when the wording of the research-use terms changes: every session must agree again.
TERMS_VERSION = "2026-12-21"
LOGIN_WINDOW_SECONDS = 15 * 60
LOGIN_ATTEMPTS_PER_IP = 10
LOGIN_FAILURES_GLOBAL = 200
_SESSION = "merit:session"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_token(secret: str, payload: dict) -> str:
    body = _b64(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    return f"{body}.{_b64(hmac.new(secret.encode(), body.encode(), sha256).digest())}"


def verify_token(secret: str, token: str | None, now: float | None = None) -> dict | None:
    if not token or len(token) > 512 or token.count(".") != 1:
        return None
    body, signature = token.split(".")
    expected = _b64(hmac.new(secret.encode(), body.encode(), sha256).digest())
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(_unb64(body))
    except ValueError:
        return None
    if not isinstance(payload, dict) or not all(
        isinstance(payload.get(key), kind) for key, kind in (("sid", str), ("inv", str), ("exp", int))
    ):
        return None
    if payload["exp"] <= (time.time() if now is None else now):
        return None
    return payload


@dataclass(frozen=True)
class Session:
    sid: str
    invite: Invite
    expires_at: int
    terms_version: str | None

    @property
    def terms_accepted(self) -> bool:
        return self.terms_version == TERMS_VERSION


class SessionStore:
    def __init__(self, redis, invites: InviteStore, secret: str, ttl_seconds: int):
        self.redis = redis
        self.invites = invites
        self.secret = secret
        self.ttl = ttl_seconds

    async def create(self, invite: Invite) -> tuple[Session, str]:
        now = int(time.time())
        expires_at = now + self.ttl
        if invite.expires_at is not None:
            expires_at = min(expires_at, invite.expires_at)
        sid = secrets.token_urlsafe(18)
        await self.redis.hset(f"{_SESSION}:{sid}", mapping={"invite": invite.id, "created_at": now})
        await self.redis.expireat(f"{_SESSION}:{sid}", expires_at)
        token = sign_token(self.secret, {"sid": sid, "inv": invite.id, "exp": expires_at})
        return Session(sid, invite, expires_at, None), token

    async def resolve(self, token: str | None) -> Session | None:
        payload = verify_token(self.secret, token)
        if payload is None:
            return None
        row = await self.redis.hgetall(f"{_SESSION}:{payload['sid']}")
        if not row or row.get("invite") != payload["inv"]:
            return None
        invite = await self.invites.get(payload["inv"])
        if invite is None or not invite.active():
            return None
        return Session(payload["sid"], invite, payload["exp"], row.get("terms_version"))

    async def accept_terms(self, session: Session) -> None:
        await self.redis.hset(f"{_SESSION}:{session.sid}", mapping={
            "terms_version": TERMS_VERSION,
            "terms_accepted_at": int(time.time()),
        })

    async def delete(self, session: Session) -> None:
        await self.redis.delete(f"{_SESSION}:{session.sid}")


class LoginLimiter:
    """Fixed-window limits on ``POST /api/session``: per client IP and a global failure ceiling.

    The per-IP key is an HMAC of the address, so Redis never holds a raw IP. The global ceiling
    bounds guessing even from a client that varies its apparent address.
    """

    def __init__(self, redis, secret: str):
        self.redis = redis
        self.secret = secret

    async def _bump(self, key: str) -> tuple[int, int]:
        async with self.redis.pipeline() as pipe:
            pipe.incr(key)
            pipe.expire(key, LOGIN_WINDOW_SECONDS, nx=True)
            pipe.ttl(key)
            count, _, ttl = await pipe.execute()
        return int(count), max(int(ttl), 1)

    async def attempt(self, ip: str) -> int:
        """Count one attempt; return seconds to wait, or 0 when it may proceed."""
        digest = hmac.new(self.secret.encode(), ip.encode(), sha256).hexdigest()
        count, ttl = await self._bump(f"merit:login:ip:{digest}")
        if count > LOGIN_ATTEMPTS_PER_IP:
            return ttl
        failures = await self.redis.get("merit:login:failures")
        if failures is not None and int(failures) >= LOGIN_FAILURES_GLOBAL:
            return max(int(await self.redis.ttl("merit:login:failures")), 1)
        return 0

    async def failed(self) -> None:
        await self._bump("merit:login:failures")


def client_ip(request, settings) -> str:
    """Client address for rate limits.

    Behind the Vercel rewrite the TCP peer is Vercel, so with ``MERIT_TRUST_RAILWAY_IP=1`` the
    first ``X-Vercel-Forwarded-For`` entry is used when present, else Railway's ``X-Real-IP``.
    Raises ValueError when the address is missing or malformed.
    """
    if settings.trust_railway_ip:
        forwarded = request.headers.get("x-vercel-forwarded-for", "").split(",")[0].strip()
        source = forwarded or request.headers.get("x-real-ip", "")
    else:
        source = request.client.host if request.client else ""
    address = ip_address(source)
    return str(getattr(address, "ipv4_mapped", None) or address)
