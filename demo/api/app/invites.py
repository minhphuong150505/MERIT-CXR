"""Per-person invite codes for the live demo, stored in Redis as HMAC hashes only.

The live demo serves a model derived from MIMIC-CXR (PhysioNet DUA: access may not be shared)
and from MedGemma (HAI-DEF terms), so every person gets their own code. Redis keeps
``HMAC-SHA256(MERIT_INVITE_PEPPER, code)``, a neutral label, the creation and expiry times and a
revoked flag. The raw code is printed once by ``create`` and is never stored or logged.

CLI (run where ``REDIS_URL`` and ``MERIT_INVITE_PEPPER`` are set, e.g. ``railway run``)::

    python -m app.invites create --label reviewer-1 --expires-days 30
    python -m app.invites list
    python -m app.invites revoke <id>

Labels are neutral (``advisor``, ``committee-2``, ``reviewer-1``): never a real name, so an
anonymous reviewer stays anonymous in Redis and in the usage counts.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import os
import re
import secrets
import sys
import time
from dataclasses import dataclass
from hashlib import sha256

LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
USAGE_ENDPOINTS = ("analyze", "explain")
_PREFIX = "merit:invite"
_INDEX = f"{_PREFIX}:ids"


def hash_code(pepper: str, code: str) -> str:
    return hmac.new(pepper.encode(), code.encode(), sha256).hexdigest()


@dataclass(frozen=True)
class Invite:
    id: str
    label: str
    created_at: int
    expires_at: int | None
    revoked: bool
    usage: dict[str, int]

    def active(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return not self.revoked and (self.expires_at is None or now < self.expires_at)


def _invite(invite_id: str, row: dict) -> Invite | None:
    if not row or "code_hash" not in row:
        return None
    return Invite(
        id=invite_id,
        label=row["label"],
        created_at=int(row["created_at"]),
        expires_at=int(row["expires_at"]) if row.get("expires_at") else None,
        revoked=row.get("revoked") == "1",
        usage={name: int(row.get(f"uses_{name}", 0)) for name in USAGE_ENDPOINTS},
    )


class InviteStore:
    """Async store over a ``decode_responses=True`` Redis client."""

    def __init__(self, redis, pepper: str):
        if not pepper:
            raise ValueError("MERIT_INVITE_PEPPER is required")
        self.redis = redis
        self.pepper = pepper

    async def create(self, label: str, expires_days: int | None = None) -> tuple[Invite, str]:
        if not LABEL_PATTERN.fullmatch(label):
            raise ValueError("label must be 1-48 chars of a-z, 0-9, '-' or '_' (a neutral role, not a name)")
        if expires_days is not None and expires_days < 1:
            raise ValueError("--expires-days must be at least 1")
        code = secrets.token_urlsafe(24)
        invite_id = secrets.token_hex(6)
        now = int(time.time())
        expires_at = now + expires_days * 86400 if expires_days else None
        code_hash = hash_code(self.pepper, code)
        async with self.redis.pipeline() as pipe:
            pipe.hset(f"{_PREFIX}:{invite_id}", mapping={
                "label": label,
                "code_hash": code_hash,
                "created_at": now,
                "expires_at": expires_at or "",
                "revoked": "0",
            })
            pipe.set(f"{_PREFIX}:hash:{code_hash}", invite_id)
            pipe.sadd(_INDEX, invite_id)
            await pipe.execute()
        return Invite(invite_id, label, now, expires_at, False, dict.fromkeys(USAGE_ENDPOINTS, 0)), code

    async def get(self, invite_id: str) -> Invite | None:
        return _invite(invite_id, await self.redis.hgetall(f"{_PREFIX}:{invite_id}"))

    async def lookup(self, code: str) -> Invite | None:
        """The active invite matching ``code``, or None (unknown, revoked and expired look alike)."""
        if not code or len(code) > 128:
            return None
        invite_id = await self.redis.get(f"{_PREFIX}:hash:{hash_code(self.pepper, code)}")
        invite = await self.get(invite_id) if invite_id else None
        return invite if invite and invite.active() else None

    async def list(self) -> list[Invite]:
        ids = sorted(await self.redis.smembers(_INDEX))
        invites = [await self.get(invite_id) for invite_id in ids]
        return sorted((i for i in invites if i), key=lambda i: i.created_at)

    async def revoke(self, invite_id: str) -> bool:
        key = f"{_PREFIX}:{invite_id}"
        if not await self.redis.exists(key):
            return False
        await self.redis.hset(key, "revoked", "1")
        return True

    async def record_use(self, invite_id: str, endpoint: str) -> None:
        """Count one request per invite and endpoint. No image, no IP, no report is stored."""
        if endpoint in USAGE_ENDPOINTS:
            await self.redis.hincrby(f"{_PREFIX}:{invite_id}", f"uses_{endpoint}", 1)


def _when(timestamp: int | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(timestamp)) if timestamp else "never"


async def _run(args: argparse.Namespace) -> int:
    from redis.asyncio import Redis

    url = os.environ.get("REDIS_URL")
    pepper = os.environ.get("MERIT_INVITE_PEPPER")
    if not url or not pepper:
        print("Set REDIS_URL and MERIT_INVITE_PEPPER (the same values as the API).", file=sys.stderr)
        return 2
    async with Redis.from_url(url, decode_responses=True) as redis:
        store = InviteStore(redis, pepper)
        if args.command == "create":
            try:
                invite, code = await store.create(args.label, args.expires_days)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                return 2
            print(f"id:      {invite.id}")
            print(f"label:   {invite.label}")
            print(f"expires: {_when(invite.expires_at)}")
            print(f"code:    {code}")
            print("The code is shown only this once; Redis keeps only its HMAC hash.")
        elif args.command == "list":
            print(f"{'id':<12}  {'label':<20}  {'status':<8}  {'created':<20}  {'expires':<20}  analyze  explain")
            for invite in await store.list():
                status = "revoked" if invite.revoked else "active" if invite.active() else "expired"
                print(f"{invite.id:<12}  {invite.label:<20}  {status:<8}  {_when(invite.created_at):<20}  "
                      f"{_when(invite.expires_at):<20}  {invite.usage['analyze']:>7}  {invite.usage['explain']:>7}")
        elif args.command == "revoke":
            if not await store.revoke(args.id):
                print(f"No invite with id {args.id!r}.", file=sys.stderr)
                return 1
            print(f"Revoked {args.id}. Its sessions stop working on their next request.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.invites", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="create an invite and print its code once")
    create.add_argument("--label", required=True, help="neutral role label, e.g. reviewer-1")
    create.add_argument("--expires-days", type=int, default=None)
    commands.add_parser("list", help="list invites with status and usage counts (never codes)")
    revoke = commands.add_parser("revoke", help="revoke an invite by id")
    revoke.add_argument("id")
    return asyncio.run(_run(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
