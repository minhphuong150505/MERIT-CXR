"""Authenticated GPU transport and Redis-backed upload quota and telemetry."""

from __future__ import annotations

import json
import time
from hmac import digest
from uuid import uuid4

import httpx

WINDOW_MS = 60_000
HISTORY_SECONDS = 24 * 60 * 60
_QUOTA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local window = tonumber(ARGV[1])
local limit = tonumber(ARGV[3]) or 3
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
if redis.call('ZCARD', KEYS[1]) >= limit then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    return math.ceil((tonumber(oldest[2]) + window - now) / 1000)
end
redis.call('ZADD', KEYS[1], now, ARGV[2])
redis.call('PEXPIRE', KEYS[1], window)
return 0
"""


async def gpu_request(request, method: str, path: str, *, timeout: float, review_consent: bool = False, **kwargs):
    settings = request.app.state.settings
    url = httpx.URL(settings.inference_url)
    if path:
        url = url.copy_with(path=path, query=None)
    transport = getattr(request.app.state, "inference_transport", None)
    headers = {"Authorization": f"Bearer {settings.inference_token}"} if settings.inference_token else {}
    if review_consent:
        headers["X-External-Review-Consent"] = "1"
    async with httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False) as client:
        return await client.request(method, url, headers=headers, **kwargs)


class RedisQuota:
    def __init__(self, redis, secret: str, *, limit: int = 3, prefix: str = "merit:quota"):
        self.redis = redis
        self.secret = secret
        self.limit = int(limit)
        self.prefix = prefix

    async def retry_after(self, ip: str) -> int:
        key = digest(self.secret.encode(), ip.encode(), "sha256").hex()
        return int(
            await self.redis.eval(
                _QUOTA, 1, f"{self.prefix}:{key}", WINDOW_MS, uuid4().hex, self.limit
            )
        )


class MetricsStore:
    def __init__(self, redis):
        self.redis = redis

    async def record(self, status: int, duration_ms: int) -> None:
        bucket = int(time.time()) // 60 * 60
        key = f"merit:traffic:{bucket}"
        category = (
            "success" if status == 200 else "rate_limited" if status == 429
            else "guardrail" if 400 <= status < 500 else "unavailable" if status == 503 else "error"
        )
        async with self.redis.pipeline() as pipe:
            pipe.hincrby(key, "requests", 1)
            pipe.hincrby(key, category, 1)
            pipe.hincrby(key, "duration_ms", duration_ms)
            pipe.expireat(key, bucket + HISTORY_SECONDS + 60)
            pipe.zadd("merit:traffic:index", {bucket: bucket})
            pipe.zremrangebyscore("merit:traffic:index", "-inf", bucket - HISTORY_SECONDS)
            await pipe.execute()

    async def sample(self, data: dict) -> None:
        timestamp = int(time.time())
        bucket = timestamp // 60 * 60
        payload = json.dumps({"last_sample_at": timestamp, **data})
        async with self.redis.pipeline() as pipe:
            pipe.set("merit:gpu:latest", payload)
            pipe.set(f"merit:gpu:{bucket}", payload, ex=HISTORY_SECONDS)
            await pipe.execute()

    async def snapshot(self) -> dict:
        now = int(time.time())
        current = now // 60 * 60
        buckets = [
            int(value) for value in await self.redis.zrangebyscore(
                "merit:traffic:index", current - HISTORY_SECONDS + 60, current,
            )
        ]
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.get("merit:gpu:latest")
            for bucket in buckets:
                pipe.hgetall(f"merit:traffic:{bucket}")
            sample, *traffic = await pipe.execute()
        gpu = json.loads(sample) if sample else {"last_sample_at": None}
        if not gpu["last_sample_at"] or now - gpu["last_sample_at"] >= 15:
            gpu["state"] = "offline"
        return {
            "as_of": now,
            "gpu": gpu,
            "traffic": [
                {"at": bucket, **{key: int(value) for key, value in row.items()}}
                for bucket, row in zip(buckets, traffic, strict=True) if row
            ],
        }
