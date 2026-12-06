"""Integration coverage against a dedicated, disposable Redis database."""

import asyncio
import os

import pytest
from redis.asyncio import Redis

from app import live


def test_quota_is_atomic_and_metrics_keep_last_gpu_sample(monkeypatch):
    url = os.environ.get("MERIT_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set MERIT_TEST_REDIS_URL to a disposable Redis database.")

    async def run():
        async with Redis.from_url(url, decode_responses=True) as redis:
            monkeypatch.setattr(live, "WINDOW_MS", 200)
            quotas = [live.RedisQuota(redis, "synthetic") for _ in range(10)]
            results = await asyncio.gather(*(q.retry_after("203.0.113.1") for q in quotas))
            assert results.count(0) == 3
            assert all(retry == 1 for retry in results if retry)
            assert await quotas[0].retry_after("203.0.113.2") == 0
            await asyncio.sleep(0.25)
            assert await quotas[0].retry_after("203.0.113.1") == 0

            sample_at = int(live.time.time())
            clock = sample_at
            monkeypatch.setattr(live.time, "time", lambda: clock)
            store = live.MetricsStore(redis)
            await store.sample({"state": "ready", "cpu_percent": 10})
            await store.record(200, 50)
            assert (await store.snapshot())["gpu"]["state"] == "ready"
            clock += 20
            await store.record(429, 20)
            body = await store.snapshot()
            assert body["gpu"] == {"last_sample_at": sample_at, "state": "offline", "cpu_percent": 10}
            assert sum(row["rate_limited"] for row in body["traffic"] if "rate_limited" in row) == 1

    asyncio.run(run())
