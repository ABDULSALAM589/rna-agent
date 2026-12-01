"""Smoke-test the read paths used by the Streamlit dashboard."""

import httpx
import pytest

from app.api import app


@pytest.mark.asyncio
async def test_dashboard_read_routes_return_without_threadpool_deadlock():
    routes = (
        "/health",
        "/experiments/models",
        "/experiments",
        "/benchmarks/targets",
        "/evaluations",
        "/evaluations/leaderboard",
        "/cached-evaluations",
        "/benchmarks/runs",
        "/datasets/stanford",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for route in routes:
            response = await client.get(route, timeout=5)
            assert response.status_code == 200, (route, response.text)
