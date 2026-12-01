import httpx
import pytest

from tools.http import ExternalToolError, with_retries


async def test_http_error_does_not_expose_query_secret():
    request = httpx.Request("GET", "https://example.test/?api_key=secret")
    response = httpx.Response(400, request=request)

    async def operation():
        raise httpx.HTTPStatusError("bad", request=request, response=response)

    with pytest.raises(ExternalToolError) as captured:
        await with_retries(operation, attempts=1, provider="example")
    assert "secret" not in str(captured.value)
    assert str(captured.value) == "example request failed with HTTP 400"
