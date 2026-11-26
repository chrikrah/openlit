# pylint: disable=missing-function-docstring
"""Browser-Use and Crawl4AI must not write into openlit's metrics registry.

``openlit.init`` passes every instrumentor the same dict of OTel instruments
(``OpenlitConfig.metrics_dict``). These wrappers used to add a list per operation
to it and append one float per call, which nothing read and nothing cleared.
"""

import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider

from openlit.instrumentation.browser_use import async_browser_use as async_bu
from openlit.instrumentation.browser_use import browser_use as sync_bu
from openlit.instrumentation.crawl4ai import async_crawl4ai as async_c4
from openlit.instrumentation.crawl4ai import crawl4ai as sync_c4

CALLS = 3


def _registry():
    return {"genai_requests": object(), "genai_client_operation_duration": object()}


def _ok(*_args, **_kwargs):
    return {"success": True}


async def _aok(*_args, **_kwargs):
    return {"success": True}


def _fail(*_args, **_kwargs):
    raise RuntimeError("boom")


async def _afail(*_args, **_kwargs):
    raise RuntimeError("boom")


def _wrap(factory, endpoint, metrics):
    return factory(
        endpoint,
        "0.0.0-test",
        "test-env",
        "test-app",
        TracerProvider().get_tracer(__name__),
        pricing_info={},
        capture_message_content=False,
        metrics=metrics,
        disable_metrics=False,
    )


@pytest.mark.parametrize(
    "factory, endpoint, call, is_async",
    [
        (sync_bu.general_wrap, "navigate", _ok, False),
        (sync_bu.general_wrap, "navigate", _fail, False),
        (async_bu.async_general_wrap, "navigate", _aok, True),
        (async_bu.async_general_wrap, "navigate", _afail, True),
        (sync_c4.general_wrap, "crawl", _ok, False),
        (sync_c4.general_wrap, "crawl", _fail, False),
        (async_c4.async_general_wrap, "crawl", _aok, True),
        (async_c4.async_general_wrap, "crawl", _afail, True),
    ],
)
def test_wrapper_leaves_metrics_registry_unchanged(factory, endpoint, call, is_async):
    metrics = _registry()
    before = dict(metrics)
    wrapped = _wrap(factory, endpoint, metrics)

    for _ in range(CALLS):
        try:
            result = wrapped(call, None, (), {})
            if is_async:
                asyncio.run(result)
        except RuntimeError:
            pass

    assert metrics == before
