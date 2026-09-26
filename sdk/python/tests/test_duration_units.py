"""Tests pinning gen_ai.client.operation.duration to seconds."""

from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from openlit._config import OpenlitConfig
from openlit.instrumentation.browser_use import async_browser_use, browser_use
from openlit.instrumentation.crawl4ai import async_crawl4ai, crawl4ai
from openlit.semcov import SemanticConvention

DURATION = SemanticConvention.GEN_AI_CLIENT_OPERATION_DURATION

# The operation takes two and a half seconds. Written in seconds the value is
# 2.5; the millisecond reading of the same operation is 2500, which is what the
# assertions below rule out.
ELAPSED = 2.5
START = 1_000_000.0


class _Clock:  # pylint: disable=too-few-public-methods
    """A time.time() stand-in that reports a fixed elapsed interval."""

    def __init__(self, elapsed=ELAPSED):
        self._elapsed = elapsed
        self._started = False

    def time(self):
        """Return the start time once, then the end time for every later call."""

        if not self._started:
            self._started = True
            return START
        return START + self._elapsed


def _tracer_and_exporter(name):
    OpenlitConfig.reset_to_defaults()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(name), exporter


def _metrics_dict():
    """A metrics collection these instrumentations will write into.

    Both wrappers gate metrics on `if not disable_metrics and metrics:`, so an
    empty dict is falsy and skips the branch. In use the dict is the populated
    instrument collection, so seed one entry to reach the code under test.
    """

    return {"seeded": 0}


def _wrapper_kwargs(tracer, metrics):
    return {
        "version": "test-version",
        "environment": "test-env",
        "application_name": "test-app",
        "tracer": tracer,
        "pricing_info": {},
        "capture_message_content": False,
        "metrics": metrics,
        "disable_metrics": False,
    }


def _crawl_result(url="https://example.com"):
    return SimpleNamespace(
        success=True,
        url=url,
        html="<html></html>",
        markdown="",
        cleaned_html="",
        extracted_content=None,
        links={},
        media={},
        metadata={},
        status_code=200,
        error_message=None,
    )


def _assert_seconds(span):
    """The recorded duration is the elapsed seconds, not the milliseconds."""

    duration = span.attributes[DURATION]
    assert duration == pytest.approx(ELAPSED)
    assert duration != pytest.approx(ELAPSED * 1000)


def _only_span(exporter):
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


def test_browser_use_sync_success_duration_is_seconds(monkeypatch):
    """browser_use.general_wrap success path reports seconds."""

    monkeypatch.setattr(browser_use, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-browser-use-sync")
    wrapper = browser_use.general_wrap(
        "agent.pause", **_wrapper_kwargs(tracer, metrics={})
    )

    wrapper(lambda *a, **kw: None, SimpleNamespace(), (), {})

    span = _only_span(exporter)
    assert span.status.status_code is not StatusCode.ERROR
    _assert_seconds(span)


def test_browser_use_sync_error_duration_is_seconds(monkeypatch):
    """browser_use.general_wrap error path reports seconds."""

    monkeypatch.setattr(browser_use, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-browser-use-sync-error")
    wrapper = browser_use.general_wrap(
        "agent.stop", **_wrapper_kwargs(tracer, metrics={})
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("browser gone")

    with pytest.raises(RuntimeError):
        wrapper(boom, SimpleNamespace(), (), {})

    _assert_seconds(_only_span(exporter))


@pytest.mark.asyncio
async def test_browser_use_async_success_duration_is_seconds(monkeypatch):
    """async_browser_use.async_general_wrap success path reports seconds."""

    monkeypatch.setattr(async_browser_use, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-browser-use-async")
    wrapper = async_browser_use.async_general_wrap(
        "agent.step", **_wrapper_kwargs(tracer, metrics={})
    )

    async def wrapped(*_args, **_kwargs):
        return None

    await wrapper(wrapped, SimpleNamespace(), (), {})

    span = _only_span(exporter)
    assert span.status.status_code is not StatusCode.ERROR
    _assert_seconds(span)


@pytest.mark.asyncio
async def test_browser_use_async_error_duration_is_seconds(monkeypatch):
    """async_browser_use.async_general_wrap error path reports seconds."""

    monkeypatch.setattr(async_browser_use, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-browser-use-async-error")
    wrapper = async_browser_use.async_general_wrap(
        "agent.run", **_wrapper_kwargs(tracer, metrics={})
    )

    async def boom(*_args, **_kwargs):
        raise RuntimeError("agent gone")

    with pytest.raises(RuntimeError):
        await wrapper(boom, SimpleNamespace(), (), {})

    _assert_seconds(_only_span(exporter))


def test_crawl4ai_sync_success_duration_is_seconds(monkeypatch):
    """crawl4ai.general_wrap success path reports seconds on span and metrics."""

    monkeypatch.setattr(crawl4ai, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-crawl4ai-sync")
    metrics = _metrics_dict()
    wrapper = crawl4ai.general_wrap(
        "crawl4ai.run", **_wrapper_kwargs(tracer, metrics=metrics)
    )

    wrapper(lambda *a, **kw: _crawl_result(), SimpleNamespace(), (), {})

    span = _only_span(exporter)
    assert span.status.status_code is not StatusCode.ERROR
    _assert_seconds(span)
    assert metrics["crawl4ai.crawl.duration"] == [pytest.approx(ELAPSED)]


def test_crawl4ai_sync_error_duration_is_seconds(monkeypatch):
    """crawl4ai.general_wrap error path reports seconds."""

    monkeypatch.setattr(crawl4ai, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-crawl4ai-sync-error")
    wrapper = crawl4ai.general_wrap(
        "crawl4ai.run", **_wrapper_kwargs(tracer, metrics={})
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("crawl failed")

    with pytest.raises(RuntimeError):
        wrapper(boom, SimpleNamespace(), (), {})

    _assert_seconds(_only_span(exporter))


@pytest.mark.asyncio
async def test_crawl4ai_async_success_duration_is_seconds(monkeypatch):
    """async_crawl4ai._handle_regular_response reports seconds."""

    monkeypatch.setattr(async_crawl4ai, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-crawl4ai-async")
    metrics = _metrics_dict()
    wrapper = async_crawl4ai.async_general_wrap(
        "crawl4ai.arun", **_wrapper_kwargs(tracer, metrics=metrics)
    )

    async def wrapped(*_args, **_kwargs):
        return _crawl_result()

    await wrapper(wrapped, SimpleNamespace(), (), {})

    span = _only_span(exporter)
    assert span.status.status_code is not StatusCode.ERROR
    _assert_seconds(span)
    assert metrics["crawl4ai.crawl.duration"] == [pytest.approx(ELAPSED)]


@pytest.mark.asyncio
async def test_crawl4ai_async_error_duration_is_seconds(monkeypatch):
    """async_crawl4ai.async_general_wrap error path reports seconds."""

    monkeypatch.setattr(async_crawl4ai, "time", _Clock())
    tracer, exporter = _tracer_and_exporter("test-crawl4ai-async-error")
    wrapper = async_crawl4ai.async_general_wrap(
        "crawl4ai.arun", **_wrapper_kwargs(tracer, metrics={})
    )

    async def boom(*_args, **_kwargs):
        raise RuntimeError("crawl failed")

    with pytest.raises(RuntimeError):
        await wrapper(boom, SimpleNamespace(), (), {})

    _assert_seconds(_only_span(exporter))


@pytest.mark.asyncio
async def test_crawl4ai_async_stream_duration_is_seconds(monkeypatch):
    """async_crawl4ai streaming finalization reports seconds.

    The streaming wrapper returns its tracked generator from inside the
    `with tracer.start_as_current_span(...)` block, so the span has already
    ended by the time `_finalize_metrics` runs and its `set_attribute` call is
    dropped. That is a separate defect; the corrected arithmetic is observable
    here through the metrics entry, which is written from the same value.
    """

    monkeypatch.setattr(async_crawl4ai, "time", _Clock())
    tracer, _exporter = _tracer_and_exporter("test-crawl4ai-async-stream")
    metrics = _metrics_dict()
    wrapper = async_crawl4ai.async_general_wrap(
        "crawl4ai.arun_many", **_wrapper_kwargs(tracer, metrics=metrics)
    )

    async def wrapped(*_args, **_kwargs):
        async def generate():
            yield _crawl_result()

        return generate()

    tracked = await wrapper(wrapped, SimpleNamespace(), (), {})
    assert [result async for result in tracked]

    assert metrics["crawl4ai.crawl.stream.duration"] == [pytest.approx(ELAPSED)]
