"""Unit tests for analytics_segment.py -- Gorilla /analytics/t compatibility.

Tests the pure mapper, the gated forwarder (dry-run, live, off),
the singleton lifecycle, and the end-to-end integration where
AnalyticsTracker._emit() automatically feeds the SegmentForwarder.
"""

import time
import threading
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from wandb_mcp_server.analytics import AnalyticsTracker, reset_analytics_tracker
from wandb_mcp_server.analytics_segment import (
    SEGMENT_EVENT_PREFIX,
    SegmentForwarder,
    get_segment_forwarder,
    map_to_segment_track,
    reset_segment_forwarder,
)
from wandb_mcp_server.harness import current_harness_context, extract_harness_context


@pytest.fixture(autouse=True)
def _reset():
    reset_segment_forwarder()
    reset_analytics_tracker()
    yield
    reset_segment_forwarder()
    reset_analytics_tracker()


# ---------------------------------------------------------------------------
# map_to_segment_track (pure mapper)
# ---------------------------------------------------------------------------


class TestMapToSegmentTrack:
    """Pure mapper function tests -- no I/O."""

    def _make_event(self, event_type: str, **overrides) -> Dict[str, Any]:
        base = {
            "schema_version": "1.1",
            "event_type": event_type,
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "alice",
        }
        base.update(overrides)
        return base

    def test_tool_call_basic(self):
        event = self._make_event(
            "tool_call",
            session_id="s1",
            tool_name="query_wandb_gql",
            mcp_tool_name="query_wandb_tool",
            runtime_surface="cloud_run",
            transport="http",
            deployment_type="hosted",
            environment="production",
            hosted_mode=True,
            usage_dimensions={"max_items_bucket": "26-50"},
            success=True,
        )
        result = map_to_segment_track(event)
        assert result is not None
        assert result["userId"] == "<h:2bd806c97f0e>"
        assert result["event"] == f"{SEGMENT_EVENT_PREFIX}.tool_call"
        assert result["properties"]["tool_name"] == "query_wandb_gql"
        assert result["properties"]["mcp_tool_name"] == "query_wandb_tool"
        assert result["properties"]["runtime_surface"] == "cloud_run"
        assert result["properties"]["transport"] == "http"
        assert result["properties"]["deployment_type"] == "hosted"
        assert result["properties"]["environment"] == "production"
        assert result["properties"]["hosted_mode"] is True
        assert result["properties"]["source"] == "wandb-mcp-server"
        assert result["properties"]["schema_version"] == "1.1"

    def test_harness_fields_are_base_properties(self):
        event = self._make_event(
            "tool_call",
            tool_name="query_wandb_gql",
            success=True,
            mcp_client_family="cursor",
            mcp_client_app="cursor",
            mcp_client_source="user_agent",
            mcp_protocol_version="2025-06-18",
            mcp_jsonrpc_method="tools.list",
            agent_harness="cursor",
            client_vendor="cursor",
            call_type="tools/list",
            mcp_client_name="cursor-internal-debug",
        )
        result = map_to_segment_track(event)
        assert result is not None
        properties = result["properties"]
        assert properties["mcp_client_family"] == "cursor"
        assert properties["mcp_client_app"] == "cursor"
        assert properties["mcp_client_source"] == "user_agent"
        assert properties["mcp_protocol_version"] == "2025-06-18"
        assert properties["mcp_jsonrpc_method"] == "tools.list"
        assert properties["agent_harness"] == "cursor"
        assert properties["client_vendor"] == "cursor"
        assert properties["call_type"] == "tools/list"
        assert "mcp_client_name" not in properties

    def test_tool_call_preserves_timestamp(self):
        event = self._make_event("tool_call", tool_name="t")
        result = map_to_segment_track(event)
        assert "timestamp" in result
        assert "2026-02-27" in result["timestamp"]

    def test_user_session_basic(self):
        event = self._make_event(
            "user_session",
            session_id="sess",
            actor_id="wandb_key:abcd1234",
            runtime_surface="local_stdio",
            transport="stdio",
            deployment_type="local",
        )
        result = map_to_segment_track(event)
        assert result["event"] == f"{SEGMENT_EVENT_PREFIX}.session_start"
        assert result["userId"] == "<h:38cb09a62dd5>"
        assert "email_domain" not in result["properties"]
        assert result["properties"]["runtime_surface"] == "local_stdio"
        assert result["properties"]["transport"] == "stdio"
        assert result["properties"]["deployment_type"] == "local"

    def test_request_basic(self):
        event = self._make_event(
            "request",
            request_id="r1",
            method="POST",
            path="/mcp/sse",
            status_code=200,
        )
        assert map_to_segment_track(event) is None

    def test_returns_none_for_unknown_event_type(self):
        event = self._make_event("unknown_type")
        assert map_to_segment_track(event) is None

    def test_anonymous_when_user_id_empty(self):
        event = self._make_event("tool_call", user_id="")
        result = map_to_segment_track(event)
        assert result is not None
        assert result["userId"] == "anonymous"

    def test_anonymous_when_user_id_missing(self):
        event = {"event_type": "tool_call", "timestamp": "t", "schema_version": "1.1"}
        result = map_to_segment_track(event)
        assert result is not None
        assert result["userId"] == "anonymous"

    def test_invalid_timestamp_omitted(self):
        event = self._make_event("tool_call", timestamp="not-a-date", tool_name="t")
        result = map_to_segment_track(event)
        assert result is not None
        assert "timestamp" not in result

    def test_extra_fields_not_leaked(self):
        event = self._make_event(
            "tool_call",
            tool_name="t",
            email_domain="evil.com",
        )
        result = map_to_segment_track(event)
        assert "email_domain" not in result["properties"]


# ---------------------------------------------------------------------------
# SegmentForwarder unit tests
# ---------------------------------------------------------------------------


class TestSegmentForwarder:
    def test_disabled_by_default(self):
        f = SegmentForwarder()
        assert f.enabled is False
        assert f.forward({"event_type": "tool_call", "user_id": "x"}) is None

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_dry_run_returns_payload(self):
        f = SegmentForwarder()
        assert f.dry_run is True
        event = {
            "schema_version": "1.0",
            "event_type": "tool_call",
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "bob",
            "tool_name": "query_weave",
            "success": True,
        }
        result = f.forward(event)
        assert result is not None
        assert result["userId"] == "<h:81b637d8fcd2>"

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_dry_run_skips_unmappable(self):
        f = SegmentForwarder()
        result = f.forward({"event_type": "unknown", "user_id": "x"})
        assert result is None

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_dry_run_records_forwarded_payloads(self):
        f = SegmentForwarder()
        event = {
            "schema_version": "1.0",
            "event_type": "tool_call",
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "carol",
            "tool_name": "t",
            "success": True,
        }
        f.forward(event)
        payloads = f.get_forwarded_payloads()
        assert len(payloads) == 1
        assert payloads[0]["userId"] == "<h:4c26d9074c27>"

    @patch.dict("os.environ", {"MCP_SEGMENT_FORWARD": "true"})
    @patch("wandb_mcp_server.analytics_segment._build_retry_session")
    def test_live_dispatches_post_in_background(self, mock_build):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_session = MagicMock()
        mock_session.post.return_value = mock_resp
        mock_build.return_value = mock_session

        f = SegmentForwarder(base_url="https://api.wandb.test")

        event = {
            "schema_version": "1.0",
            "event_type": "tool_call",
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "carol",
            "tool_name": "t",
            "success": True,
        }
        result = f.forward(event)
        assert result is not None

        time.sleep(0.5)
        mock_session.post.assert_called_once()
        url_arg = mock_session.post.call_args.args[0]
        assert "analytics/t" in url_arg

    @patch.dict("os.environ", {"MCP_SEGMENT_FORWARD": "true"})
    @patch("wandb_mcp_server.analytics_segment._build_retry_session")
    def test_live_handles_post_failure_gracefully(self, mock_build):
        mock_session = MagicMock()
        mock_session.post.side_effect = Exception("network")
        mock_build.return_value = mock_session

        f = SegmentForwarder(base_url="https://api.wandb.test")

        event = {
            "schema_version": "1.0",
            "event_type": "tool_call",
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "dan",
            "tool_name": "t",
            "success": True,
        }
        result = f.forward(event)
        assert result is not None

        time.sleep(0.5)
        mock_session.post.assert_called_once()

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_clear_forwarded_payloads(self):
        f = SegmentForwarder()
        event = {
            "schema_version": "1.0",
            "event_type": "tool_call",
            "timestamp": "2026-02-27T18:30:00+00:00",
            "user_id": "eve",
            "tool_name": "t",
            "success": True,
        }
        f.forward(event)
        assert len(f.get_forwarded_payloads()) == 1
        f.clear_forwarded_payloads()
        assert len(f.get_forwarded_payloads()) == 0

    @patch.dict("os.environ", {"MCP_SEGMENT_FORWARD": "true"})
    def test_live_queue_is_non_blocking_and_bounded(self, monkeypatch):
        monkeypatch.setattr(
            "wandb_mcp_server.analytics_segment.MCP_ANALYTICS_QUEUE_CAPACITY",
            2,
        )
        f = SegmentForwarder(base_url="https://api.wandb.test")
        started = threading.Event()
        release = threading.Event()

        def blocked_post(_payload):
            started.set()
            release.wait(timeout=2)

        monkeypatch.setattr(f, "_post", blocked_post)
        event = {
            "event_type": "tool_call",
            "user_id": "actor",
            "tool_name": "query_wandb_tool",
        }
        f.forward(event)
        assert started.wait(timeout=1)
        f.forward(event)
        before = time.monotonic()
        f.forward(event)

        assert time.monotonic() - before < 0.1
        assert f._executor.outstanding_count <= 2
        assert f.dropped_count == 1
        release.set()
        f._executor.shutdown(wait=True)

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_test_payload_history_is_bounded(self, monkeypatch):
        monkeypatch.setattr(
            "wandb_mcp_server.analytics_segment.MCP_ANALYTICS_TEST_BUFFER_CAPACITY",
            2,
        )
        f = SegmentForwarder()
        for index in range(3):
            f.forward(
                {
                    "event_type": "tool_call",
                    "user_id": "actor",
                    "tool_name": f"tool-{index}",
                }
            )

        assert len(f.get_forwarded_payloads()) == 2


# ---------------------------------------------------------------------------
# Singleton lifecycle
# ---------------------------------------------------------------------------


class TestSingleton:
    def test_get_returns_same_instance(self):
        assert get_segment_forwarder() is get_segment_forwarder()

    def test_reset_creates_new_instance(self):
        f1 = get_segment_forwarder()
        reset_segment_forwarder()
        assert get_segment_forwarder() is not f1

    def test_concurrent_initialization_returns_one_instance(self):
        barrier = threading.Barrier(8)
        results = []

        def resolve() -> None:
            barrier.wait()
            results.append(get_segment_forwarder())

        threads = [threading.Thread(target=resolve) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=1)

        assert len(results) == 8
        assert len({id(result) for result in results}) == 1


def test_segment_session_does_not_retry_wandb_overload() -> None:
    session = __import__(
        "wandb_mcp_server.analytics_segment",
        fromlist=["_build_retry_session"],
    )._build_retry_session()

    assert session.get_adapter("https://").max_retries.total == 0


# ---------------------------------------------------------------------------
# End-to-end: AnalyticsTracker._emit() -> SegmentForwarder
# ---------------------------------------------------------------------------


class TestEndToEndIntegration:
    """Verify that events emitted by AnalyticsTracker flow through to the
    SegmentForwarder when it is enabled."""

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_tracker_tool_call_reaches_forwarder(self):
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()
        assert forwarder.enabled is True

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_tool_call(
            tool_name="query_weave",
            session_id="s1",
            viewer_info="alice",
            params={"project": "test"},
            success=True,
        )

        payloads = forwarder.get_forwarded_payloads()
        assert len(payloads) == 1
        p = payloads[0]
        assert p["event"] == f"{SEGMENT_EVENT_PREFIX}.tool_call"
        assert p["properties"]["tool_name"] == "query_weave"

    @patch.dict(
        "os.environ",
        {"MCP_SEGMENT_DRY_RUN": "true", "MCP_LOG_PRIVACY_LEVEL": "standard"},
    )
    def test_v03_hex_payload_contract_remains_stable_and_private(self):
        reset_segment_forwarder()
        context = extract_harness_context(
            {},
            {
                "method": "initialize",
                "params": {"clientInfo": {"name": "codex-mcp-client", "version": "1"}},
            },
        ).with_call_type("tools/call")
        token = current_harness_context.set(context)
        try:
            AnalyticsTracker(enabled=True).track_tool_call(
                tool_name="query_wandb_tool",
                session_id="synthetic-session",
                viewer_info="historical-user",
                params={"query": "private-query-canary", "api_key": "private-key-canary"},
                success=True,
            )
        finally:
            current_harness_context.reset(token)

        [payload] = get_segment_forwarder().get_forwarded_payloads()
        properties = payload["properties"]
        assert payload["event"] == "mcp_server.tool_call"
        assert payload["userId"] == "historical-user"
        assert properties["tool_name"] == "query_wandb_tool"
        assert properties["mcp_client_app"] == "codex_cli"
        assert properties["agent_harness"] == "codex"
        assert properties["success"] is True
        assert "params" not in properties
        retained = str(payload)
        assert "private-query-canary" not in retained
        assert "private-key-canary" not in retained

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_tracker_user_session_reaches_forwarder(self):
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()

        from types import SimpleNamespace

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_user_session(
            session_id="sess-1",
            viewer_info=SimpleNamespace(username="bob", email="b@co.com"),
            api_key_hash="a" * 64,
        )

        payloads = forwarder.get_forwarded_payloads()
        assert len(payloads) == 1
        assert payloads[0]["userId"] == "bob"
        assert payloads[0]["event"] == f"{SEGMENT_EVENT_PREFIX}.session_start"

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_tracker_request_skips_forwarder(self):
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_request(
            request_id="r1",
            session_id="s1",
            method="POST",
            path="/mcp/sse",
            status_code=200,
            duration_ms=55.0,
            user_id="carol",
        )

        payloads = forwarder.get_forwarded_payloads()
        assert len(payloads) == 0

    def test_forwarder_inactive_does_not_accumulate(self):
        """When forwarder is off (default), no payloads should accumulate."""
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()
        assert forwarder.enabled is False

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_tool_call(
            tool_name="t",
            session_id="s",
            viewer_info="v",
        )
        assert len(forwarder.get_forwarded_payloads()) == 0

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_anonymous_events_forwarded(self):
        """Events without user_id should be forwarded as anonymous."""
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_tool_call(
            tool_name="t",
            session_id="s",
            viewer_info=None,
        )
        payloads = forwarder.get_forwarded_payloads()
        assert len(payloads) == 1
        assert payloads[0]["userId"] == "anonymous"

    @patch.dict("os.environ", {"MCP_SEGMENT_DRY_RUN": "true"})
    def test_compact_usage_dimensions_in_forwarded_payload(self):
        """Only allowlisted dimensions should reach Segment."""
        reset_segment_forwarder()
        forwarder = get_segment_forwarder()

        tracker = AnalyticsTracker(enabled=True)
        tracker.track_tool_call(
            tool_name="gql",
            session_id="s",
            viewer_info="alice",
            params={
                "api_key": "super_secret",
                "entity": "my-team",
                "max_items": 50,
                "include_files": True,
            },
        )

        payloads = forwarder.get_forwarded_payloads()
        assert len(payloads) == 1
        properties = payloads[0]["properties"]
        assert "params" not in properties
        assert properties["usage_dimensions"] == {
            "include_files": True,
            "max_items_bucket": "26-50",
        }
        assert "super_secret" not in str(properties)


@pytest.mark.parametrize("privacy", ["standard", "strict"])
def test_event_id_matches_logged_event_and_warehouse_properties(monkeypatch, privacy):
    from uuid import UUID
    from wandb_mcp_server.analytics import analytics_logger

    monkeypatch.setenv("MCP_SEGMENT_DRY_RUN", "true")
    monkeypatch.setenv("MCP_LOG_PRIVACY_LEVEL", privacy)
    records = []
    monkeypatch.setattr(analytics_logger, "info", lambda *args, extra: records.append(extra))
    tracker = AnalyticsTracker(enabled=True)
    for _ in range(2):
        tracker.track_tool_call("fixture", None, "viewer", success=False, registered_tool=False)
    forwarded = get_segment_forwarder().get_forwarded_payloads()
    for record, payload in zip(records, forwarded, strict=True):
        event_id = record["json_fields"]["tool_call_event_id"]
        assert UUID(event_id).version == 4 and event_id == payload["properties"]["tool_call_event_id"]
        assert "tool_call_event_id" not in record["labels"]
        assert payload["properties"]["registered_tool"] is False
        assert record["labels"]["tool_name"] == "unregistered"
    assert len({r["json_fields"]["tool_call_event_id"] for r in records}) == 2
