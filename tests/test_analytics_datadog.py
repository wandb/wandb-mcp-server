"""Unit tests for analytics_datadog.py -- Datadog HTTP Logs Intake forwarder.

Tests the mapper (severity, attributes, PII exclusion), the gated forwarder
(off, enabled, missing key), the singleton lifecycle, and E2E integration
where AnalyticsTracker._emit() feeds the DatadogForwarder.
"""

import threading
import time
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from wandb_mcp_server.analytics import AnalyticsTracker, reset_analytics_tracker
from wandb_mcp_server.analytics_datadog import (
    DatadogForwarder,
    get_datadog_forwarder,
    map_to_datadog_log,
    reset_datadog_forwarder,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_datadog_forwarder()
    reset_analytics_tracker()
    yield
    reset_datadog_forwarder()
    reset_analytics_tracker()


def _make_event(event_type: str, **overrides) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "schema_version": "1.1",
        "event_type": event_type,
        "timestamp": "2026-04-13T12:00:00+00:00",
        "user_id": "alice",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# map_to_datadog_log -- severity mapping
# ---------------------------------------------------------------------------


class TestSeverityMapping:
    """Datadog status field must reflect operational severity."""

    def test_success_tool_call_is_info(self):
        event = _make_event("tool_call", tool_name="query_traces", success=True)
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "info"

    def test_failed_tool_call_is_error(self):
        event = _make_event("tool_call", tool_name="query_traces", success=False)
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "error"

    def test_tool_call_with_error_string_is_error(self):
        event = _make_event("tool_call", tool_name="create_report", success=False, error="CommError: 404 Not Found")
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "error"

    def test_request_200_is_info(self):
        event = _make_event("request", method="POST", path="/mcp", status_code=200)
        entry = map_to_datadog_log(event, dd_env="prod", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "info"

    def test_request_401_is_warn(self):
        event = _make_event("request", method="POST", path="/mcp", status_code=401)
        entry = map_to_datadog_log(event, dd_env="prod", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "warn"

    def test_request_500_is_error(self):
        event = _make_event("request", method="POST", path="/mcp", status_code=500)
        entry = map_to_datadog_log(event, dd_env="prod", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "error"

    def test_session_is_info(self):
        event = _make_event("user_session", session_id="s1")
        entry = map_to_datadog_log(event, dd_env="prod", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "info"

    def test_error_field_overrides_success_true(self):
        event = _make_event("tool_call", tool_name="x", success=True, error="ValueError: bad")
        entry = map_to_datadog_log(event, dd_env="prod", dd_version="0.3.0", dd_service="mcp")
        assert entry["status"] == "error"


# ---------------------------------------------------------------------------
# map_to_datadog_log -- DD reserved attributes
# ---------------------------------------------------------------------------


class TestDatadogAttributes:
    """Structured attributes for automatic DD faceting and dashboards."""

    def test_environment_has_one_tag_without_losing_application_context(self):
        event = _make_event("tool_call", environment="staging")
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="v", dd_service="mcp")
        assert "env:staging" in entry["ddtags"].split(",")
        assert not any(tag.startswith("environment:") for tag in entry["ddtags"].split(","))
        assert entry["attributes"]["environment"] == "staging"

    @pytest.mark.parametrize("event_type", ["tool_call", "user_session", "request"])
    def test_identity_appears_only_in_reserved_usr_field(self, event_type):
        event = _make_event(event_type, actor_id="test-user", user_id="test-user")
        entry = map_to_datadog_log(event, dd_env="test", dd_version="v", dd_service="mcp")
        assert entry["attributes"]["usr"] == {"id": "test-user"}
        assert "actor_id" not in entry["attributes"]
        assert "user_id" not in entry["attributes"]
        assert "test-user" not in entry["message"]
        assert "test-user" not in entry["ddtags"]
        assert event["actor_id"] == event["user_id"] == "test-user"

    def test_redundant_attributes_are_removed_without_losing_operational_fields(self):
        event = _make_event(
            "tool_call",
            tool_name="query_wandb_tool",
            mcp_tool_name="query_wandb_tool",
            success=False,
            duration_ms=12.5,
            error="input_validation: Invalid tool arguments",
            error_diagnostics={
                "category": "input_validation",
                "exception_type": "ToolError",
                "cause_type": "ValidationError",
                "validation_fields": ["resource"],
                "validation_codes": ["literal_error"],
            },
            usage_dimensions={"resource": "project"},
            runtime_surface="cloud_run",
            transport="http",
            deployment_type="hosted",
            agent_harness="generic",
            call_type="tools/call",
        )
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="v", dd_service="mcp")
        attrs = entry["attributes"]
        for redundant in ("labels", "mcp_tool_name", "duration_ms"):
            assert redundant not in attrs
        assert attrs["tool"] == {"name": "query_wandb_tool"}
        assert attrs["tool_name"] == "query_wandb_tool"
        assert attrs["event_type"] == "tool_call"
        assert attrs["success"] is False
        assert attrs["duration"] == 12_500_000
        assert attrs["error"] == {"kind": "input_validation", "message": "Invalid tool arguments"}
        assert attrs["error_diagnostics"] == event["error_diagnostics"]
        assert attrs["usage_dimensions"] == {"resource": "project"}
        assert entry["status"] == "error"
        for tag in (
            "env:staging",
            "service:mcp",
            "event_type:tool_call",
            "tool_name:query_wandb_tool",
            "success:false",
        ):
            assert tag in entry["ddtags"].split(",")

    def test_duration_in_nanoseconds(self):
        event = _make_event("tool_call", tool_name="query_traces", success=True, duration_ms=245.5)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["attributes"]["duration"] == 245_500_000

    @pytest.mark.parametrize(
        "duration_ms,duration_ns", [(0, 0), (0.125, 125_000), (12.345678, 12_345_678), (245.5, 245_500_000)]
    )
    def test_latency_has_one_precise_measure_and_readable_message(self, duration_ms, duration_ns):
        event = _make_event("tool_call", tool_name="query_wandb_tool", success=True, duration_ms=duration_ms)
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="v", dd_service="mcp")
        assert "duration_ms" not in entry["attributes"]
        assert entry["attributes"]["duration"] == duration_ns
        assert f"({duration_ms:.0f}ms)" in entry["message"]
        assert event["duration_ms"] == duration_ms

    def test_duration_absent_when_none(self):
        event = _make_event("tool_call", tool_name="x", success=True)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "duration" not in entry["attributes"]

    def test_http_attributes_on_request(self):
        event = _make_event("request", method="POST", path="/mcp", status_code=200, duration_ms=50)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        http = entry["attributes"]["http"]
        assert http["status_code"] == 200
        assert http["method"] == "POST"
        assert http["url_details"]["path"] == "/mcp"

    def test_http_attributes_absent_for_tool_call(self):
        event = _make_event("tool_call", tool_name="x", success=True)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "http" not in entry["attributes"]

    def test_error_kind_and_message_parsed(self):
        event = _make_event("tool_call", tool_name="create_report", success=False, error="CommError: 404 Not Found")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        err = entry["attributes"]["error"]
        assert err["kind"] == "CommError"
        assert err["message"] == "404 Not Found"

    def test_error_without_colon_uses_default_kind(self):
        event = _make_event("tool_call", tool_name="x", success=False, error="something went wrong")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["attributes"]["error"]["kind"] == "Error"
        assert entry["attributes"]["error"]["message"] == "something went wrong"

    def test_usr_id_present(self):
        event = _make_event("tool_call", tool_name="x", success=True, user_id="alice")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["attributes"]["usr"]["id"] == "alice"

    def test_usr_id_absent_when_none(self):
        event = _make_event("tool_call", tool_name="x", success=True, user_id=None)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "usr" not in entry["attributes"]

    def test_tool_attributes(self):
        event = _make_event(
            "tool_call",
            tool_name="count_traces",
            mcp_tool_name="count_weave_traces_tool",
            runtime_surface="cloud_run",
            transport="http",
            deployment_type="hosted",
            environment="production",
            hosted_mode=True,
            success=True,
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        tool = entry["attributes"]["tool"]
        assert tool["name"] == "count_traces"
        assert tool["mcp_name"] == "count_weave_traces_tool"
        assert "success" not in tool
        assert entry["attributes"]["success"] is True
        assert entry["attributes"]["tool_name"] == "count_traces"
        assert entry["attributes"]["mcp_tool_name"] == "count_weave_traces_tool"
        assert entry["attributes"]["runtime_surface"] == "cloud_run"
        assert entry["attributes"]["transport"] == "http"
        assert entry["attributes"]["deployment_type"] == "hosted"
        assert entry["attributes"]["environment"] == "production"
        assert entry["attributes"]["hosted_mode"] is True
        assert "runtime_surface:cloud_run" in entry["ddtags"]
        assert "transport:http" in entry["ddtags"]
        assert "deployment_type:hosted" in entry["ddtags"]
        assert "mcp_tool_name:count_weave_traces_tool" not in entry["ddtags"]

    def test_mcp_harness_tags_and_attributes(self):
        event = _make_event(
            "request",
            method="POST",
            path="/mcp",
            status_code=200,
            mcp_client_family="claude",
            mcp_client_app="claude_code",
            mcp_client_source="session_metadata",
            mcp_protocol_version="2025-06-18",
            mcp_jsonrpc_method="tools.call",
            mcp_client_name="claude-code",
            agent_harness="claude_code",
            client_vendor="anthropic",
            call_type="tools/call",
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")

        assert "agent_harness:claude_code" in entry["ddtags"]
        assert "client_vendor:anthropic" not in entry["ddtags"]
        assert "call_type:tools/call" in entry["ddtags"]
        assert "mcp_client_family:claude" not in entry["ddtags"]
        assert "claude-code" not in entry["ddtags"]
        assert entry["attributes"]["mcp"]["client"] == {
            "agent_harness": "claude_code",
            "vendor": "anthropic",
            "family": "claude",
            "app": "claude_code",
            "source": "session_metadata",
        }
        assert entry["attributes"]["mcp"]["protocol"] == {
            "call_type": "tools/call",
            "version": "2025-06-18",
            "jsonrpc_method": "tools.call",
        }

    def test_session_id_forwarded(self):
        event = _make_event("tool_call", tool_name="x", success=True, session_id="sess_abc")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["attributes"]["session_id"] == "sess_abc"

    def test_tool_call_includes_raw_analytics_parity_fields(self):
        event = _make_event(
            "tool_call",
            tool_name="get_run_history",
            success=True,
            duration_ms=546.08,
            release_version="0.3.5",
            timestamp="2026-05-27T17:58:00+00:00",
            usage_dimensions={"samples_bucket": "11-25"},
            runtime_surface="cloud_run",
            transport="http",
            deployment_type="hosted",
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        attrs = entry["attributes"]

        assert attrs["schema_version"] == "1.1"
        assert attrs["release_version"] == "0.3.5"
        assert attrs["timestamp"] == "2026-05-27T17:58:00+00:00"
        assert attrs["tool_name"] == "get_run_history"
        assert attrs["success"] is True
        assert attrs["duration"] == 546_080_000
        assert "duration_ms" not in attrs
        assert attrs["usage_dimensions"] == {"samples_bucket": "11-25"}
        assert "params" not in attrs
        assert "labels" not in attrs


# ---------------------------------------------------------------------------
# map_to_datadog_log -- PII exclusion
# ---------------------------------------------------------------------------


class TestPIIExclusion:
    """Datadog must NOT receive params, api_key_hash, metadata, or email_domain."""

    def test_raw_params_are_excluded(self):
        event = _make_event(
            "tool_call",
            tool_name="query_traces",
            success=True,
            params={"query": "query { viewer { username } }"},
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "params" not in entry["attributes"]
        assert "viewer" not in str(entry)

    def test_params_with_secrets_are_excluded(self):
        event = _make_event(
            "tool_call",
            tool_name="query_traces",
            success=True,
            params={"api_key": "secret", "Authorization": "Bearer token", "token": "x"},
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "params" not in entry["attributes"]
        assert "secret" not in str(entry)
        assert "Bearer token" not in str(entry)

    def test_usage_dimensions_are_preserved(self):
        event = _make_event(
            "tool_call",
            tool_name="get_run_history",
            success=True,
            usage_dimensions={
                "samples_bucket": "11-25",
                "max_items_bucket": "51-100",
            },
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["attributes"]["usage_dimensions"] == {
            "samples_bucket": "11-25",
            "max_items_bucket": "51-100",
        }

    def test_usage_dimensions_do_not_accept_raw_params(self):
        event = _make_event(
            "tool_call",
            tool_name="get_run_history",
            success=True,
            params={"entity_name": "team", "project_name": "project", "run_id": "abc123"},
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "params" not in entry["attributes"]

    def test_params_do_not_become_tags(self):
        event = _make_event(
            "tool_call",
            tool_name="get_run_history",
            success=True,
            params={"entity_name": "team", "project_name": "project", "run_id": "abc123"},
        )
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        tags = entry["ddtags"]
        assert "team" not in tags
        assert "project" not in tags
        assert "abc123" not in tags

    def test_api_key_hash_excluded(self):
        event = _make_event("user_session", session_id="s1", api_key_hash="abcdef1234567890")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "api_key_hash" not in entry["attributes"]

    def test_metadata_excluded(self):
        event = _make_event("user_session", session_id="s1", metadata={"client": "cursor"})
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "metadata" not in entry["attributes"]

    def test_email_domain_excluded(self):
        event = _make_event("tool_call", tool_name="x", success=True, email_domain="acme.com")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "email_domain" not in entry["attributes"]


# ---------------------------------------------------------------------------
# map_to_datadog_log -- tags and top-level fields
# ---------------------------------------------------------------------------


class TestTagsAndTopLevel:
    """Verify ddtags, ddsource, hostname, service, message."""

    def test_tags_contain_only_low_cardinality_operational_dimensions(self):
        event = _make_event("tool_call", tool_name="count_traces", success=True)
        entry = map_to_datadog_log(event, dd_env="staging", dd_version="0.3.0", dd_service="wandb-mcp-server")
        tags = entry["ddtags"]
        assert "env:staging" in tags
        assert "service:wandb-mcp-server" in tags
        assert "version:0.3.0" not in tags
        assert entry["attributes"]["service_version"] == "0.3.0"
        assert "event_type:tool_call" in tags
        assert "tool_name:count_traces" in tags
        assert "success:true" in tags

    def test_ddsource_is_wandb(self):
        event = _make_event("tool_call", tool_name="x", success=True)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["ddsource"] == "wandb-mcp-server"

    @patch.dict("os.environ", {"K_REVISION": "mcp-server-00042-abc"})
    def test_hostname_from_k_revision(self):
        event = _make_event("tool_call", tool_name="x", success=True)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert entry["hostname"] == "mcp-server-00042-abc"

    def test_message_is_human_readable(self):
        event = _make_event("tool_call", tool_name="query_traces", success=True, duration_ms=100)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        msg = entry["message"]
        assert "mcp.tool_call.query_traces" in msg
        assert "100ms" in msg

    def test_message_for_error_tool_call(self):
        event = _make_event("tool_call", tool_name="create_report", success=False, error="CommError: timeout")
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "ERROR" in entry["message"]

    def test_message_for_request(self):
        event = _make_event("request", method="POST", path="/mcp", status_code=200, duration_ms=50)
        entry = map_to_datadog_log(event, dd_env="s", dd_version="v", dd_service="svc")
        assert "POST /mcp -> 200" in entry["message"]


# ---------------------------------------------------------------------------
# DatadogForwarder -- gating and modes
# ---------------------------------------------------------------------------


class TestDatadogForwarder:
    """Forwarder gating via env vars."""

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "false"}, clear=False)
    def test_disabled_by_default(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        assert not fwd.enabled

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "abc123"}, clear=False)
    def test_enabled_with_key(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        assert fwd.enabled

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": ""}, clear=False)
    def test_disabled_without_key(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        assert not fwd.enabled

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "", "DD_AGENT_HOST": ""},
        clear=False,
    )
    def test_forwarder_without_key_warns_on_serverless(self):
        """Serverless / Cloud Run misconfig: no DD_AGENT_HOST -> WARN (loud, needs action)."""
        reset_datadog_forwarder()
        with patch("wandb_mcp_server.analytics_datadog.logger") as mock_logger:
            fwd = DatadogForwarder()
            assert not fwd.enabled
            mock_logger.warning.assert_called_once()
            mock_logger.debug.assert_not_called()

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "", "DD_AGENT_HOST": "10.0.0.1"},
        clear=False,
    )
    def test_forwarder_without_key_debugs_in_agent_mode(self):
        """K8s agent-mode: DD_AGENT_HOST set -> DEBUG (agent handles it, not a misconfig)."""
        reset_datadog_forwarder()
        with patch("wandb_mcp_server.analytics_datadog.logger") as mock_logger:
            fwd = DatadogForwarder()
            assert not fwd.enabled
            mock_logger.debug.assert_called_once()
            mock_logger.warning.assert_not_called()

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "false"}, clear=False)
    def test_forward_returns_none_when_disabled(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        result = fwd.forward(_make_event("tool_call", tool_name="x", success=True))
        assert result is None
        assert fwd.get_forwarded_payloads() == []

    @patch.dict(
        "os.environ",
        {
            "MCP_DATADOG_FORWARD": "true",
            "DD_API_KEY": "testkey",
            "DD_ENV": "test",
            "DD_VERSION": "0.3.0",
            "DD_SERVICE": "test-mcp",
        },
        clear=False,
    )
    def test_forward_builds_entry_and_records(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder(capture_payloads=True)
        with patch.object(fwd, "_post"):
            event = _make_event("tool_call", tool_name="query_traces", success=True, duration_ms=100)
            entry = fwd.forward(event)
            assert entry is not None
            assert entry["status"] == "info"
            assert entry["service"] == "test-mcp"
            assert len(fwd.get_forwarded_payloads()) == 1

    @patch.dict(
        "os.environ",
        {
            "MCP_DATADOG_FORWARD": "true",
            "DD_API_KEY": "testkey",
        },
        clear=False,
    )
    def test_production_forwarder_does_not_retain_payload_history(self):
        fwd = DatadogForwarder()
        with patch.object(fwd, "_post"):
            assert fwd.forward(_make_event("tool_call", tool_name="x", success=True))
            assert fwd.get_forwarded_payloads() == []

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey"},
        clear=False,
    )
    def test_post_called_in_background(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        mock_post = MagicMock()
        with patch.object(fwd, "_post", mock_post):
            event = _make_event("tool_call", tool_name="x", success=True)
            fwd.forward(event)
            fwd._executor.shutdown(wait=True)
            mock_post.assert_called_once()

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey"},
        clear=False,
    )
    def test_clear_forwarded_payloads(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder(capture_payloads=True)
        with patch.object(fwd, "_post"):
            fwd.forward(_make_event("tool_call", tool_name="x", success=True))
            assert len(fwd.get_forwarded_payloads()) == 1
            fwd.clear_forwarded_payloads()
            assert fwd.get_forwarded_payloads() == []

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey"},
        clear=False,
    )
    def test_live_queue_is_non_blocking_and_memory_bounded(self, monkeypatch):
        monkeypatch.setattr(
            "wandb_mcp_server.analytics_datadog.MCP_ANALYTICS_QUEUE_CAPACITY",
            2,
        )
        monkeypatch.setattr(
            "wandb_mcp_server.analytics_datadog.MCP_ANALYTICS_TEST_BUFFER_CAPACITY",
            2,
        )
        fwd = DatadogForwarder(capture_payloads=True)
        started = threading.Event()
        release = threading.Event()

        def blocked_post(_entry):
            started.set()
            release.wait(timeout=2)

        monkeypatch.setattr(fwd, "_post", blocked_post)
        event = _make_event("tool_call", tool_name="query_wandb_tool", success=True)
        fwd.forward(event)
        assert started.wait(timeout=1)
        fwd.forward(event)
        before = time.monotonic()
        fwd.forward(event)

        assert time.monotonic() - before < 0.1
        assert fwd._executor.outstanding_count <= 2
        assert fwd.dropped_count == 1
        assert len(fwd.get_forwarded_payloads()) == 2
        release.set()
        fwd._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# DatadogForwarder._post -- HTTP behavior
# ---------------------------------------------------------------------------


class TestDatadogPost:
    """Verify HTTP POST behavior with mocked requests."""

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey123", "DD_SITE": "us5.datadoghq.com"},
        clear=False,
    )
    def test_post_sends_to_correct_url(self):
        reset_datadog_forwarder()
        fwd = DatadogForwarder()
        assert fwd._intake_url == "https://http-intake.logs.us5.datadoghq.com/api/v2/logs"

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey123"},
        clear=False,
    )
    @patch("wandb_mcp_server.analytics_datadog._build_retry_session")
    def test_post_uses_dd_api_key_header(self, mock_build_session):
        reset_datadog_forwarder()
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 202
        mock_session.post.return_value = mock_resp
        mock_build_session.return_value = mock_session

        fwd = DatadogForwarder()
        entry = {"message": "test", "status": "info"}
        fwd._post(entry)

        call_args = mock_session.post.call_args
        assert call_args.kwargs["headers"]["DD-API-KEY"] == "testkey123"
        assert call_args.kwargs["json"] == [entry]

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey123"},
        clear=False,
    )
    @patch("wandb_mcp_server.analytics_datadog._build_retry_session")
    def test_post_warns_on_non_success_status(self, mock_build_session):
        reset_datadog_forwarder()
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.text = "Forbidden"
        mock_session.post.return_value = mock_resp
        mock_build_session.return_value = mock_session

        fwd = DatadogForwarder()
        with patch("wandb_mcp_server.analytics_datadog.logger") as mock_logger:
            fwd._post({"message": "test"})
            mock_logger.warning.assert_called_once()

    @patch.dict(
        "os.environ",
        {"MCP_DATADOG_FORWARD": "true", "DD_API_KEY": "testkey123"},
        clear=False,
    )
    @patch("wandb_mcp_server.analytics_datadog._build_retry_session")
    def test_post_handles_network_error(self, mock_build_session):
        reset_datadog_forwarder()
        mock_session = MagicMock()
        mock_session.post.side_effect = ConnectionError("network down")
        mock_build_session.return_value = mock_session

        fwd = DatadogForwarder()
        with patch("wandb_mcp_server.analytics_datadog.logger") as mock_logger:
            fwd._post({"message": "test"})
            mock_logger.warning.assert_called_once()


# ---------------------------------------------------------------------------
# Singleton lifecycle
# ---------------------------------------------------------------------------


class TestSingleton:
    """get_datadog_forwarder / reset_datadog_forwarder."""

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "false"}, clear=False)
    def test_singleton_returns_same_instance(self):
        reset_datadog_forwarder()
        a = get_datadog_forwarder()
        b = get_datadog_forwarder()
        assert a is b

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "false"}, clear=False)
    def test_reset_creates_new_instance(self):
        reset_datadog_forwarder()
        a = get_datadog_forwarder()
        reset_datadog_forwarder()
        b = get_datadog_forwarder()
        assert a is not b

    @patch.dict("os.environ", {"MCP_DATADOG_FORWARD": "false"}, clear=False)
    def test_concurrent_initialization_returns_one_instance(self):
        reset_datadog_forwarder()
        barrier = threading.Barrier(8)
        results = []

        def resolve() -> None:
            barrier.wait()
            results.append(get_datadog_forwarder())

        threads = [threading.Thread(target=resolve) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=1)

        assert len(results) == 8
        assert len({id(result) for result in results}) == 1


# ---------------------------------------------------------------------------
# E2E: AnalyticsTracker -> DatadogForwarder
# ---------------------------------------------------------------------------


class TestE2ETrackerToDatadog:
    """End-to-end: tracker._emit() feeds the DatadogForwarder."""

    @patch.dict(
        "os.environ",
        {
            "MCP_ANALYTICS_DISABLED": "false",
            "MCP_DATADOG_FORWARD": "true",
            "DD_API_KEY": "testkey",
            "DD_ENV": "test",
            "DD_SERVICE": "test-mcp",
            "DD_VERSION": "1.0.0",
        },
        clear=False,
    )
    def test_tool_call_reaches_datadog(self):
        reset_datadog_forwarder()
        reset_analytics_tracker()
        fwd = get_datadog_forwarder(capture_payloads=True)
        with patch.object(fwd, "_post"):
            tracker = AnalyticsTracker(enabled=True)
            tracker.track_tool_call(
                tool_name="query_traces",
                session_id="sess_1",
                viewer_info="alice",
                params={"entity": "team", "max_items": 50},
                success=True,
                duration_ms=150.5,
            )
            payloads = fwd.get_forwarded_payloads()
            assert len(payloads) == 1
            entry = payloads[0]
            assert entry["status"] == "info"
            assert entry["attributes"]["tool"]["name"] == "query_traces"
            assert entry["attributes"]["duration"] == 150_500_000
            assert entry["attributes"]["usage_dimensions"] == {"max_items_bucket": "26-50"}

    @patch.dict(
        "os.environ",
        {
            "MCP_ANALYTICS_DISABLED": "false",
            "MCP_DATADOG_FORWARD": "true",
            "DD_API_KEY": "testkey",
        },
        clear=False,
    )
    def test_failed_tool_call_reaches_datadog_as_error(self):
        reset_datadog_forwarder()
        reset_analytics_tracker()
        fwd = get_datadog_forwarder(capture_payloads=True)
        with patch.object(fwd, "_post"):
            tracker = AnalyticsTracker(enabled=True)
            tracker.track_tool_call(
                tool_name="create_report",
                session_id="sess_2",
                viewer_info="bob",
                success=False,
                error="CommError: 404 Not Found",
                duration_ms=1823,
            )
            payloads = fwd.get_forwarded_payloads()
            assert len(payloads) == 1
            entry = payloads[0]
            assert entry["status"] == "error"
            assert entry["attributes"]["error"]["kind"] == "CommError"
            assert entry["attributes"]["success"] is False
            assert "success" not in entry["attributes"]["tool"]

    @patch.dict(
        "os.environ",
        {
            "MCP_ANALYTICS_DISABLED": "false",
            "MCP_DATADOG_FORWARD": "true",
            "DD_API_KEY": "testkey",
        },
        clear=False,
    )
    def test_request_500_reaches_datadog_as_error(self):
        reset_datadog_forwarder()
        reset_analytics_tracker()
        fwd = get_datadog_forwarder(capture_payloads=True)
        with patch.object(fwd, "_post"):
            tracker = AnalyticsTracker(enabled=True)
            tracker.track_request(
                request_id="req_1",
                session_id="sess_3",
                method="POST",
                path="/mcp",
                status_code=500,
                duration_ms=5000,
                user_id="carol",
            )
            payloads = fwd.get_forwarded_payloads()
            assert len(payloads) == 1
            entry = payloads[0]
            assert entry["status"] == "error"
            assert entry["attributes"]["http"]["status_code"] == 500
            assert entry["attributes"]["usr"]["id"] == "carol"


@pytest.mark.parametrize("version", [None, "", "latest", "0", "1"])
def test_cloud_run_resolves_only_a_configured_pinned_secret(monkeypatch, version):
    from unittest.mock import Mock
    from wandb_mcp_server import analytics_datadog, secrets_resolver

    monkeypatch.setenv("K_SERVICE", "fixture")
    monkeypatch.delenv("DD_API_KEY", raising=False)
    monkeypatch.setenv("MCP_DATADOG_SECRET_ID", "fixture-key")
    monkeypatch.delenv("MCP_DATADOG_SECRET_VERSION", raising=False)
    if version is not None:
        monkeypatch.setenv("MCP_DATADOG_SECRET_VERSION", version)
    resolver = Mock()
    resolver.fetch_secret.return_value = b"fixture"
    monkeypatch.setattr(secrets_resolver, "get_secrets_resolver_from_env", lambda: resolver)
    if version == "1":
        assert analytics_datadog._resolve_dd_api_key() == "fixture"
        resolver.fetch_secret.assert_called_once_with("fixture-key", version="1")
    else:
        assert analytics_datadog._resolve_dd_api_key() == ""
        resolver.fetch_secret.assert_not_called()
