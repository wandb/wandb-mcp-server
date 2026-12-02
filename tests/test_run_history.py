"""Tests for the get_run_history_tool."""

import asyncio
import json
import random
import weakref
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import wandb
from mcp.server.fastmcp import FastMCP
from wandb.apis.public.history import HistoryScan
from wandb.proto import wandb_api_pb2 as pb

import wandb_mcp_server.mcp_tools.run_history as run_history_module
from wandb_mcp_server.mcp_tools.run_history import (
    GET_RUN_HISTORY_TOOL_DESCRIPTION,
    MAX_HISTORY_ROWS,
    get_run_history,
)
from wandb_mcp_server.server import register_tools
from wandb_mcp_server.wandb_graphql import GraphQLResponseTooLarge
from wandb_mcp_server.wandb_selective_reads import SelectiveReadUnavailable


_REAL_BOUNDED_HISTORY_RESOLVER = run_history_module._resolve_bounded_history_run


@pytest.fixture(autouse=True)
def _isolate_history_logic_from_run_resolution(monkeypatch):
    """Keep legacy unit fakes focused on history logic.

    A dedicated real-transport regression below restores and exercises the
    production bounded resolver.  The rest of this long-standing suite uses
    simple MagicMock Run objects and should not need to emulate W&B protobuf
    transport setup merely to test sampling and response semantics.
    """

    def resolve(api, *, entity_name, project_name, run_id):
        run = api.run(f"{entity_name}/{project_name}/{run_id}")
        return run, run.lastHistoryStep

    monkeypatch.setattr(run_history_module, "_resolve_bounded_history_run", resolve)


class _SampledHistoryServiceApi:
    """Fake the W&B ServiceApi while keeping sampledHistory's real envelope."""

    def __init__(self, series):
        self.series = series
        self.calls = []
        self.offset = 0

    def execute_graphql(self, query, variables=None):
        variables = dict(variables or {})
        self.calls.append((query, variables))
        batch_size = len(variables.get("specs") or [])
        payload = self.series[self.offset : self.offset + batch_size]
        self.offset += batch_size
        return {"project": {"run": {"sampledHistory": payload}}}


class _Core082SampledHistoryServiceApi:
    """Model Core 0.82's all-keys predicate within each sampledHistory spec."""

    def __init__(self, raw_rows):
        self.raw_rows = raw_rows
        self.calls = []

    def execute_graphql(self, query, variables=None):
        variables = dict(variables or {})
        self.calls.append((query, variables))
        payload = []
        for encoded_spec in variables.get("specs") or []:
            spec = json.loads(encoded_spec)
            keys = spec["keys"]
            samples = spec["samples"]
            source_segments = self.raw_rows if self.raw_rows and isinstance(self.raw_rows[0], list) else [self.raw_rows]
            concatenated = []
            for segment in source_segments:
                rows = [
                    {key: row[key] for key in keys}
                    for row in segment
                    if all(key in row for key in keys)
                    and (spec.get("minStep") is None or row.get("_step", -1) >= spec["minStep"])
                    and (spec.get("maxStep") is None or row.get("_step", -1) <= spec["maxStep"])
                ]
                # Core 0.82 samples fork/export segments independently and
                # concatenates them, so a valid response can exceed samples.
                if len(rows) > samples:
                    # Mirror Core 0.82's ordered, deterministic reservoir
                    # shape. The production seed is derived from the run key;
                    # this fake uses a fixed seed because only the semantics,
                    # not exact production positions, are under test.
                    rng = random.Random(0)
                    sampled = []
                    for index, row in enumerate(rows):
                        remaining_samples = samples - len(sampled)
                        remaining_rows = len(rows) - index
                        if rng.random() < remaining_samples / remaining_rows:
                            sampled.append(row)
                            if len(sampled) == samples:
                                break
                    rows = sampled
                concatenated.extend(rows)
            payload.append(concatenated)
        return {"project": {"run": {"sampledHistory": payload}}}


def _api_with_run_and_sampled_series(run, series):
    service_api = _SampledHistoryServiceApi(series)
    api = MagicMock()
    api.run.return_value = run
    api._service_api = service_api
    return api, service_api


def _api_with_run_and_core082_rows(run, rows):
    service_api = _Core082SampledHistoryServiceApi(rows)
    api = MagicMock()
    api.run.return_value = run
    api._service_api = service_api
    return api, service_api


class _HistoryScanService:
    """Fake the service transport below W&B 0.28's real HistoryScan."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = []
        self.init_calls = []
        self.cleanup_calls = 0

    def send_api_request(self, request, timeout=None):
        self.timeout = timeout
        history_request = request.read_run_history_request
        kind = history_request.WhichOneof("request")
        if kind == "scan_run_history_init":
            init = history_request.scan_run_history_init
            self.init_calls.append(
                {
                    "entity": init.entity,
                    "project": init.project,
                    "run_id": init.run_id,
                    "keys": list(init.keys),
                }
            )
            return pb.ApiResponse(
                read_run_history_response=pb.ReadRunHistoryResponse(
                    scan_run_history_init=pb.ScanRunHistoryInitResponse(request_id=7)
                )
            )
        if kind == "scan_run_history_cleanup":
            self.cleanup_calls += 1
            return pb.ApiResponse(
                read_run_history_response=pb.ReadRunHistoryResponse(
                    scan_run_history_cleanup=pb.ScanRunHistoryCleanupResponse()
                )
            )

        page = history_request.scan_run_history
        self.calls.append((page.min_step, page.max_step))
        history_rows = []
        for row in self.rows:
            if not (page.min_step <= row.get("_step", -1) < page.max_step):
                continue
            history_rows.append(
                pb.HistoryRow(
                    history_items=[
                        pb.ParquetHistoryItem(key=key, value_json=json.dumps(value)) for key, value in row.items()
                    ]
                )
            )
        return pb.ApiResponse(
            read_run_history_response=pb.ReadRunHistoryResponse(
                run_history=pb.RunHistoryResponse(history_rows=history_rows)
            )
        )

    def finalize(self, owner, request):
        """Mirror the lifecycle hook added to W&B's public ServiceApi."""
        weakref.finalize(owner, self.send_api_request, request)


class _HistorySnapshotAndScanService(_HistoryScanService):
    """Exercise the fixed snapshot and real W&B HistoryScan over protobuf."""

    def __init__(self, rows):
        super().__init__(rows)
        self.graphql_calls = []

    def send_api_request(self, request, timeout=None):
        if request.WhichOneof("request") == "graphql_request":
            graphql = request.graphql_request
            self.graphql_calls.append(
                {
                    "query": graphql.query,
                    "variables": json.loads(graphql.variables_json),
                    "timeout": timeout,
                }
            )
            payload = {
                "project": {
                    "run": {
                        "name": "run1",
                        "displayName": "bounded-run",
                        "state": "running",
                        "historyLineCount": len(self.rows),
                        "historyTail": json.dumps([json.dumps({"_step": 2, "_runtime": 1})]),
                    }
                }
            }
            return pb.ApiResponse(graphql_response=pb.GraphQLResponse(data_json=json.dumps(payload)))
        return super().send_api_request(request, timeout=timeout)


def _wandb_history_scan(rows, *, min_step, max_step, keys, page_size):
    """Construct the actual public paginator over a fake protobuf transport."""
    transport = _HistoryScanService(rows)
    run = SimpleNamespace(entity="e", project="p", id="run1")
    scan = HistoryScan(
        run,
        service_api=transport,
        min_step=min_step,
        max_step=max_step,
        keys=keys,
        page_size=page_size,
        use_cache=False,
    )
    return scan, transport


class _GuardedLargeSequence(Sequence):
    """Sequence that fails if a sanitizer tries to materialize every item."""

    def __init__(self):
        self.accesses = 0

    def __len__(self):
        return 1_000_000

    def __getitem__(self, index):
        if index >= 101:
            raise AssertionError("history sanitizer read past its bounded prefix")
        self.accesses += 1
        return index


class TestRunHistoryDescription:
    def test_has_when_to_use(self):
        assert "<when_to_use>" in GET_RUN_HISTORY_TOOL_DESCRIPTION
        assert "</when_to_use>" in GET_RUN_HISTORY_TOOL_DESCRIPTION

    def test_mentions_training_curves(self):
        desc_lower = GET_RUN_HISTORY_TOOL_DESCRIPTION.lower()
        assert "training curves" in desc_lower or "metric trends" in desc_lower

    def test_public_schema_exposes_custom_axis_and_stream_controls(self):
        mcp = FastMCP("history-schema")
        register_tools(mcp)
        tools = {tool.name: tool for tool in asyncio.run(mcp.list_tools())}

        properties = tools["get_run_history_tool"].inputSchema["properties"]

        assert {"x_axis", "target_x", "tolerance", "stream"} <= properties.keys()
        assert properties["stream"]["enum"] == ["default", "system"]
        compare_properties = tools["compare_runs_tool"].inputSchema["properties"]
        diagnose_properties = tools["diagnose_run_tool"].inputSchema["properties"]
        assert {"config_keys", "summary_keys", "x_axis"} <= compare_properties.keys()
        assert {"config_keys", "summary_keys", "x_axis", "samples"} <= diagnose_properties.keys()


class TestGetRunHistory:
    @patch("wandb_mcp_server.mcp_tools.run_history.fetch_sampled_history_series")
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_oversized_multi_key_source_returns_stable_bounded_error(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        mock_fetch_series,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        mock_run = MagicMock(name="active-run")
        mock_run.name = "active-run"
        mock_run.lastHistoryStep = 10
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors
        mock_fetch_series.side_effect = GraphQLResponseTooLarge("bounded")

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "eval/loss"]))

        assert result == {
            "error": "response_too_large",
            "message": "The bounded W&B history response was too large; request fewer keys or samples.",
            "run_id": "run1",
            "retry_arguments": {
                "entity_name": "e",
                "project_name": "p",
                "run_id": "run1",
                "keys": ["loss"],
                "samples": 16,
                "stream": "default",
            },
            "retryable": False,
        }

    @pytest.mark.parametrize(
        "arguments",
        [
            {"entity_name": "e" * 1_025},
            {"project_name": "p" * 1_025},
            {"run_id": "r" * 1_025},
            {"x_axis": "x" * 1_025},
            {"keys": ["k" * 1_025]},
        ],
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_oversized_identifiers_fail_before_api(self, mock_api_mgr, arguments):
        request = {
            "entity_name": "e",
            "project_name": "p",
            "run_id": "run1",
            "keys": ["loss"],
        }
        request.update(arguments)

        with pytest.raises(ValueError, match="1024-byte limit"):
            get_run_history(**request)

        mock_api_mgr.get_api_key.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_total_identifier_budget_fails_before_api(self, mock_api_mgr):
        keys = [f"{index}-" + "k" * 998 for index in range(66)]

        with pytest.raises(ValueError, match="65536-byte total limit"):
            get_run_history("e", "p", "run1", keys=keys)

        mock_api_mgr.get_api_key.assert_not_called()

    @pytest.mark.parametrize(
        ("bounds", "message"),
        [
            ({"min_step": True}, "min_step must be an integer"),
            ({"max_step": 1.5}, "max_step must be an integer"),
            ({"min_step": -1}, "min_step must be non-negative"),
            ({"max_step": (1 << 63) - 1}, "max_step must be at most"),
        ],
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_invalid_step_bounds_fail_before_api(self, mock_api_mgr, bounds, message):
        with pytest.raises(ValueError, match=message):
            get_run_history("e", "p", "run1", keys=["loss"], **bounds)

        mock_api_mgr.get_api_key.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_basic_history(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "my-run"
        mock_run.lastHistoryStep = 1000
        mock_api, service_api = _api_with_run_and_sampled_series(
            mock_run,
            [
                [
                    {"_step": 0, "loss": 2.5},
                    {"_step": 100, "loss": 1.0},
                    {"_step": 200, "loss": 0.5},
                ],
                [
                    {"_step": 0, "accuracy": 0.1},
                    {"_step": 100, "accuracy": 0.5},
                    {"_step": 200, "accuracy": 0.8},
                ],
            ],
        )
        mock_api_mgr.get_api.return_value = mock_api
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("entity", "project", "abc12345", keys=["loss", "accuracy"]))

        assert result["run_id"] == "abc12345"
        assert result["run_name"] == "my-run"
        assert result["sampled_points"] == 3
        assert len(result["rows"]) == 3
        assert "loss" in result["keys_returned"]
        assert "accuracy" in result["keys_returned"]
        mock_api_mgr.get_api.assert_called_once_with("fake_key_12345678901234567890")
        mock_wandb_mod.Api.assert_not_called()
        mock_run.history.assert_not_called()
        assert len(service_api.calls) == 1

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_production_resolver_never_hydrates_wide_run_fields(self, mock_api_mgr, monkeypatch):
        monkeypatch.setattr(
            run_history_module,
            "_resolve_bounded_history_run",
            _REAL_BOUNDED_HISTORY_RESOLVER,
        )
        service = _HistorySnapshotAndScanService(
            [
                {"_step": 0, "loss": 2.0},
                {"_step": 1, "loss": 1.0},
                {"_step": 2, "loss": 0.5},
            ]
        )
        api = MagicMock()
        api._service_api = service
        api.api_key = "fake_key_12345678901234567890"
        mock_api_mgr.get_api_key.return_value = api.api_key
        mock_api_mgr.get_api.return_value = api

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss"],
                min_step=0,
                max_step=2,
                samples=3,
            )
        )

        assert [row["loss"] for row in result["rows"]] == [2.0, 1.0, 0.5]
        api.run.assert_not_called()
        api.runs.assert_not_called()
        assert len(service.graphql_calls) == 1
        snapshot_query = service.graphql_calls[0]["query"]
        assert "historyTail" in snapshot_query
        for forbidden in ("historyKeys", "summaryMetrics", "systemMetrics", "config"):
            assert forbidden not in snapshot_query
        assert service.init_calls == [{"entity": "e", "project": "p", "run_id": "run1", "keys": ["_step", "loss"]}]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_production_scan_rejects_oversized_scalar_before_sdk_json_decode(self, mock_api_mgr, monkeypatch):
        monkeypatch.setattr(
            run_history_module,
            "_resolve_bounded_history_run",
            _REAL_BOUNDED_HISTORY_RESOLVER,
        )
        service = _HistorySnapshotAndScanService([{"_step": 0, "loss": "x" * 70_000}])
        api = MagicMock()
        api._service_api = service
        api.api_key = "fake_key_12345678901234567890"
        mock_api_mgr.get_api_key.return_value = api.api_key
        mock_api_mgr.get_api.return_value = api

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss"],
                min_step=0,
                max_step=0,
                samples=1,
            )
        )

        assert result["error"] == "response_too_large"
        assert result["retryable"] is False

    @pytest.mark.parametrize(
        ("limit_name", "limit_value", "message"),
        [
            ("_MAX_HISTORY_SCAN_PAGE_ITEMS", 1, "item safety limit"),
            ("_MAX_HISTORY_SCAN_PAGE_KEY_BYTES", 1, "key safety limit"),
        ],
    )
    def test_scan_transport_bounds_item_and_key_expansion(self, monkeypatch, limit_name, limit_value, message):
        response = pb.ApiResponse(
            read_run_history_response=pb.ReadRunHistoryResponse(
                run_history=pb.RunHistoryResponse(
                    history_rows=[
                        pb.HistoryRow(
                            history_items=[
                                pb.ParquetHistoryItem(key="loss", value_json="1"),
                                pb.ParquetHistoryItem(key="accuracy", value_json="2"),
                            ]
                        )
                    ]
                )
            )
        )
        service = MagicMock()
        service.send_api_request.return_value = response
        monkeypatch.setattr(run_history_module, limit_name, limit_value)

        with pytest.raises(GraphQLResponseTooLarge, match=message):
            run_history_module._BoundedHistoryTransport(service).send_api_request(MagicMock())

        assert (
            service.send_api_request.call_args.kwargs["timeout"] == run_history_module.MCP_WANDB_REQUEST_TIMEOUT_SECONDS
        )

    def test_typed_scan_clamps_one_sided_ranges_and_marks_truncation(self, monkeypatch):
        monkeypatch.setattr(run_history_module, "MCP_MAX_HISTORY_RANGE_STEPS", 10)
        service = _HistoryScanService([{"_step": 100, "loss": 1.0}, {"_step": 109, "loss": 0.5}])
        sdk_run = SimpleNamespace(entity="e", project="p", id="run1", _service_api=service)
        bounded = run_history_module._BoundedHistoryRun(sdk_run, last_step=1_000_000)

        scan = bounded.scan_history(keys=["_step", "loss"], min_step=100, use_cache=False)
        rows = list(scan)

        assert [row["_step"] for row in rows] == [100, 109]
        assert scan._mcp_step_window_truncated is True
        assert service.calls == [(100, 110)]
        assert service.timeout == run_history_module.MCP_WANDB_REQUEST_TIMEOUT_SECONDS

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_filters_internal_keys(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 10
        mock_run.history.return_value = [
            {"_step": 0, "_wandb": {"internal": True}, "loss": 1.0},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss"]))
        row = result["rows"][0]
        assert "_step" in row
        assert "_wandb" not in row
        assert "loss" in row

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    @pytest.mark.parametrize("non_finite", [float("nan"), "NaN", "Infinity", "-Infinity"])
    def test_filters_nan_values(self, mock_wandb_mod, mock_api_mgr, non_finite):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 10
        mock_run.history.return_value = [
            {"_step": 0, "loss": non_finite, "accuracy": 0.5},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss"]))
        row = result["rows"][0]
        assert "loss" not in row
        assert "accuracy" in row
        assert result["non_finite_counts"] == {"loss": 1}

    @pytest.mark.parametrize("non_finite", ["NaN", "Infinity", "-Infinity"])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_range_scan_drops_core_non_finite_tokens_but_counts_them(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        non_finite,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        mock_run = MagicMock(name="run")
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 1
        mock_run.scan_history.return_value = iter([{"_step": 0, "loss": non_finite}])
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss"], min_step=0, max_step=0))

        assert result["rows"] == []
        assert result["matching_rows"] == 0
        assert result["key_row_counts"]["loss"]["observed"] == 0
        assert result["non_finite_counts"] == {"loss": 1}

    @pytest.mark.parametrize("non_finite", ["NaN", "Infinity", "-Infinity"])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_range_fallback_drops_core_non_finite_tokens_but_counts_them(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        non_finite,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        mock_run = MagicMock(name="run")
        mock_run.name = "r1"
        mock_run.lastHistoryStep = -1
        mock_run.scan_history.return_value = iter(())
        mock_run.history.return_value = [{"_step": 0, "loss": non_finite}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss"], min_step=0, max_step=0))

        assert result["rows"] == []
        assert result["matching_rows"] == 0
        assert result["key_row_counts"]["loss"]["observed"] == 0
        assert result["non_finite_counts"] == {"loss": 1}

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_clamps_samples(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 10
        mock_run.history.return_value = []
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        get_run_history("e", "p", "run1", samples=99999)
        call_kwargs = mock_run.history.call_args[1]
        assert call_kwargs["samples"] <= MAX_HISTORY_ROWS

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_missing_run_raises(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(side_effect=wandb.errors.CommError("Not found")))
        mock_wandb_mod.errors = wandb.errors

        with pytest.raises(ValueError, match="Run not found"):
            get_run_history("e", "p", "nonexistent")

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_snapshot_step_failure_is_stable_and_does_not_read_history(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        type(run).lastHistoryStep = property(lambda _run: (_ for _ in ()).throw(TimeoutError("snapshot timed out")))
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        with pytest.raises(ValueError, match="Failed to access"):
            get_run_history("e", "p", "run1", keys=["loss"])

        run.load.assert_not_called()
        run.history.assert_not_called()
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_snapshot_step_overload_preserves_retry_after(self, mock_wandb_mod, mock_api_mgr):
        from wandb_mcp_server.api_client import WandBServerBusy

        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        error = RuntimeError("W&B capacity exhausted")
        error.response = SimpleNamespace(
            status_code=429,
            headers={"Retry-After": "3"},
            reason="capacity exhausted",
            text="capacity exhausted",
        )
        type(run).lastHistoryStep = property(lambda _run: (_ for _ in ()).throw(error))
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        with pytest.raises(WandBServerBusy) as caught:
            get_run_history("e", "p", "run1", keys=["loss"])

        assert caught.value.retry_after_ms == 3_000
        run.load.assert_not_called()
        run.history.assert_not_called()
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_no_api_key_raises(self, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = None

        with pytest.raises(ValueError, match="API key"):
            get_run_history("e", "p", "run1")

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_step_range_uses_scan_history(self, mock_wandb_mod, mock_api_mgr):
        """min_step/max_step must use scan_history, not history (which doesn't support them)."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 1000
        mock_run.scan_history.return_value = [
            {"_step": 50, "loss": 1.5},
            {"_step": 100, "loss": 1.0},
            {"_step": 150, "loss": 0.7},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=50, max_step=200))

        mock_run.scan_history.assert_called_once()
        call_kwargs = mock_run.scan_history.call_args[1]
        assert call_kwargs["min_step"] == 50
        assert call_kwargs["max_step"] == 201
        mock_run.history.assert_not_called()
        assert result["sampled_points"] == 3

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_no_step_range_uses_history(self, mock_wandb_mod, mock_api_mgr):
        """Without min_step/max_step, should use history() for sampled data."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 100
        mock_run.history.return_value = [{"_step": 0, "loss": 1.0}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        get_run_history("e", "p", "run1", samples=100)

        mock_run.history.assert_called_once()
        mock_run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_scan_history_samples_large_result(self, mock_wandb_mod, mock_api_mgr):
        """scan_history results should be client-side sampled to match the samples parameter."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 10000
        mock_run.scan_history.return_value = [{"_step": i, "loss": float(i)} for i in range(5000)]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=0, samples=500))

        assert result["sampled_points"] <= 500

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_step_range_samples_across_full_window(self, mock_wandb_mod, mock_api_mgr):
        """Step-range sampling should cover the full requested range, not just a prefix."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 99
        rows = [{"_step": i, "loss": float(i)} for i in range(100)]
        mock_run.scan_history.return_value = rows
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=0, max_step=99, samples=5))
        steps = [row["_step"] for row in result["rows"]]

        assert len(steps) == 5
        assert steps == sorted(steps)
        assert min(steps) >= 0
        assert max(steps) <= 99
        assert len(set(steps)) == 5

    # -- Additional edge-case tests ------------------------------------------

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_reservoir_sampling_covers_full_range(self, mock_wandb_mod, mock_api_mgr):
        """Reservoir sampling should draw from the entire scan window, not
        just the first N rows. Over multiple runs, the max step in the sample
        should reach into the tail of the data."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        total_rows = 10_000
        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = total_rows - 1
        mock_run.scan_history.return_value = [{"_step": i, "loss": float(i)} for i in range(total_rows)]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        max_steps_seen = []
        for _ in range(10):
            result = json.loads(get_run_history("e", "p", "run1", min_step=0, samples=100))
            steps = [row["_step"] for row in result["rows"]]
            max_steps_seen.append(max(steps))

        mean_max = sum(max_steps_seen) / len(max_steps_seen)
        assert mean_max > total_rows * 0.8, (
            f"Reservoir sampling mean max step {mean_max:.0f} is too low — "
            f"expected > {total_rows * 0.8:.0f} for {total_rows} total rows"
        )

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_scan_history_only_min_step(self, mock_wandb_mod, mock_api_mgr):
        """Setting only min_step (no max_step) should use scan_history."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 500
        mock_run.scan_history.return_value = [{"_step": 100, "loss": 1.0}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        get_run_history("e", "p", "run1", min_step=100)

        mock_run.scan_history.assert_called_once()
        call_kwargs = mock_run.scan_history.call_args[1]
        assert call_kwargs["min_step"] == 100
        assert "max_step" not in call_kwargs
        mock_run.history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_scan_history_only_max_step(self, mock_wandb_mod, mock_api_mgr):
        """Setting only max_step (no min_step) should use scan_history."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 500
        mock_run.scan_history.return_value = [{"_step": 50, "loss": 1.0}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        get_run_history("e", "p", "run1", max_step=200)

        mock_run.scan_history.assert_called_once()
        call_kwargs = mock_run.scan_history.call_args[1]
        assert call_kwargs["max_step"] == 201
        assert "min_step" not in call_kwargs

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_sparse_metrics_both_keys_returned(self, mock_wandb_mod, mock_api_mgr):
        """Rows with disjoint metric sets should still report all keys."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 3
        mock_run.history.return_value = [
            {"_step": 0, "loss": 1.0},
            {"_step": 1, "accuracy": 0.5},
            {"_step": 2, "loss": 0.5},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1"))
        assert "loss" in result["keys_returned"]
        assert "accuracy" in result["keys_returned"]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_response_shape(self, mock_wandb_mod, mock_api_mgr):
        """Response must always contain the documented top-level keys."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "r1"
        mock_run.lastHistoryStep = 10
        mock_run.history.return_value = [{"_step": 0, "loss": 1.0}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1"))
        for key in ("rows", "run_id", "run_name", "total_steps", "sampled_points", "keys_returned"):
            assert key in result, f"Missing required key: {key}"

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_empty_history(self, mock_wandb_mod, mock_api_mgr):
        """Run with no history rows should return gracefully."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "empty-run"
        mock_run.lastHistoryStep = 0
        mock_run.history.return_value = []
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1"))
        assert result["rows"] == []
        assert result["sampled_points"] == 0
        assert result["keys_returned"] == []


class TestCrossCadenceHistory:
    """Regression coverage for metrics logged in separate wandb.log calls (#136)."""

    @staticmethod
    def _configure(mock_wandb_mod, mock_api_mgr, series, *, last_step=1000):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "cross-cadence"
        run.lastHistoryStep = last_step
        api, service_api = _api_with_run_and_sampled_series(run, series)
        mock_api_mgr.get_api.return_value = api
        mock_wandb_mod.errors = wandb.errors
        return run, service_api

    @staticmethod
    def _fail_second_batch(service_api, error):
        def execute(_query, variables=None):
            if service_api.execute_graphql.call_count == 1:
                return {"project": {"run": {"sampledHistory": [[] for _ in (variables or {}).get("specs", [])]}}}
            raise error

        service_api.execute_graphql = MagicMock(side_effect=execute)

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_different_cadences_are_outer_joined(self, mock_wandb_mod, mock_api_mgr):
        run, service_api = self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [{"_step": 0, "loss": 1.0}, {"_step": 2, "loss": 0.5}],
                [{"_step": 1, "eval/loss": 0.9}, {"_step": 3, "eval/loss": 0.4}],
            ],
            last_step=3,
        )

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "eval/loss"], samples=500))

        assert result["rows"] == [
            {"_step": 0, "loss": 1.0},
            {"_step": 1, "eval/loss": 0.9},
            {"_step": 2, "loss": 0.5},
            {"_step": 3, "eval/loss": 0.4},
        ]
        assert result["requested_keys"] == ["loss", "eval/loss"]
        assert result["join"] == "outer"
        assert result["matching_rows"] == 4
        assert result["key_row_counts"] == {
            "loss": {"observed": 2, "returned": 2},
            "eval/loss": {"observed": 2, "returned": 2},
        }
        assert result["unobserved_keys"] == []
        assert "missing_keys" not in result
        assert result["matching_rows_exact"] is False
        assert result["keys_omitted_by_limits"] == []
        assert result["key_counts_exact"] is False
        mock_api_mgr.get_api.return_value.run.assert_called_once_with("e/p/run1")
        run.history.assert_not_called()
        assert len(service_api.calls) == 1

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_same_and_partially_overlapping_cadences_align_by_step(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [
                    {"_step": 0, "loss": 1.0},
                    {"_step": 1, "loss": 0.8},
                    {"_step": 2, "loss": 0.6},
                ],
                [
                    {"_step": 1, "accuracy": 0.5},
                    {"_step": 2, "accuracy": 0.7},
                    {"_step": 3, "accuracy": 0.9},
                ],
            ],
            last_step=3,
        )

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "accuracy"], samples=10))

        assert result["rows"] == [
            {"_step": 0, "loss": 1.0},
            {"_step": 1, "loss": 0.8, "accuracy": 0.5},
            {"_step": 2, "loss": 0.6, "accuracy": 0.7},
            {"_step": 3, "accuracy": 0.9},
        ]
        assert result["matching_rows"] == 4

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_duplicate_axis_values_preserve_occurrence_order(self, mock_wandb_mod, mock_api_mgr):
        self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [{"_step": 0, "loss": 1.0}, {"_step": 0, "loss": 0.8}],
                [{"_step": 0, "accuracy": 0.4}, {"_step": 0, "accuracy": 0.6}],
            ],
            last_step=0,
        )

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "accuracy"], samples=10))

        assert result["rows"] == [
            {"_step": 0, "loss": 1.0, "accuracy": 0.4},
            {"_step": 0, "loss": 0.8, "accuracy": 0.6},
        ]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_custom_axis_is_the_fallback_join_key(self, mock_wandb_mod, mock_api_mgr):
        self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [{"epoch": 1, "loss": 1.0}, {"epoch": 2, "loss": 0.5}],
                [{"epoch": 1, "accuracy": 0.4}, {"epoch": 3, "accuracy": 0.8}],
            ],
            last_step=3,
        )

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "accuracy"],
                samples=10,
                x_axis="epoch",
            )
        )

        assert result["rows"] == [
            {"epoch": 1, "loss": 1.0, "accuracy": 0.4},
            {"epoch": 2, "loss": 0.5},
            {"epoch": 3, "accuracy": 0.8},
        ]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_custom_axis_sorts_when_step_is_present_but_unobserved(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [
                    {"_step": None, "epoch": 2, "loss": 0.5},
                    {"_step": None, "epoch": 1, "loss": 1.0},
                ],
                [
                    {"_step": float("nan"), "epoch": 2, "accuracy": 0.8},
                    {"_step": float("nan"), "epoch": 1, "accuracy": 0.4},
                ],
            ],
            last_step=2,
        )

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "accuracy"],
                samples=10,
                x_axis="epoch",
            )
        )

        assert result["rows"] == [
            {"epoch": 1, "loss": 1.0, "accuracy": 0.4},
            {"epoch": 2, "loss": 0.5, "accuracy": 0.8},
        ]
        assert result["coverage"] == {
            "first_x": 1.0,
            "last_x": 2.0,
            "requested_min_step": None,
            "requested_max_step": None,
            "target_x": None,
            "tolerance": None,
        }

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_duplicate_and_missing_keys_have_truthful_metadata(self, mock_wandb_mod, mock_api_mgr):
        _, service_api = self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [[{"_step": 0, "loss": 1.0}], []],
            last_step=0,
        )

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "missing", "loss"], samples=10))

        assert result["requested_keys"] == ["loss", "missing"]
        assert result["rows"] == [{"_step": 0, "loss": 1.0}]
        assert result["unobserved_keys"] == ["missing"]
        assert "missing_keys" not in result
        assert result["key_row_counts"] == {
            "loss": {"observed": 1, "returned": 1},
            "missing": {"observed": 0, "returned": 0},
        }
        assert len(service_api.calls) == 1
        assert len(service_api.calls[0][1]["specs"]) == 2

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_tiny_budget_reports_the_unrepresented_key(self, mock_wandb_mod, mock_api_mgr):
        self._configure(
            mock_wandb_mod,
            mock_api_mgr,
            [
                [{"_step": 0, "loss": 1.0}],
                [{"_step": 1, "accuracy": 0.5}],
            ],
            last_step=1,
        )

        result = json.loads(get_run_history("e", "p", "run1", keys=["loss", "accuracy"], samples=1))

        assert len(result["rows"]) == 1
        assert result["matching_rows"] == 2
        assert len(result["keys_omitted_by_limits"]) == 1
        assert set(result["keys_omitted_by_limits"]) < {"loss", "accuracy"}
        assert result["key_counts_exact"] is False

    @pytest.mark.parametrize("status_code", [429, 503])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_overload_is_mapped_to_retryable_server_busy(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        status_code,
    ):
        from wandb_mcp_server.api_client import WandBServerBusy

        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [[], []])
        error = RuntimeError("W&B capacity exhausted")
        error.response = SimpleNamespace(
            status_code=status_code,
            headers={"Retry-After": "2"},
            reason="capacity exhausted",
            text="capacity exhausted",
        )
        service_api.execute_graphql = MagicMock(side_effect=error)

        with pytest.raises(WandBServerBusy) as caught:
            get_run_history("e", "p", "run1", keys=["loss", "eval/loss"])

        assert caught.value.status_code == status_code
        assert caught.value.retry_after_ms == 2_000
        assert service_api.execute_graphql.call_count == 1
        run.history.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("HTTP 401 unauthorized"),
            TimeoutError("history request timed out"),
        ],
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_authentication_and_timeout_fail_without_fallback(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        error,
    ):
        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [[], []])
        service_api.execute_graphql = MagicMock(side_effect=error)

        with pytest.raises(ValueError, match="Failed to fetch history"):
            get_run_history("e", "p", "run1", keys=["loss", "eval/loss"])

        assert service_api.execute_graphql.call_count == 1
        run.history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_cancellation_propagates_without_fallback(self, mock_wandb_mod, mock_api_mgr):
        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [[], []])
        service_api.execute_graphql = MagicMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            get_run_history("e", "p", "run1", keys=["loss", "eval/loss"])

        assert service_api.execute_graphql.call_count == 1
        run.history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_second_batch_timeout_returns_no_partial_result(self, mock_wandb_mod, mock_api_mgr):
        keys = [f"metric-{index}" for index in range(17)]
        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [])
        self._fail_second_batch(service_api, TimeoutError("second batch timed out"))

        with pytest.raises(ValueError, match="Failed to fetch history"):
            get_run_history("e", "p", "run1", keys=keys)

        assert service_api.execute_graphql.call_count == 2
        run.history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_second_batch_cancellation_returns_no_partial_result(self, mock_wandb_mod, mock_api_mgr):
        keys = [f"metric-{index}" for index in range(17)]
        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [])
        self._fail_second_batch(service_api, asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            get_run_history("e", "p", "run1", keys=keys)

        assert service_api.execute_graphql.call_count == 2
        run.history.assert_not_called()

    @pytest.mark.parametrize("status_code", [429, 503])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_second_batch_overload_returns_no_partial_result(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        status_code,
    ):
        from wandb_mcp_server.api_client import WandBServerBusy

        keys = [f"metric-{index}" for index in range(17)]
        run, service_api = self._configure(mock_wandb_mod, mock_api_mgr, [])
        error = RuntimeError("W&B capacity exhausted")
        error.response = SimpleNamespace(
            status_code=status_code,
            headers={"Retry-After": "2"},
            reason="capacity exhausted",
            text="capacity exhausted",
        )
        self._fail_second_batch(service_api, error)

        with pytest.raises(WandBServerBusy) as caught:
            get_run_history("e", "p", "run1", keys=keys)

        assert caught.value.status_code == status_code
        assert caught.value.retry_after_ms == 2_000
        assert service_api.execute_graphql.call_count == 2
        run.history.assert_not_called()


class TestSparseRangeHistory:
    @staticmethod
    def _configure(mock_wandb_mod, mock_api_mgr, rows, *, last_step):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "sparse-range"
        run.lastHistoryStep = last_step
        api, service = _api_with_run_and_core082_rows(run, rows)
        mock_api_mgr.get_api.return_value = api
        mock_wandb_mod.errors = wandb.errors
        return run, service

    def test_core_082_control_reproduces_combined_key_silent_empty(self):
        service = _Core082SampledHistoryServiceApi(
            [
                {"_step": 0, "loss": 1.0},
                {"_step": 1, "eval/loss": 0.9},
            ]
        )

        payload = service.execute_graphql(
            "query",
            {
                "specs": [
                    json.dumps(
                        {
                            "keys": ["_step", "loss", "eval/loss"],
                            "samples": 10,
                            "minStep": 0,
                            "maxStep": 1,
                        }
                    )
                ]
            },
        )["project"]["run"]["sampledHistory"]

        assert payload == [[]]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_range_filters_step_only_shells_before_sampling(self, mock_wandb_mod, mock_api_mgr):
        rows = [
            *({"_step": step, "loss": float(step)} for step in range(200)),
            *({"_step": step, "eval/loss": float(step)} for step in range(200, 400)),
            *({"_step": step} for step in range(400, 600)),
        ]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=599)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=500,
                min_step=0,
                max_step=599,
            )
        )

        assert result["sampled_points"] == 400
        assert result["matching_rows"] == 400
        assert result["rows_scanned"] == 400
        assert all("loss" in row or "eval/loss" in row for row in result["rows"])
        assert result["key_row_counts"] == {
            "loss": {"observed": 200, "returned": 200},
            "eval/loss": {"observed": 200, "returned": 200},
        }
        assert result["retrieval_method"] == "batched_sampled_history_range"
        assert result["key_counts_exact"] is False
        assert result["matching_rows_exact"] is False
        assert result["unobserved_keys"] == []
        assert "missing_keys" not in result
        assert result["keys_omitted_by_limits"] == []
        run.scan_history.assert_not_called()
        run.load.assert_not_called()
        assert len(service.calls) == 1
        specs = [json.loads(spec) for spec in service.calls[0][1]["specs"]]
        assert specs == [
            {"keys": ["_step", "loss"], "samples": 500, "minStep": 0, "maxStep": 599},
            {"keys": ["_step", "eval/loss"], "samples": 500, "minStep": 0, "maxStep": 599},
        ]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_sparse_series_survives_dense_series_sampling(self, mock_wandb_mod, mock_api_mgr):
        rows = []
        for step in range(1_000):
            row = {"_step": step, "loss": float(step)}
            if step in {250, 750}:
                row["rare/accuracy"] = step / 1_000
            rows.append(row)
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=999)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "rare/accuracy"],
                samples=20,
                min_step=0,
                max_step=999,
            )
        )

        assert result["sampled_points"] == 20
        assert [row["_step"] for row in result["rows"] if "rare/accuracy" in row] == [250, 750]
        assert result["key_row_counts"]["rare/accuracy"] == {"observed": 2, "returned": 2}
        assert result["keys_omitted_by_limits"] == []
        assert result["rows_scanned"] == 22
        assert result["matching_rows_exact"] is False
        run.scan_history.assert_not_called()
        assert len(service.calls) == 1

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_duplicate_internal_steps_make_range_counts_inexact(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        rows = [
            {"_step": 0, "loss": 1.0},
            {"_step": 0, "eval/loss": 0.9},
            {"_step": 1, "loss": 0.8},
        ]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=1)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=1,
            )
        )

        assert result["rows"] == [
            {"_step": 0, "loss": 1.0, "eval/loss": 0.9},
            {"_step": 1, "loss": 0.8},
        ]
        assert result["rows_scanned"] == 3
        assert result["source_truncated"] is False
        assert result["key_counts_exact"] is False
        assert result["matching_rows_exact"] is False
        assert result["truncated"] is False
        assert "missing_keys" not in result
        run.scan_history.assert_not_called()
        assert len(service.calls) == 1

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_gm_shaped_sparse_dense_range_is_bounded_and_keeps_sparse_values(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        sparse_steps = list(range(0, 6_001, 500))
        rows = [
            *({"_step": step, "optimizer_step": step} for step in range(6_001)),
            *({"_step": step, "train/loss": 1.0 / (step + 1)} for step in sparse_steps),
        ]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=6_000)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["optimizer_step", "train/loss"],
                samples=2_000,
                min_step=0,
                max_step=6_000,
            )
        )

        returned_sparse_steps = [row["_step"] for row in result["rows"] if "train/loss" in row]
        assert result["sampled_points"] == 2_000
        assert returned_sparse_steps == sparse_steps
        assert result["rows_scanned"] == 2_013
        assert result["coverage"]["last_x"] <= 6_000
        assert result["unobserved_keys"] == []
        assert all("optimizer_step" in row or "train/loss" in row for row in result["rows"])
        assert all(len(call[1]["specs"]) <= 8 for call in service.calls)
        assert all(json.loads(spec)["maxStep"] == 6_000 for call in service.calls for spec in call[1]["specs"])
        run.scan_history.assert_not_called()

    @pytest.mark.parametrize(
        ("key_count", "expected_requests"),
        [(2, 1), (8, 1), (9, 2), (20, 3), (50, 7)],
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_range_batches_at_most_eight_independent_specs(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        key_count,
        expected_requests,
    ):
        keys = [f"metric-{index}" for index in range(key_count)]
        rows = [{"_step": 1, key: float(index)} for index, key in enumerate(keys)]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=1)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=keys,
                samples=1,
                min_step=0,
                max_step=1,
            )
        )

        assert result["sampled_points"] == 1
        assert set(keys) <= result["rows"][0].keys()
        assert len(service.calls) == expected_requests
        assert all(1 <= len(call[1]["specs"]) <= 8 for call in service.calls)
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_unranged_multi_batch_read_is_pinned_to_one_active_snapshot(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        keys = [f"metric-{index}" for index in range(9)]
        rows = [{"_step": 1, key: float(index)} for index, key in enumerate(keys)]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=1)
        original_execute = service.execute_graphql

        def execute(query, variables=None):
            result = original_execute(query, variables)
            if len(service.calls) == 1:
                service.raw_rows.append({"_step": 2, keys[-1]: 999.0})
            return result

        service.execute_graphql = execute

        result = json.loads(get_run_history("e", "p", "run1", keys=keys, samples=10))

        assert len(service.calls) == 2
        specs = [json.loads(spec) for call in service.calls for spec in call[1]["specs"]]
        assert all(spec["maxStep"] == 1 for spec in specs)
        assert result["rows"] == [{"_step": 1, **{key: float(index) for index, key in enumerate(keys)}}]
        assert all(row["_step"] <= 1 for row in result["rows"])
        run.load.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_mixed_exported_and_live_fork_segments_outer_join(self, mock_wandb_mod, mock_api_mgr):
        segments = [
            [{"_step": 0, "loss": 1.0, "eval/loss": 0.9}],
            [
                {"_step": 1, "loss": 0.8},
                {"_step": 2, "eval/loss": 0.7},
            ],
        ]
        run, _ = self._configure(mock_wandb_mod, mock_api_mgr, segments, last_step=2)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=2,
            )
        )

        assert result["rows"] == [
            {"_step": 0, "loss": 1.0, "eval/loss": 0.9},
            {"_step": 1, "loss": 0.8},
            {"_step": 2, "eval/loss": 0.7},
        ]
        assert result["unobserved_keys"] == []
        assert "missing_keys" not in result
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_active_run_refresh_observes_growth_between_calls(self, mock_wandb_mod, mock_api_mgr):
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, [], last_step=0)
        first_rows = [
            {"_step": 0, "loss": 1.0},
            {"_step": 1, "eval/loss": 0.9},
        ]
        grown_rows = [
            *first_rows,
            {"_step": 2, "loss": 0.8},
            {"_step": 3, "eval/loss": 0.7},
        ]
        service.raw_rows = first_rows
        run.lastHistoryStep = 1

        first = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=3,
            )
        )
        service.raw_rows = grown_rows
        run.lastHistoryStep = 3
        second = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=3,
            )
        )

        assert first["total_steps"] == 1
        assert [row["_step"] for row in first["rows"]] == [0, 1]
        assert second["total_steps"] == 3
        assert [row["_step"] for row in second["rows"]] == [0, 1, 2, 3]
        run.load.assert_not_called()
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_custom_axis_requires_axis_and_metric_to_cooccur(self, mock_wandb_mod, mock_api_mgr):
        rows = [
            {"_step": 0, "epoch": 0, "loss": 1.0},
            {"_step": 1, "epoch": 0, "eval/loss": 0.9},
            {"_step": 2, "epoch": 1},
            {"_step": 3, "loss": 0.8},
        ]
        run, service = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=3)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=3,
                x_axis="epoch",
            )
        )

        assert result["rows"] == rows[:2]
        assert result["unobserved_keys"] == []
        assert "missing_keys" not in result
        assert "only metric values logged on a row containing" in result["compatibility_caveat"]
        specs = [json.loads(spec) for spec in service.calls[0][1]["specs"]]
        assert [spec["keys"] for spec in specs] == [
            ["epoch", "_step", "loss"],
            ["epoch", "_step", "eval/loss"],
        ]
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_custom_axis_without_cooccurrence_is_unobserved_not_missing(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        rows = [
            {"_step": 0, "epoch": 0},
            {"_step": 1, "loss": 1.0},
            {"_step": 2, "eval/loss": 0.9},
        ]
        run, _ = self._configure(mock_wandb_mod, mock_api_mgr, rows, last_step=2)

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss", "eval/loss"],
                samples=10,
                min_step=0,
                max_step=2,
                x_axis="epoch",
            )
        )

        assert result["rows"] == []
        assert result["unobserved_keys"] == ["loss", "eval/loss"]
        assert result["matching_rows_exact"] is False
        assert "missing_keys" not in result
        assert "cannot be aligned" in result["compatibility_caveat"]
        run.scan_history.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_single_key_real_sdk_scan_skips_shell_pages_and_disables_cache(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "single-key-live"
        run.lastHistoryStep = 2_000
        scan_state = {}

        def scan_history(**kwargs):
            scan, transport = _wandb_history_scan(
                [{"_step": 50}, {"_step": 1_500, "loss": 0.5}],
                min_step=kwargs.get("min_step", 0),
                max_step=kwargs.get("max_step", 2_001),
                keys=kwargs.get("keys"),
                page_size=kwargs.get("page_size", 1_000),
            )
            scan_state["transport"] = transport
            return scan

        run.scan_history.side_effect = scan_history
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["loss"],
                samples=10,
                min_step=0,
                max_step=2_000,
            )
        )

        assert result["rows"] == [{"_step": 1_500, "loss": 0.5}]
        assert result["rows_scanned"] == 2
        assert result["matching_rows_exact"] is True
        assert result["missing_keys"] == []
        assert run.scan_history.call_args.kwargs["use_cache"] is False
        assert scan_state["transport"].calls[:2] == [(0, 1_000), (1_000, 2_000)]

    def test_complete_sparse_series_is_retained_when_it_fits(self):
        from wandb_mcp_server.mcp_tools.run_history import _key_aware_sample

        rows = [
            *({"_step": step, "dense": float(step)} for step in range(100)),
            *({"_step": 100 + step, "sparse": float(step)} for step in range(10)),
        ]

        sampled = _key_aware_sample(rows, 11, ["dense", "sparse"])

        assert len(sampled) == 11
        assert sum("sparse" in row for row in sampled) == 10
        assert sum("dense" in row for row in sampled) == 1
        assert [row["_step"] for row in sampled] == sorted(row["_step"] for row in sampled)


class TestHistoryTruncation:
    """Tests for row-budget enforcement on history responses (M1)."""

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_large_response_truncated(self, mock_wandb_mod, mock_api_mgr):
        """History exceeding token budget should be downsampled."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        rows = [{"_step": i, "loss": 1.0 / (i + 1), "acc": i * 0.01, "lr": 0.001} for i in range(2000)]
        mock_run = MagicMock()
        mock_run.name = "big-run"
        mock_run.lastHistoryStep = 2000
        mock_run.history.return_value = rows
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.config.MAX_RESPONSE_TOKENS", 1_000):
            result = json.loads(get_run_history("e", "p", "run1", samples=2000))
        assert result["sampled_points"] < 2000
        assert "truncation_note" in result
        assert len(result["rows"]) > 0

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_small_response_not_truncated(self, mock_wandb_mod, mock_api_mgr):
        """History under budget passes through unchanged."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        rows = [{"_step": i, "loss": 0.5} for i in range(10)]
        mock_run = MagicMock()
        mock_run.name = "small-run"
        mock_run.lastHistoryStep = 10
        mock_run.history.return_value = rows
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", samples=10))
        assert result["sampled_points"] == 10
        assert "truncation_note" not in result

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_hosted_history_samples_clamped(self, mock_wandb_mod, mock_api_mgr):
        """Hosted mode clamps requested samples to the configured hosted limit."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "hosted-run"
        mock_run.lastHistoryStep = 2000
        mock_run.history.return_value = [{"_step": i, "loss": 0.5} for i in range(5)]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        with (
            patch("wandb_mcp_server.mcp_tools.run_history.MCP_WORKLOAD_PROFILE", "dedicated"),
            patch("wandb_mcp_server.mcp_tools.run_history.MCP_MAX_HISTORY_SAMPLES", 5),
        ):
            result = json.loads(get_run_history("e", "p", "run1", keys=["loss"], samples=100))

        mock_run.history.assert_called_once()
        assert mock_run.history.call_args.kwargs["samples"] == 5
        assert "managed_limit_note" in result
        assert "hosted_limit_note" not in result

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_hosted_history_requires_explicit_keys(self, mock_api_mgr):
        with patch("wandb_mcp_server.mcp_tools.run_history.MCP_WORKLOAD_PROFILE", "dedicated"):
            with pytest.raises(ValueError, match="explicit history keys"):
                get_run_history("e", "p", "run1")
        mock_api_mgr.get_api_key.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    def test_hosted_history_rejects_wide_step_range(self, mock_api_mgr):
        with (
            patch("wandb_mcp_server.mcp_tools.run_history.MCP_WORKLOAD_PROFILE", "dedicated"),
            patch("wandb_mcp_server.mcp_tools.run_history.MCP_MAX_HISTORY_RANGE_STEPS", 5000),
        ):
            with pytest.raises(ValueError, match="cannot exceed 5000"):
                get_run_history("e", "p", "run1", keys=["loss"], min_step=0, max_step=5000)
        mock_api_mgr.get_api_key.assert_not_called()

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_truncation_preserves_step_ordering(self, mock_wandb_mod, mock_api_mgr):
        """Truncated rows must remain sorted by _step."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        rows = [{"_step": i, "val": i * 0.1} for i in range(2000)]
        mock_run = MagicMock()
        mock_run.name = "ordered-run"
        mock_run.lastHistoryStep = 2000
        mock_run.history.return_value = rows
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.config.MAX_RESPONSE_TOKENS", 1_000):
            result = json.loads(get_run_history("e", "p", "run1", samples=2000))
        steps = [r["_step"] for r in result["rows"]]
        assert steps == sorted(steps)

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_ranged_multi_key_budget_preserves_sparse_observations(
        self,
        mock_wandb_mod,
        mock_api_mgr,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "budgeted-range"
        run.lastHistoryStep = 199
        rows = [
            *({"_step": step, "loss": float(step)} for step in range(200)),
            {"_step": 50, "rare/accuracy": 0.5},
            {"_step": 150, "rare/accuracy": 0.9},
        ]
        api, _ = _api_with_run_and_core082_rows(run, rows)
        mock_api_mgr.get_api.return_value = api
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.config.MAX_RESPONSE_TOKENS", 1_000):
            result = json.loads(
                get_run_history(
                    "e",
                    "p",
                    "run1",
                    keys=["loss", "rare/accuracy"],
                    samples=200,
                    min_step=0,
                    max_step=199,
                )
            )

        assert result["truncated"] is True
        assert result["sampled_points"] < 200
        assert [row["_step"] for row in result["rows"] if "rare/accuracy" in row] == [50, 150]
        assert result["key_row_counts"]["rare/accuracy"] == {"observed": 2, "returned": 2}
        assert result["keys_omitted_by_limits"] == []
        assert result["matching_rows"] == 200
        assert result["matching_rows_exact"] is False
        assert "missing_keys" not in result
        run.scan_history.assert_not_called()

    def test_enforce_row_budget_noop_when_small(self):
        """_enforce_row_budget returns rows unchanged when under budget."""
        from wandb_mcp_server.mcp_tools.run_history import _enforce_row_budget

        rows = [{"_step": i, "v": 1.0} for i in range(5)]
        result = _enforce_row_budget(rows, budget_chars=100000)
        assert len(result) == 5

    def test_history_value_sanitizer_bounds_cycles_depth_and_large_sequences(self):
        from wandb_mcp_server.mcp_tools.run_history import _clean_history_rows

        cycle = []
        cycle.append(cycle)
        deep = {"value": 1}
        for _ in range(10):
            deep = {"nested": deep}
        large = _GuardedLargeSequence()

        rows = _clean_history_rows(
            [
                {
                    "_step": 0,
                    "cycle": cycle,
                    "deep": deep,
                    "large": large,
                    "nan": float("nan"),
                    "positive_infinity": float("inf"),
                    "negative_infinity": float("-inf"),
                }
            ]
        )

        serialized = json.dumps(rows, allow_nan=False)
        assert "<cycle>" in serialized
        assert "<max-depth>" in serialized
        assert "list entries omitted" in serialized
        assert large.accesses == 101
        assert "nan" not in rows[0]
        assert "positive_infinity" not in rows[0]
        assert "negative_infinity" not in rows[0]

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_complete_response_envelope_respects_token_budget(self, mock_wandb_mod, mock_api_mgr):
        from wandb_mcp_server.trace_utils import count_tokens_conservative

        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        mock_run = MagicMock(name="large-value-run")
        mock_run.name = "large-value-run"
        mock_run.lastHistoryStep = 0
        mock_run.history.return_value = [{"_step": 0, "loss": {"payload": "x" * 100_000}}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.config.MAX_RESPONSE_TOKENS", 1_000):
            response = get_run_history("e", "p", "run1", keys=["loss"], samples=1)

        result = json.loads(response)
        assert count_tokens_conservative(response) <= 1_000
        assert result["truncated"] is True
        assert result["sampled_points"] == 1
        assert result["rows"] == [{"_step": 0, "loss": "<value-truncated>"}]
        assert result["keys_omitted_by_limits"] == []
        assert result["key_row_counts"]["loss"] == {"observed": 1, "returned": 1}

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_metadata_too_large_returns_bounded_error(self, mock_wandb_mod, mock_api_mgr):
        from wandb_mcp_server.trace_utils import count_tokens_conservative

        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        mock_run = MagicMock(name="wide-run")
        mock_run.name = "wide-run"
        mock_run.lastHistoryStep = 0
        keys = [f"metric_{index}_" + "x" * 100 for index in range(20)]
        api, _ = _api_with_run_and_sampled_series(
            mock_run,
            [[{"_step": 0, key: float(index)}] for index, key in enumerate(keys)],
        )
        mock_api_mgr.get_api.return_value = api
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.config.MAX_RESPONSE_TOKENS", 50):
            response = get_run_history("e", "p", "run1", keys=keys, samples=1)

        assert count_tokens_conservative(response) <= 50
        assert json.loads(response)["error"] == "response_too_large"


class TestTieredStepRangeFetch:
    """Tests for the tiered step-range strategy: scan_history -> history fallback."""

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_scan_history_tried_first(self, mock_wandb_mod, mock_api_mgr):
        """scan_history is the first strategy attempted for step-range queries."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        scan_rows = [{"_step": i, "loss": 0.5} for i in range(50)]
        mock_run = MagicMock()
        mock_run.name = "scan-run"
        mock_run.lastHistoryStep = 100
        mock_run.scan_history.return_value = iter(scan_rows)
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=0, max_step=100))
        mock_run.scan_history.assert_called_once()
        mock_run.history.assert_not_called()
        assert result["sampled_points"] == 50

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_fallback_to_history_when_scan_empty(self, mock_wandb_mod, mock_api_mgr):
        """When scan returns empty with lastHistoryStep<=0, falls back to history()."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        history_rows = [{"_step": i, "acc": 0.9} for i in range(10)]
        mock_run = MagicMock()
        mock_run.name = "broken-step-run"
        mock_run.lastHistoryStep = -1
        mock_run.scan_history.return_value = iter([])
        mock_run.history.return_value = history_rows
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=0, max_step=100))
        mock_run.scan_history.assert_called_once()
        mock_run.history.assert_called_once()
        assert result["sampled_points"] == 10

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_scan_history_passes_keys_and_range(self, mock_wandb_mod, mock_api_mgr):
        """scan_history receives keys, min_step, max_step."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "params-run"
        mock_run.lastHistoryStep = 200
        mock_run.scan_history.return_value = iter([{"_step": 10, "loss": 0.5}])
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        get_run_history("e", "p", "run1", keys=["loss"], min_step=10, max_step=100)
        call_kwargs = mock_run.scan_history.call_args[1]
        assert call_kwargs["keys"] == ["_step", "loss"]
        assert call_kwargs["min_step"] == 10
        assert call_kwargs["max_step"] == 101

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_no_history_fallback_when_last_step_positive(self, mock_wandb_mod, mock_api_mgr):
        """When lastHistoryStep > 0 and scan returns empty, do NOT fall back to history()."""
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"

        mock_run = MagicMock()
        mock_run.name = "normal-run"
        mock_run.lastHistoryStep = 1000
        mock_run.scan_history.return_value = iter([])
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=mock_run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(get_run_history("e", "p", "run1", min_step=5000, max_step=6000))
        mock_run.history.assert_not_called()
        assert result["sampled_points"] == 0


class TestCustomAxisHistory:
    @patch(
        "wandb_mcp_server.mcp_tools.run_history.fetch_metric_value_steps",
        side_effect=SelectiveReadUnavailable("unsupported metric"),
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_compatibility_scan_stops_at_first_exact_match(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        _mock_steps,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        rows_yielded = 0

        def history_rows():
            nonlocal rows_yielded
            rows_yielded += 1
            yield {"_step": 0, "validation/step": 1000.0, "validation/loss": 0.2}
            rows_yielded += 1
            yield {"_step": 1, "validation/step": 1001.0, "validation/loss": 0.1}

        run = MagicMock()
        run.name = "custom-axis"
        run.lastHistoryStep = 100
        run.scan_history.return_value = history_rows()
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["validation/loss"],
                x_axis="validation/step",
                target_x=1000,
            )
        )

        assert result["exact"] is True
        assert result["rows_scanned"] == 1
        assert result["retrieval_method"] == "sdk_bounded_compatibility_scan"
        assert "join" not in result
        assert rows_yielded == 1

    @patch(
        "wandb_mcp_server.mcp_tools.run_history.fetch_metric_value_steps",
        side_effect=SelectiveReadUnavailable("unsupported metric"),
    )
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_compatibility_tolerance_scan_is_bounded_and_selects_nearest(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        _mock_steps,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        rows_yielded = 0

        def history_rows():
            nonlocal rows_yielded
            for row in (
                {"_step": 0, "validation/step": 999.6},
                {"_step": 1, "validation/step": 1000.2},
                {"_step": 2, "validation/step": 999.9},
                {"_step": 3, "validation/step": 1000.01},
            ):
                rows_yielded += 1
                yield row

        run = MagicMock()
        run.name = "custom-axis"
        run.lastHistoryStep = 100
        run.scan_history.return_value = history_rows()
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        with patch("wandb_mcp_server.mcp_tools.run_history.MCP_MAX_HISTORY_RANGE_STEPS", 3):
            result = json.loads(
                get_run_history(
                    "e",
                    "p",
                    "run1",
                    keys=["validation/loss"],
                    x_axis="validation/step",
                    target_x=1000,
                    tolerance=0.5,
                )
            )

        assert result["exact"] is False
        assert result["rows_scanned"] == 3
        assert result["rows"] == [{"_step": 2, "validation/step": 999.9}]
        assert rows_yielded == 3

    @patch("wandb_mcp_server.mcp_tools.run_history.fetch_metric_value_steps", return_value=[42])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_exact_custom_axis_target_is_verified_from_history(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        mock_steps,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock(name="run")
        run.name = "custom-axis"
        run.lastHistoryStep = 100
        run.scan_history.return_value = [{"_step": 42, "validation/step": 1000.0, "validation/loss": 0.2}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["validation/loss"],
                x_axis="validation/step",
                target_x=1000,
            )
        )

        assert result["exact"] is True
        assert result["sampled"] is False
        assert result["retrieval_method"] == "steps_for_metric_values"
        assert result["rows"] == [{"_step": 42, "validation/step": 1000.0, "validation/loss": 0.2}]
        assert result["rows_scanned"] == 1
        mock_steps.assert_called_once()

    @patch("wandb_mcp_server.mcp_tools.run_history.fetch_metric_value_steps", return_value=[42])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_missing_exact_custom_axis_target_is_honest(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        _mock_steps,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "custom-axis"
        run.scan_history.return_value = [{"_step": 42, "validation/step": 999.5}]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["validation/loss"],
                x_axis="validation/step",
                target_x=1000,
            )
        )

        assert result["error"] == "target_not_logged"
        assert result["exact"] is False

    @patch("wandb_mcp_server.mcp_tools.run_history.fetch_metric_value_steps", return_value=[42])
    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_tolerance_permits_bounded_nearest_refinement(
        self,
        mock_wandb_mod,
        mock_api_mgr,
        _mock_steps,
    ):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "custom-axis"
        run.lastHistoryStep = 100
        run.scan_history.return_value = [
            {"_step": 40, "validation/step": 997.0},
            {"_step": 41, "validation/step": 999.75, "validation/loss": 0.21},
            {"_step": 42, "validation/step": 1001.0},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["validation/loss"],
                x_axis="validation/step",
                target_x=1000,
                tolerance=0.5,
            )
        )

        assert result["exact"] is False
        assert result["sampled"] is False
        assert result["rows"][0]["validation/step"] == 999.75
        assert result["rows_scanned"] == 3
        scan_kwargs = run.scan_history.call_args.kwargs
        assert scan_kwargs["min_step"] == 40
        assert scan_kwargs["max_step"] == 45

    @patch("wandb_mcp_server.mcp_tools.run_history.WandBApiManager")
    @patch("wandb_mcp_server.mcp_tools.run_history.wandb")
    def test_system_stream_uses_public_sdk_sampling(self, mock_wandb_mod, mock_api_mgr):
        mock_api_mgr.get_api_key.return_value = "fake_key_12345678901234567890"
        run = MagicMock()
        run.name = "system"
        run.lastHistoryStep = 10
        run.history.return_value = [
            {"_timestamp": 10, "system.cpu": 40.0, "system.memory": 75.0},
            {"_timestamp": 11, "system.memory": 76.0},
        ]
        mock_api_mgr.get_api.return_value = MagicMock(run=MagicMock(return_value=run))
        mock_wandb_mod.errors = wandb.errors

        result = json.loads(
            get_run_history(
                "e",
                "p",
                "run1",
                keys=["system.cpu"],
                x_axis="_timestamp",
                stream="system",
                samples=10,
            )
        )

        assert result["stream"] == "system"
        assert result["retrieval_method"] == "sdk_sample"
        assert result["sampled"] is True
        assert result["rows"] == [{"_timestamp": 10, "system.cpu": 40.0}]
        assert result["matching_rows"] == 1
        assert result["key_row_counts"] == {"system.cpu": {"observed": 1, "returned": 1}}
        assert run.history.call_args.kwargs["stream"] == "system"
        assert run.history.call_args.kwargs["x_axis"] == "_timestamp"
        assert "keys" not in run.history.call_args.kwargs


@pytest.mark.parametrize("profile", ["shared", "dedicated"])
def test_recommended_history_window_fits_each_managed_profile(monkeypatch, profile):
    from wandb_mcp_server.runtime_contract import load_runtime_contract

    limits = load_runtime_contract()["workload_profiles"][profile]["limits"]
    for name in ("MCP_MAX_HISTORY_RANGE_STEPS", "MCP_MAX_HISTORY_SAMPLES", "MCP_MAX_HISTORY_KEYS"):
        monkeypatch.setattr(run_history_module, name, limits[name])
    result = run_history_module.history_retry_arguments(
        "entity",
        "project",
        "run",
        ["loss", "accuracy"],
        limits["MCP_MAX_HISTORY_SAMPLES"] + 1,
        100,
        100 + limits["MCP_MAX_HISTORY_RANGE_STEPS"] * 3,
        "default",
    )
    assert 1 <= result["samples"] <= limits["MCP_MAX_HISTORY_SAMPLES"]
    assert result["min_step"] == 100 and result["keys"] == ["loss"]
    assert 1 <= result["max_step"] - result["min_step"] + 1 <= limits["MCP_MAX_HISTORY_RANGE_STEPS"]
