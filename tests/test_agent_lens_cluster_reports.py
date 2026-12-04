"""Contract checks for both shipped Agent Lens Insights HTTP interfaces."""

import asyncio
import json
from urllib.parse import urlsplit
from unittest.mock import patch

import pytest

from tests.agent_lens_fixtures import ENTITY, PROJECT, _FakeResponse, _mocked, _ok
from wandb_mcp_server.mcp_tools import agent_lens as lens
from wandb_mcp_server.mcp_tools.agent_lens_insights_app import render_agent_lens_insights

REPORTED = {"start_at": "2026-08-24T00:00:00Z", "end_at": "2026-08-31T00:00:00Z"}
LATER = {"start_at": "2026-08-31T00:00:00Z", "end_at": "2026-09-07T00:00:00Z"}
FILTER = [{"field": "agent_name", "values": ["editor"]}]
CLUSTERS = [
    {
        "id": "a",
        "title": "Track selection",
        "label": "Selection",
        "description": "Selected evidence",
        "count": 6,
        "conversation_count": 5,
        "primary_category": "tool_misuse",
        "median_severity": "major",
    },
    {"id": "b", "title": "Tool arguments", "count": 5, "conversation_count": 5, "primary_category": "tool_misuse"},
]


class ClusterService:
    def __init__(self, current=8, rich_status=404, failure_clusters=None):
        self.current = current
        self.rich_status = rich_status
        self.failure_clusters = failure_clusters if failure_clusters is not None else CLUSTERS

    def __call__(self, call):
        path = urlsplit(call["url"]).path.removeprefix("/api/")
        params = call.get("params") or {}
        if path == "insights/latest-week":
            return _ok({"first_week": "2026-08-24", "latest_week": "2026-08-24"})
        if path == "insights/clustering-status":
            return _ok(
                [
                    {
                        "signature_type": k,
                        "window_start": "2026-08-28T12:00:00Z",
                        "window_end": "2026-09-04T12:00:00Z",
                        "completed_at": "2026-09-04T12:01:00Z",
                    }
                    for k in ("intent", "failure")
                ]
            )
        if path == "insights/clusters":
            return _ok([])
        if path.endswith(("/breakdowns", "/volume")):
            return _FakeResponse({}, status_code=self.rich_status)
        if path.endswith("/cluster-breakdowns"):
            assert set(params) == {"start_at", "end_at"}
            n = self.current if params == LATER else 0
            clusters = self.failure_clusters if "/failure/" in path else CLUSTERS
            return _ok({"turn_count": n, "clusters": clusters if n > 0 else None})
        if path.endswith("/clusters/a/example-turns"):
            assert set(params) <= {"start_at", "end_at", "limit", "cursor"}
            return _FakeResponse(
                {
                    "data": [
                        {
                            "conversation_id": "conv",
                            "trace_id": "turn",
                            "failure_id": "finding",
                            "failure_category": "tool_misuse",
                            "failure_evidence_span_ids": ["prompt", "child"],
                        }
                    ],
                    "next_cursor": "next-page",
                }
            )
        if path.endswith("/volume/query"):
            assert call["method"] == "POST"
            assert json.loads(call["content"]) == {**LATER, "bucket_seconds": 3600}
            return _ok({"buckets": []})
        raise AssertionError(path)


def group(agent="editor", distinct=8, extra=False):
    row = {"group_keys": {"agent_name": agent}, "metrics": {"distinct_traces": distinct}}
    return json.dumps(
        {
            "total_count": 2 if extra else 1,
            "groups": [row, {**row, "group_keys": {"agent_name": "another"}}] if extra else [row],
        }
    )


def overview(**kwargs):
    return asyncio.run(render_agent_lens_insights(ENTITY, PROJECT, **kwargs))


def test_report_week_is_resolved_once_and_shared_by_counts_and_examples():
    with (
        _mocked(ClusterService()) as upstream,
        patch("wandb_mcp_server.mcp_tools.agents.query_agent_spans", return_value=group()) as traces,
    ):
        app = overview(agent_name="editor")
        data = app.structuredContent
        text = json.loads(app.content[0].text)
        assert not app.isError
        assert data["window"]["startAt"] == LATER["start_at"]
        assert data["window"]["endAt"] == LATER["end_at"]
        assert data["coverage"]["latestWeek"] == "2026-08-24"
        assert data["availability"]["failure"]
        assert data["failure"]["breakdownFormat"] == "clusters"
        assert data["failure"]["turnCount"] == text["failure"]["turn_count"] == 8
        assert data["failure"]["failingTurnCount"] is text["failure"]["failing_turn_count"] is None
        assert text["failure"]["categories"][0]["count"] is None
        assert [r["count"] for r in text["failure"]["top_clusters"]] == [6, 5]
        assert text["failure"]["top_clusters"][0]["severity"] == "major"
        assert sum(r["count"] for r in text["failure"]["top_clusters"]) > 8
        assert sum(c["url"].endswith("latest-week") for c in upstream.calls) == 1
        for check in traces.call_args_list:
            assert (
                check.kwargs["started_after"] == LATER["start_at"] and check.kwargs["started_before"] == LATER["end_at"]
            )
            assert check.kwargs["limit"] == 2 and "query" not in check.kwargs
        result = json.loads(
            asyncio.run(
                lens.list_category_example_turns(
                    ENTITY, PROJECT, "failure", topic_ids=["a"], filters=FILTER, cursor="previous", **LATER
                )
            )
        )
        assert result["next_cursor"] == "next-page" and result["data"][0]["failure_evidence_span_ids"] == [
            "prompt",
            "child",
        ]
        assert upstream.last["params"] == {**LATER, "cursor": "previous", "limit": 10}


@pytest.mark.parametrize(
    "span_group",
    [group(extra=True), group(agent="other"), group(distinct=7), json.dumps({"groups": [], "total_count": 3})],
)
def test_filtered_aggregates_and_drilldown_are_unavailable_without_complete_matching_scope(span_group):
    with (
        _mocked(ClusterService()),
        patch("wandb_mcp_server.mcp_tools.agents.query_agent_spans", return_value=span_group),
    ):
        app = overview(agent_name="editor", **LATER)
        assert not app.isError
        assert app.structuredContent["availability"]["failure"] is False
        assert json.loads(app.content[0].text)["failure"]["turn_count"] is None
        example = json.loads(
            asyncio.run(
                lens.list_category_example_turns(ENTITY, PROJECT, "failure", topic_ids=["a"], filters=FILTER, **LATER)
            )
        )
        assert example["error"] == "agent_lens_filter_unavailable"


def test_verified_empty_later_candidate_keeps_reported_week_and_real_zero():
    with _mocked(ClusterService(current=0)) as upstream:
        app = overview()
        assert app.structuredContent["window"]["startAt"] == REPORTED["start_at"]
        assert app.structuredContent["availability"]["failure"]
        assert app.structuredContent["failure"]["failingTurnCount"] == 0
        assert any(c["params"] == LATER for c in upstream.calls)
        headless = json.loads(asyncio.run(lens.get_category_breakdowns(ENTITY, PROJECT, signature_type="failure")))
        assert headless["window"]["start_at"] == REPORTED["start_at"]
        assert headless["data"]["clusters"] == []
        explicit = json.loads(
            asyncio.run(
                lens.get_category_breakdowns(ENTITY, PROJECT, signature_type="intent", **LATER, include_volume=True)
            )
        )
        assert explicit["volume"] == {"buckets": []}


@pytest.mark.parametrize("status", [401, 403, 422, 500])
def test_other_failures_do_not_try_another_endpoint(status):
    with _mocked(ClusterService(rich_status=status)) as upstream:
        result = json.loads(
            asyncio.run(lens.get_category_breakdowns(ENTITY, PROJECT, signature_type="failure", **LATER))
        )
        assert result["error"] and len(upstream.calls) == 1


@pytest.mark.parametrize("bad", [{"failed_count": 20}, {"average_latency_ms": "5"}, {"average_cost_per_turn_usd": -2}])
def test_malformed_cluster_metrics_only_mark_the_affected_section_unavailable(bad):
    with _mocked(ClusterService(failure_clusters=[{**CLUSTERS[0], **bad}])):
        app = overview(**LATER)
        assert app.structuredContent["availability"]["failure"] is False
        assert app.structuredContent["availability"]["intent"] is True
        assert json.loads(app.content[0].text)["failure"]["turn_count"] is None


def test_cluster_only_sampling_requires_a_topic_and_rejects_unsupported_filters_before_fetching_examples():
    with _mocked(ClusterService()) as upstream:
        for kwargs in ({"topic_ids": []}, {"topic_ids": ["a", "b"]}):
            data = json.loads(
                asyncio.run(lens.list_category_example_turns(ENTITY, PROJECT, "failure", **LATER, **kwargs))
            )
            assert data["error"] == "agent_lens_invalid_request"
        other = json.loads(
            asyncio.run(
                lens.list_category_example_turns(
                    ENTITY,
                    PROJECT,
                    "failure",
                    topic_ids=["a"],
                    filters=[{"field": "language", "values": ["en"]}],
                    **LATER,
                )
            )
        )
        assert other["error"] == "agent_lens_filter_unavailable" and not upstream.calls
