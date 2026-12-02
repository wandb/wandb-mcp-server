"""Structured, read-only W&B Models queries with bounded field projection."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import islice
import threading
from typing import Any, Dict, List, Literal, Optional

from wandb_mcp_server.api_client import WandBApiManager
from wandb_mcp_server.config import (
    MAX_RESPONSE_TOKENS,
    MCP_MAX_FULL_DETAIL_ITEMS,
    MCP_MAX_HISTORY_KEYS,
    MCP_MAX_WANDB_QUERY_ITEMS,
    MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE,
    MCP_WORKLOAD_PROFILE,
    structured_error,
)
from wandb_mcp_server.mcp_tools.tools_utils import track_tool_execution
from wandb_mcp_server.error_diagnostics import ToolInputValidationError, record_exception_diagnostics
from wandb_mcp_server.trace_utils import count_tokens_conservative
from wandb_mcp_server.utils import get_rich_logger
from wandb_mcp_server.wandb_selective_reads import (
    ProjectedReportCursorError,
    SelectiveReadUnavailable,
    fetch_project_metadata,
    fetch_projected_reports,
    fetch_projected_run,
    fetch_projected_runs,
    fetch_projected_sweeps,
    is_projected_report_cursor,
    validate_projected_report_cursor,
)
from wandb_mcp_server.wandb_graphql import GraphQLResponseTooLarge
from wandb_mcp_server.wandb_urls import public_wandb_url, publicize_wandb_url

logger = get_rich_logger(__name__)

WandBResource = Literal["project", "run", "runs", "sweep", "sweeps", "reports"]
WandBResponseMode = Literal["items", "count"]

QUERY_WANDB_TOOL_DESCRIPTION = """Query W&B Models data through bounded, read-only W&B APIs.

<when_to_use>
Use for project metadata, run lookup, filtered/sorted runs, sweeps, and reports.
For an unfamiliar project, use probe_project_tool first, then select only the
summary_keys/config_keys needed to avoid loading wide metrics.
</when_to_use>

Choose ONE input form; never mix forms, even a structured field's default:
1. Structured: entity_name + project_name + resource (preferred for new calls).
2. Legacy GraphQL: query + optional variables, max_items=100, items_per_page=20.
   One bounded read-only query with aliases/fragments; mutations, subscriptions,
   multiple operations, and nested/multiple paginated connections are rejected.
   Deployment limits, deadlines, and response budgets still apply.

Structured inputs:
- resource: "project", "run", "runs", "sweep", "sweeps", or "reports".
- run_id: required for "run"; the 8-char internal run ID, not the display
  name. Display names (words) are not unique; filter displayName to find the ID.
- sweep_id: required for "sweep".
- report_name: exact internal report name or visible title filter for "reports".
- filters: Mongo-style run filters for "runs". Fields: createdAt, displayName,
  duration, group, host, jobType, name (= run ID), state, tags, username,
  config.<key>, summary_metrics.<key>. Operators: $and, $or, $eq, $ne, $gt,
  $gte, $lt, $lte, $in, $nin, $exists, $contains, $regex. Use $contains for
  substrings (indexed); $regex scans every run and ignores ^/$ anchors.
- order: run ordering, default "-created_at". Prefix - (desc) or + (asc) on
  created_at, heartbeat_at, a run field above, summary_metrics.<key>, or
  config.<key>; "summary.<key>" is not a sort field and is rejected. For the
  best/worst run, order by the metric with limit=1 instead of fetching all
  runs and sorting client-side.
- limit: collection size, default 50; deployment caps apply. Full include
  details on collections may be capped lower (local: limit<=25);
  summary_keys/config_keys projections work at the full limit.
- include: run/runs accept summary, config, system_metrics, sweep;
  sweep/sweeps accept config; reports accepts spec. Individual runs include
  summary by default; collections return metadata by default.
- summary_keys/config_keys: targeted run projections with server-side field
  selection; the cheap way to read metrics or hyperparameters across runs.
- response_mode: "items" (default) or "count"; count is only for runs and
  returns the exact server-side matching count. Use it for "how many runs".
- cursor: opaque continuation; reuse with the same resource, scope, filters,
  order, selector, and projection. The next page may use a different limit.

Legacy inputs: variables requires query and bounded finite JSON; max_items and
items_per_page are capped by workload. Legacy results keep GraphQL field/alias
structure and pagination metadata; a nonempty errors envelope is a tool failure
even with partial data.

Structured returns: collections include returned_count, total_count, has_more,
limit, project_exhaustive; single resources use item. Summary values are final
(or define_metric best) values; use get_run_history_tool for curves.

Prefer dedicated tools for:
- discovery: list_entities_tool, query_wandb_entity_projects
- history: get_run_history_tool
- artifacts: list_artifact_versions_tool, get_artifact_details_tool
- registries: list_registries_tool, list_registry_collections_tool
- automation/integration: list_wandb_automations_tool (pass include_integrations=True for Slack/webhook destinations)

For introspection, unmodeled fields, aliases, cross-resource nesting, or exact
GraphQL shape, a local operator may select models-weave-graphql-compat and use
query_wandb_graphql_tool.
Detailed query guidance:
https://github.com/wandb/wandb-mcp-server/blob/main/docs/tool-guidance.md#query-wandb
"""

_INCLUDE_FIELDS = {
    "project": frozenset(),
    "run": frozenset({"summary", "config", "system_metrics", "sweep"}),
    "runs": frozenset({"summary", "config", "system_metrics", "sweep"}),
    "sweep": frozenset({"config"}),
    "sweeps": frozenset({"config"}),
    "reports": frozenset({"spec"}),
}
_OPTIONAL_RESPONSE_FIELDS = ("system_metrics", "config", "spec", "sweep", "summary")
_JSON_MAX_DEPTH = 12
_JSON_MAX_MAPPING_KEYS = 500
_JSON_MAX_LIST_ITEMS = 500
_JSON_MAX_STRING_CHARS = 16_000
_SDK_RUN_CACHE_LOCK = threading.Lock()
_QUERY_CURSOR_PREFIX = "mcp-query-v1:"
_MAX_SDK_FALLBACK_REQUESTS = 10
_MAX_TYPED_INPUT_BYTES = 64 * 1024
_MAX_CURSOR_BYTES = 4 * 1024
_MAX_IDENTIFIER_BYTES = 1024
_MAX_ENUM_BYTES = 64
_MAX_FILTER_DEPTH = 12


class WandBQueryValidationError(ToolInputValidationError):
    """Raised before any W&B client is obtained for an invalid request."""


class WandBCursorValidationError(WandBQueryValidationError):
    """Raised before client construction for an invalid typed continuation."""


@dataclass(frozen=True)
class _QueryCursor:
    """Decoded position from an opaque, query-bound continuation token."""

    kind: Literal["projected", "sdk_offset"]
    position: str | int


def _collection_cursor_fingerprint(
    *,
    entity_name: str,
    project_name: str,
    resource: str,
    filters: Optional[Dict[str, Any]],
    order: str,
    report_name: Optional[str],
    include: frozenset[str],
    summary_keys: Optional[List[str]],
    config_keys: Optional[List[str]],
) -> str:
    """Bind every collection position to the query that created it."""
    canonical = json.dumps(
        {
            "entity": entity_name,
            "project": project_name,
            "resource": resource,
            "filters": filters,
            "order": order,
            "report_name": report_name,
            "include": sorted(include),
            "summary_keys": summary_keys,
            "config_keys": config_keys,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:24]


def _encode_query_cursor(*, kind: Literal["projected", "sdk_offset"], position: str | int, fingerprint: str) -> str:
    """Encode a backend cursor or compatibility offset without exposing it."""
    payload = json.dumps(
        {"kind": kind, "position": position, "query": fingerprint},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _QUERY_CURSOR_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_query_cursor(cursor: Optional[str], fingerprint: str) -> Optional[_QueryCursor]:
    """Decode and validate a continuation before constructing a W&B client."""
    if cursor is None:
        return None
    if not cursor.startswith(_QUERY_CURSOR_PREFIX):
        raise WandBCursorValidationError("cursor is not a valid typed W&B continuation")
    encoded = cursor.removeprefix(_QUERY_CURSOR_PREFIX)
    try:
        padding = "=" * (-len(encoded) % 4)
        raw = base64.b64decode((encoded + padding).encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw)
    except (UnicodeDecodeError, UnicodeEncodeError, ValueError, json.JSONDecodeError):
        raise WandBCursorValidationError("cursor is not a valid typed W&B continuation") from None
    if not isinstance(payload, Mapping) or set(payload) != {"kind", "position", "query"}:
        raise WandBCursorValidationError("cursor is not a valid typed W&B continuation")
    kind = payload.get("kind")
    position = payload.get("position")
    if kind == "projected":
        if not isinstance(position, str) or not position:
            raise WandBCursorValidationError("cursor contains an invalid projected position")
    elif kind == "sdk_offset":
        if isinstance(position, bool) or not isinstance(position, int) or position < 0:
            raise WandBCursorValidationError("cursor contains an invalid SDK offset")
    else:
        raise WandBCursorValidationError("cursor contains an unsupported continuation kind")
    if payload.get("query") != fingerprint:
        raise WandBCursorValidationError("cursor does not match this collection query")
    return _QueryCursor(kind=kind, position=position)


def _validate_text_bound(name: str, value: str, maximum_bytes: int) -> None:
    if len(value.encode("utf-8")) > maximum_bytes:
        raise WandBQueryValidationError(f"{name} exceeds the {maximum_bytes}-byte limit")


_ORDER_RUN_FIELDS = frozenset(
    {
        "created_at",
        "createdAt",
        "heartbeat_at",
        "heartbeatAt",
        "updated_at",
        "updatedAt",
        "name",
        "displayName",
        "display_name",
        "state",
        "duration",
        "runtime",
        "group",
        "jobType",
        "job_type",
        "host",
        "username",
        "user",
        "tags",
        "sweep",
    }
)
_ORDER_KEY_PREFIXES = ("summary_metrics.", "config.")


def _validate_order_field(order: str) -> None:
    """Reject sort fields the W&B backend cannot resolve.

    An unknown ``order`` field (for example ``-summary.loss`` instead of
    ``-summary_metrics.loss``) makes the upstream runs query hang until the
    tool deadline instead of returning an error, so the field is checked here.
    """
    field = order.strip()
    if field[:1] in {"-", "+"}:
        field = field[1:]
    if field in _ORDER_RUN_FIELDS:
        return
    if any(field.startswith(prefix) and len(field) > len(prefix) for prefix in _ORDER_KEY_PREFIXES):
        return
    raise WandBQueryValidationError(
        "order must be [-|+]created_at, heartbeat_at, a run field, "
        "summary_metrics.<key>, or config.<key>; summary.<key> is not a sort field",
        field="order",
    )


def _validate_filter_shape(value: Any, *, depth: int = 0) -> None:
    if depth > _MAX_FILTER_DEPTH:
        raise WandBQueryValidationError(f"filters exceed the maximum depth of {_MAX_FILTER_DEPTH}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise WandBQueryValidationError("filters must use string keys")
            _validate_filter_shape(child, depth=depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            _validate_filter_shape(child, depth=depth + 1)
        return
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    raise WandBQueryValidationError("filters must contain finite JSON-compatible values")


def _validate_filter_bound(filters: Optional[Dict[str, Any]]) -> None:
    if filters is None:
        return
    _validate_filter_shape(filters)
    try:
        encoded = json.dumps(filters, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise WandBQueryValidationError("filters must contain finite JSON-compatible values") from None
    if len(encoded) > _MAX_TYPED_INPUT_BYTES:
        raise WandBQueryValidationError(f"filters exceed the {_MAX_TYPED_INPUT_BYTES}-byte limit")


def _validate_sdk_fallback_window(offset: int, applied_limit: int) -> None:
    page_size = min(applied_limit, MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE)
    requests = math.ceil((offset + applied_limit + 1) / max(1, page_size))
    if requests > _MAX_SDK_FALLBACK_REQUESTS:
        raise WandBCursorValidationError(
            "cursor exceeds the bounded SDK compatibility window; restart the query "
            "or use a backend that supports projected continuation"
        )


def _json_safe(
    value: Any,
    *,
    _depth: int = 0,
    _seen: Optional[set[int]] = None,
) -> Any:
    """Convert SDK values into deterministic JSON-compatible values."""
    if _depth >= _JSON_MAX_DEPTH:
        return {"_truncated": "max_depth"}
    if value is None or isinstance(value, (int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value if len(value) <= _JSON_MAX_STRING_CHARS else value[:_JSON_MAX_STRING_CHARS] + "…"
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    seen = _seen if _seen is not None else set()
    value_id = id(value)
    if value_id in seen:
        return {"_truncated": "cycle"}
    seen.add(value_id)
    try:
        if isinstance(value, Mapping):
            result = {
                str(key): _json_safe(item, _depth=_depth + 1, _seen=seen)
                for key, item in islice(value.items(), _JSON_MAX_MAPPING_KEYS)
            }
            try:
                mapping_length = len(value)
            except TypeError:
                mapping_length = len(result)
            if mapping_length > _JSON_MAX_MAPPING_KEYS:
                result["_truncated_keys"] = mapping_length - _JSON_MAX_MAPPING_KEYS
            return result
        # W&B 0.28 HTTPSummary is a bounded dict-like public SDK object but is
        # not a collections.abc.Mapping. Inspect methods on the type so its
        # __getattr__ does not turn probes such as ``value.item`` into KeyError.
        items_method = getattr(type(value), "items", None)
        if callable(items_method):
            try:
                pairs = list(islice(items_method(value), _JSON_MAX_MAPPING_KEYS + 1))
            except (KeyError, TypeError, ValueError, OverflowError):
                pairs = []
            if pairs:
                result = {
                    str(key): _json_safe(item, _depth=_depth + 1, _seen=seen)
                    for key, item in pairs[:_JSON_MAX_MAPPING_KEYS]
                }
                if len(pairs) > _JSON_MAX_MAPPING_KEYS:
                    result["_truncated_keys"] = len(pairs) - _JSON_MAX_MAPPING_KEYS
                return result
        try:
            scalar_item = getattr(type(value), "item", None)
            if callable(scalar_item):
                return _json_safe(scalar_item(value), _depth=_depth + 1, _seen=seen)
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        if isinstance(value, (list, tuple, set, frozenset)):
            values = list(islice(iter(value), _JSON_MAX_LIST_ITEMS + 1))
            result = [_json_safe(item, _depth=_depth + 1, _seen=seen) for item in values[:_JSON_MAX_LIST_ITEMS]]
            if len(values) > _JSON_MAX_LIST_ITEMS:
                try:
                    omitted = len(value) - _JSON_MAX_LIST_ITEMS
                except TypeError:
                    omitted = 1
                result.append({"_truncated_items": omitted})
            return result
        try:
            mapping = dict(value)
        except (TypeError, ValueError):
            rendered = str(value)
            return rendered if len(rendered) <= _JSON_MAX_STRING_CHARS else rendered[:_JSON_MAX_STRING_CHARS] + "…"
        return _json_safe(mapping, _depth=_depth + 1, _seen=seen)
    finally:
        seen.discard(value_id)


def _serialize_user(user: Any, *, include_email: bool = True) -> Any:
    if user is None or isinstance(user, (str, int, float, bool)):
        return _json_safe(user)
    if isinstance(user, Mapping):
        data: dict[str, Any] = {
            "username": user.get("username"),
            "name": user.get("name"),
        }
        if include_email:
            data["email"] = user.get("email")
        return {key: _json_safe(value) for key, value in data.items() if value is not None}
    data = {
        "username": getattr(user, "username", None),
        "name": getattr(user, "name", None),
    }
    if include_email:
        data["email"] = getattr(user, "email", None)
    return {key: _json_safe(value) for key, value in data.items() if value is not None}


def _serialize_project(project: Any) -> Dict[str, Any]:
    entity = getattr(project, "entity", None)
    name = getattr(project, "name", None)
    return {
        "id": _json_safe(getattr(project, "id", None)),
        "name": _json_safe(name),
        "entity": _json_safe(entity),
        "description": _json_safe(getattr(project, "description", None)),
        "visibility": _json_safe(getattr(project, "visibility", None)),
        "created_at": _json_safe(getattr(project, "created_at", None)),
        "updated_at": _json_safe(getattr(project, "updated_at", None)),
        "tags": _json_safe(getattr(project, "tags", [])),
        "url": publicize_wandb_url(
            getattr(project, "url", None),
            fallback_segments=(entity, name),
        ),
    }


def _serialize_sweep(sweep: Any, include: frozenset[str]) -> Dict[str, Any]:
    entity = getattr(sweep, "entity", None)
    project = getattr(sweep, "project", None)
    sweep_id = getattr(sweep, "id", None) or getattr(sweep, "name", None)
    result = {
        "id": _json_safe(getattr(sweep, "id", None)),
        "name": _json_safe(getattr(sweep, "name", None)),
        "state": _json_safe(getattr(sweep, "state", None)),
        "method": _json_safe(getattr(sweep, "method", None)),
        "description": _json_safe(getattr(sweep, "description", None)),
        "entity": _json_safe(entity),
        "project": _json_safe(project),
        "expected_run_count": _json_safe(getattr(sweep, "expected_run_count", None)),
        "run_count": _json_safe(getattr(sweep, "run_count", None)),
        "created_at": _json_safe(getattr(sweep, "created_at", None)),
        "updated_at": _json_safe(getattr(sweep, "updated_at", None)),
        "url": publicize_wandb_url(
            getattr(sweep, "url", None),
            fallback_segments=(entity, project, "sweeps", sweep_id),
        ),
    }
    if "config" in include:
        result["config"] = _json_safe(getattr(sweep, "config", {}))
    return result


def _serialize_sweep_reference(sweep: Any, *, entity: Any, project: Any) -> Dict[str, Any]:
    sweep_id = getattr(sweep, "id", None) or getattr(sweep, "name", None)
    return {
        "id": _json_safe(sweep_id),
        "name": _json_safe(sweep_id),
        "entity": _json_safe(entity),
        "project": _json_safe(project),
        "url": public_wandb_url(entity, project, "sweeps", sweep_id),
    }


def _select_mapping_values(value: Any, keys: Optional[List[str]]) -> Dict[str, Any]:
    if not value:
        return {}
    if keys is None:
        return _json_safe(value)
    try:
        mapping = dict(value)
    except (TypeError, ValueError):
        return {}
    return {key: _json_safe(mapping[key]) for key in keys if key in mapping}


def _serialize_summary(run: Any, summary_keys: Optional[List[str]]) -> Dict[str, Any]:
    summary = getattr(run, "summary", None)
    return _select_mapping_values(summary, summary_keys)


def _select_config_values(value: Any, keys: Optional[List[str]]) -> tuple[Dict[str, Any], list[str]]:
    if keys is None:
        return _json_safe(value or {}), []
    try:
        mapping = dict(value or {})
    except (TypeError, ValueError):
        return {}, list(keys)
    selected: dict[str, Any] = {}
    missing: list[str] = []
    for key in keys:
        if key in mapping:
            selected[key] = _json_safe(mapping[key])
            continue
        current: Any = mapping
        found = True
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                found = False
                break
            current = current[part]
        if found:
            selected[key] = _json_safe(current)
        else:
            missing.append(key)
    return selected, missing


def _serialize_run(
    run: Any,
    include: frozenset[str],
    *,
    summary_keys: Optional[List[str]] = None,
    config_keys: Optional[List[str]] = None,
    include_summary: bool = False,
) -> Dict[str, Any]:
    entity = getattr(run, "entity", None)
    project = getattr(run, "project", None)
    run_id = getattr(run, "id", None)
    result = {
        "id": _json_safe(run_id),
        "display_name": _json_safe(getattr(run, "name", None) or run_id),
        "state": _json_safe(getattr(run, "state", None)),
        "entity": _json_safe(entity),
        "project": _json_safe(project),
        "url": publicize_wandb_url(
            getattr(run, "url", None),
            fallback_segments=(entity, project, "runs", run_id),
        ),
        "created_at": _json_safe(getattr(run, "created_at", None)),
        "heartbeat_at": _json_safe(getattr(run, "heartbeat_at", None)),
        "duration": _json_safe(getattr(run, "duration", None)),
        "history_line_count": _json_safe(getattr(run, "history_line_count", None)),
        "group": _json_safe(getattr(run, "group", None)),
        "job_type": _json_safe(getattr(run, "job_type", None)),
        "tags": _json_safe(getattr(run, "tags", None) or []),
        "user": _serialize_user(getattr(run, "user", None), include_email=False),
    }
    if include_summary:
        result["summary"] = _serialize_summary(run, summary_keys)
        if summary_keys:
            summary = getattr(run, "summary", None)
            try:
                summary_mapping = dict(summary or {})
            except (TypeError, ValueError):
                summary_mapping = {}
            missing = [key for key in summary_keys if key not in summary_mapping]
            if missing:
                result["missing_summary_keys"] = missing
    if "config" in include:
        config = getattr(run, "config", {})
        selected_config, missing = _select_config_values(config, config_keys)
        result["config"] = selected_config
        if missing:
            result["missing_config_keys"] = missing
    if "system_metrics" in include:
        result["system_metrics"] = _json_safe(getattr(run, "system_metrics", {}))
    if "sweep" in include:
        sweep = getattr(run, "sweep", None)
        result["sweep"] = (
            None
            if sweep is None
            else _serialize_sweep_reference(
                sweep,
                entity=entity,
                project=project,
            )
        )
    return result


def _serialize_report(report: Any, include: frozenset[str]) -> Dict[str, Any]:
    result = {
        "id": _json_safe(getattr(report, "id", None)),
        "name": _json_safe(getattr(report, "name", None)),
        "display_name": _json_safe(getattr(report, "display_name", None)),
        "description": _json_safe(getattr(report, "description", None)),
        "user": _serialize_user(getattr(report, "user", None)),
        "created_at": _json_safe(getattr(report, "created_at", None)),
        "updated_at": _json_safe(getattr(report, "updated_at", None)),
        "url": publicize_wandb_url(getattr(report, "url", None)),
    }
    if "spec" in include:
        result["spec"] = _json_safe(getattr(report, "spec", {}))
    return result


def _estimate_tokens(payload: Dict[str, Any]) -> int:
    """Exact token count with a conservative tokenizer-failure fallback."""
    serialized = json.dumps(payload, default=str, ensure_ascii=False, allow_nan=False)
    return count_tokens_conservative(serialized)


def _fit_collection_to_budget(
    payload: Dict[str, Any], cursor_at: Callable[[int], str | None] | None = None
) -> Dict[str, Any]:
    original_has_more = bool(payload["has_more"])
    original_exhaustive = bool(payload["project_exhaustive"])
    omitted_fields: set[str] = set()
    # Keep the requested fields by ending the page at an actual consumed edge.
    if cursor_at and _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        rows = payload["items"]
        count = len(rows)
        while count > 1:
            count //= 2
            end = cursor_at(count)
            if not end:
                continue
            page = dict(
                payload,
                items=rows[:count],
                returned_count=count,
                count=count,
                has_more=True,
                next_cursor=end,
                project_exhaustive=False,
                truncated=True,
                truncation={
                    "applied": True,
                    "reason": "response_token_budget",
                    "omitted_fields": [],
                    "dropped_items": 0,
                },
            )
            if _estimate_tokens(page) <= MAX_RESPONSE_TOKENS:
                return page
    if _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        for field in _OPTIONAL_RESPONSE_FIELDS:
            removed = False
            for item in payload["items"]:
                if field in item:
                    item.pop(field)
                    removed = True
            if removed:
                omitted_fields.add(field)
            if _estimate_tokens(payload) <= MAX_RESPONSE_TOKENS:
                break

    if omitted_fields:
        payload["returned_count"] = len(payload["items"])
        payload["count"] = len(payload["items"])
        payload["has_more"] = original_has_more
        payload["project_exhaustive"] = original_exhaustive
        payload["truncated"] = True
        payload["truncation"] = {
            "applied": True,
            "reason": "response_token_budget",
            "omitted_fields": sorted(omitted_fields),
            "dropped_items": 0,
        }
    if _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        return structured_error(
            "response_too_large",
            "The W&B collection metadata exceeded the response budget; request a smaller limit, then follow next_cursor",
            source=payload.get("source", "wandb_sdk"),
            resource=payload.get("resource"),
        )
    return payload


def _fit_single_to_budget(payload: Dict[str, Any]) -> Dict[str, Any]:
    omitted_fields: list[str] = []
    if _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        for field in (*_OPTIONAL_RESPONSE_FIELDS, "summary"):
            if field in payload["item"]:
                payload["item"].pop(field)
                omitted_fields.append(field)
            if _estimate_tokens(payload) <= MAX_RESPONSE_TOKENS:
                break
    if omitted_fields:
        payload["truncated"] = True
        payload["truncation"] = {
            "applied": True,
            "reason": "response_token_budget",
            "omitted_fields": omitted_fields,
            "dropped_items": 0,
        }
    if _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        identity_fields = ("id", "name", "display_name", "state", "entity", "project", "url")
        payload["item"] = {key: payload["item"][key] for key in identity_fields if key in payload["item"]}
        payload["truncated"] = True
        payload["truncation"] = {
            "applied": True,
            "reason": "response_token_budget",
            "omitted_fields": ["non_identity_fields"],
            "dropped_items": 0,
        }
    if _estimate_tokens(payload) > MAX_RESPONSE_TOKENS:
        return structured_error(
            "response_too_large",
            "The W&B resource metadata exceeded the response budget; request fewer summary_keys/config_keys and omit full include fields",
            source=payload.get("source", "wandb_sdk"),
            resource=payload.get("resource"),
        )
    return payload


def _validate_request(
    entity_name: str,
    project_name: str,
    resource: str,
    run_id: Optional[str],
    sweep_id: Optional[str],
    report_name: Optional[str],
    filters: Optional[Dict[str, Any]],
    order: str,
    limit: int,
    include: Optional[List[str]],
    summary_keys: Optional[List[str]],
    config_keys: Optional[List[str]],
    response_mode: str,
    cursor: Optional[str],
) -> frozenset[str]:
    if not isinstance(entity_name, str) or not entity_name.strip():
        raise WandBQueryValidationError("entity_name must be a non-empty string")
    if not isinstance(project_name, str) or not project_name.strip():
        raise WandBQueryValidationError("project_name must be a non-empty string")
    _validate_text_bound("entity_name", entity_name, _MAX_IDENTIFIER_BYTES)
    _validate_text_bound("project_name", project_name, _MAX_IDENTIFIER_BYTES)
    if (
        not isinstance(resource, str)
        or len(resource.encode("utf-8")) > _MAX_ENUM_BYTES
        or resource not in _INCLUDE_FIELDS
    ):
        raise WandBQueryValidationError("unsupported resource")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise WandBQueryValidationError("limit must be a positive integer", field="limit")
    if filters is not None and not isinstance(filters, dict):
        raise WandBQueryValidationError("filters must be a dictionary")
    _validate_filter_bound(filters)
    if filters is not None and resource != "runs":
        raise WandBQueryValidationError("filters are supported only for resource='runs'")
    if resource != "runs" and order != "-created_at":
        raise WandBQueryValidationError("order is supported only for resource='runs'")
    if resource == "run" and (not isinstance(run_id, str) or not run_id.strip()):
        raise WandBQueryValidationError("run_id is required for resource='run'", field="run_id", code="missing")
    if resource != "run" and run_id is not None:
        raise WandBQueryValidationError("run_id is supported only for resource='run'")
    if run_id is not None:
        _validate_text_bound("run_id", run_id, _MAX_IDENTIFIER_BYTES)
    if resource == "sweep" and (not isinstance(sweep_id, str) or not sweep_id.strip()):
        raise WandBQueryValidationError("sweep_id is required for resource='sweep'", field="sweep_id", code="missing")
    if resource != "sweep" and sweep_id is not None:
        raise WandBQueryValidationError("sweep_id is supported only for resource='sweep'")
    if sweep_id is not None:
        _validate_text_bound("sweep_id", sweep_id, _MAX_IDENTIFIER_BYTES)
    if resource != "reports" and report_name is not None:
        raise WandBQueryValidationError("report_name is supported only for resource='reports'")
    if report_name is not None:
        if not isinstance(report_name, str) or not report_name.strip():
            raise WandBQueryValidationError("report_name must be a non-empty string")
        _validate_text_bound("report_name", report_name, _MAX_IDENTIFIER_BYTES)
    if not isinstance(order, str) or not order.strip():
        raise WandBQueryValidationError("order must be a non-empty string")
    _validate_text_bound("order", order, _MAX_IDENTIFIER_BYTES)
    _validate_order_field(order)
    if not isinstance(response_mode, str) or response_mode not in {"items", "count"}:
        raise WandBQueryValidationError("response_mode must be 'items' or 'count'")
    if response_mode == "count" and resource != "runs":
        raise WandBQueryValidationError("response_mode='count' is supported only for resource='runs'")
    if cursor is not None and (not isinstance(cursor, str) or not cursor.strip()):
        raise WandBCursorValidationError("cursor must be a non-empty string")
    if cursor is not None:
        if len(cursor.encode("utf-8")) > _MAX_CURSOR_BYTES:
            raise WandBCursorValidationError(f"cursor exceeds the {_MAX_CURSOR_BYTES}-byte limit")
    if cursor is not None and resource not in {"runs", "sweeps", "reports"}:
        raise WandBCursorValidationError("cursor is supported only for collection resources")
    if cursor is not None and response_mode != "items":
        raise WandBCursorValidationError("cursor is not supported with response_mode='count'")
    if include is not None and (
        not isinstance(include, list)
        or len(include) > 20
        or not all(
            isinstance(item, str) and bool(item.strip()) and len(item.encode("utf-8")) <= _MAX_ENUM_BYTES
            for item in include
        )
    ):
        raise WandBQueryValidationError(
            f"include must contain at most 20 non-empty strings of at most {_MAX_ENUM_BYTES} bytes"
        )
    if summary_keys is not None and (
        not isinstance(summary_keys, list)
        or not summary_keys
        or len(summary_keys) > MCP_MAX_HISTORY_KEYS
        or not all(isinstance(item, str) and item.strip() for item in summary_keys)
    ):
        raise WandBQueryValidationError(f"summary_keys must contain 1-{MCP_MAX_HISTORY_KEYS} non-empty strings")
    for key in summary_keys or ():
        _validate_text_bound("summary_keys item", key, _MAX_IDENTIFIER_BYTES)
    if summary_keys is not None and resource not in {"run", "runs"}:
        raise WandBQueryValidationError("summary_keys are supported only for resource='run' or resource='runs'")
    if config_keys is not None and (
        not isinstance(config_keys, list)
        or not config_keys
        or len(config_keys) > MCP_MAX_HISTORY_KEYS
        or not all(isinstance(item, str) and item.strip() for item in config_keys)
    ):
        raise WandBQueryValidationError(f"config_keys must contain 1-{MCP_MAX_HISTORY_KEYS} non-empty strings")
    for key in config_keys or ():
        _validate_text_bound("config_keys item", key, _MAX_IDENTIFIER_BYTES)
    if config_keys is not None and resource not in {"run", "runs"}:
        raise WandBQueryValidationError("config_keys are supported only for resource='run' or resource='runs'")
    if response_mode == "count" and (include or summary_keys or config_keys):
        raise WandBQueryValidationError("response_mode='count' does not accept include, summary_keys, or config_keys")

    requested = frozenset(include or [])
    if summary_keys is not None:
        requested = requested | {"summary"}
    if config_keys is not None:
        requested = requested | {"config"}
    unsupported = requested - _INCLUDE_FIELDS[resource]
    if unsupported:
        allowed = sorted(_INCLUDE_FIELDS[resource])
        raise WandBQueryValidationError(f"unsupported include value for this resource; allowed values: {allowed}")
    full_detail_limit = MCP_MAX_FULL_DETAIL_ITEMS
    if resource in {"runs", "sweeps", "reports"} and limit > full_detail_limit:
        untargeted_summary = "summary" in requested and summary_keys is None
        untargeted_config = "config" in requested and config_keys is None
        unbounded_details = requested & {"system_metrics", "spec"}
        if untargeted_summary or untargeted_config or unbounded_details:
            raise WandBQueryValidationError(
                f"{MCP_WORKLOAD_PROFILE} collection details require "
                f"limit<={full_detail_limit}; use summary_keys/config_keys for projected run fields"
            )
    return requested


def _collection_envelope(
    resource: str,
    entity_name: str,
    project_name: str,
    items: List[Dict[str, Any]],
    requested_limit: int,
    applied_limit: int,
    has_more: bool,
    total_count: Optional[int],
    *,
    cursor: Optional[str] = None,
    next_cursor: Optional[str] = None,
    source: str = "wandb_sdk",
    compatibility_caveat: Optional[str] = None,
    cursor_at: Callable[[int], str | None] | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "source": source,
        "resource": resource,
        "entity": entity_name,
        "project": project_name,
        "items": items,
        "returned_count": len(items),
        "count": len(items),
        "total_count": total_count,
        "has_more": has_more,
        "requested_limit": requested_limit,
        "limit": applied_limit,
        "limit_clamped": requested_limit != applied_limit,
        "next_cursor": next_cursor if has_more else None,
        "project_exhaustive": cursor is None and not has_more,
        "truncated": has_more,
        "truncation": (
            {"applied": True, "reason": "collection_limit", "omitted_fields": [], "dropped_items": 0}
            if has_more
            else {"applied": False}
        ),
    }
    if compatibility_caveat:
        payload["compatibility_caveat"] = compatibility_caveat
    return _fit_collection_to_budget(payload, cursor_at)


def _single_envelope(
    resource: str,
    entity_name: str,
    project_name: str,
    item: Dict[str, Any],
    *,
    source: str = "wandb_sdk",
    compatibility_caveat: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "source": source,
        "resource": resource,
        "entity": entity_name,
        "project": project_name,
        "item": item,
        "truncated": False,
        "truncation": {"applied": False},
    }
    if compatibility_caveat:
        payload["compatibility_caveat"] = compatibility_caveat
    return _fit_single_to_budget(payload)


def _collection_total_count(collection: Any) -> Optional[int]:
    try:
        return len(collection)
    except (TypeError, AttributeError, NotImplementedError):
        return None


def _decorate_projected_run(item: Dict[str, Any]) -> Dict[str, Any]:
    run_id = item.get("id")
    if run_id:
        item["url"] = public_wandb_url(item.get("entity"), item.get("project"), "runs", run_id)
    sweep = item.get("sweep")
    if isinstance(sweep, dict) and sweep.get("id"):
        sweep["url"] = public_wandb_url(
            item.get("entity"),
            item.get("project"),
            "sweeps",
            sweep["id"],
        )
    return _json_safe(item)


def _decorate_projected_project(
    item: Dict[str, Any],
    entity_name: str,
    project_name: str,
) -> Dict[str, Any]:
    item["url"] = public_wandb_url(entity_name, project_name)
    return _json_safe(item)


def _decorate_projected_sweep(item: Dict[str, Any]) -> Dict[str, Any]:
    sweep_id = item.get("id")
    if sweep_id:
        item["url"] = public_wandb_url(item.get("entity"), item.get("project"), "sweeps", sweep_id)
    return _json_safe(item)


def _decorate_projected_report(
    item: Dict[str, Any],
    entity_name: str,
    project_name: str,
) -> Dict[str, Any]:
    display_name = item.get("display_name")
    report_id = item.get("id")
    if display_name and report_id:
        slug = re.sub(r"-+", "-", re.sub(r"\W", "-", str(display_name))).strip("-")
        report_path = f"{slug}--{str(report_id).replace('=', '')}"
        item["url"] = public_wandb_url(entity_name, project_name, "reports", report_path)
    return _json_safe(item)


def _sdk_error_result(
    exc: Exception,
    *,
    resource: str,
    entity_name: str,
    project_name: str,
) -> Dict[str, Any]:
    record_exception_diagnostics(exc)
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None) or getattr(response, "status", None)
    retry_after = None
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    common = {
        "source": "wandb_sdk",
        "resource": resource,
        "entity": entity_name,
        "project": project_name,
    }
    if isinstance(exc, GraphQLResponseTooLarge):
        return structured_error(
            "response_too_large",
            "The bounded W&B response was too large; lower limit and select fewer summary_keys/config_keys; follow next_cursor for further pages",
            **common,
        )
    if status == 401 or "unauth" in name or "invalid api key" in message or "no w&b api key" in message:
        return structured_error("authentication_failed", "W&B authentication failed", **common)
    if status == 403 or "permission" in message or "forbidden" in message:
        return structured_error("permission_denied", "W&B denied access to this resource", **common)
    if status == 404 or "not found" in message or "could not find" in message:
        return structured_error("resource_not_found", "The requested W&B resource was not found", **common)
    if status == 429 or status == 503 or "rate limit" in message or "overload" in message:
        try:
            retry_after_ms = max(1_000, min(60_000, int(float(retry_after or 1) * 1_000)))
        except (TypeError, ValueError):
            retry_after_ms = 1_000
        return structured_error(
            "server_busy",
            "W&B is temporarily busy; retry this bounded request",
            retryable=True,
            retry_after_ms=retry_after_ms,
            **common,
        )
    if "timeout" in name or "timed out" in message:
        return structured_error(
            "upstream_timeout",
            "The bounded W&B request timed out",
            retryable=True,
            **common,
        )
    return structured_error(
        "sdk_query_failed",
        f"W&B query failed ({type(exc).__name__})",
        **common,
    )


def query_wandb(
    entity_name: str,
    project_name: str,
    resource: WandBResource,
    run_id: Optional[str] = None,
    sweep_id: Optional[str] = None,
    report_name: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    order: str = "-created_at",
    limit: int = 50,
    include: Optional[List[str]] = None,
    summary_keys: Optional[List[str]] = None,
    config_keys: Optional[List[str]] = None,
    response_mode: WandBResponseMode = "items",
    cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a structured, bounded W&B read."""
    try:
        include_fields = _validate_request(
            entity_name,
            project_name,
            resource,
            run_id,
            sweep_id,
            report_name,
            filters,
            order,
            limit,
            include,
            summary_keys,
            config_keys,
            response_mode,
            cursor,
        )
        cursor_fingerprint = _collection_cursor_fingerprint(
            entity_name=entity_name,
            project_name=project_name,
            resource=resource,
            filters=filters,
            order=order,
            report_name=report_name,
            include=include_fields,
            summary_keys=summary_keys,
            config_keys=config_keys,
        )
        continuation = _decode_query_cursor(cursor, cursor_fingerprint)
        projected_cursor = (
            str(continuation.position) if continuation is not None and continuation.kind == "projected" else None
        )
        sdk_fallback_offset = (
            int(continuation.position) if continuation is not None and continuation.kind == "sdk_offset" else None
        )
        if (
            projected_cursor is not None
            and is_projected_report_cursor(projected_cursor)
            and (resource != "reports" or report_name is None)
        ):
            raise WandBCursorValidationError(
                "filtered report cursor requires resource='reports' and the original report_name"
            )
        if projected_cursor is not None and resource == "reports" and report_name is not None:
            try:
                validate_projected_report_cursor(
                    projected_cursor,
                    entity=entity_name,
                    project=project_name,
                    report_name=report_name,
                    include_spec="spec" in include_fields,
                )
            except ProjectedReportCursorError as exc:
                raise WandBCursorValidationError(str(exc)) from None
        if sdk_fallback_offset is not None and (
            resource == "sweeps" or (resource == "reports" and "spec" not in include_fields)
        ):
            raise WandBCursorValidationError("cursor continuation kind is not supported for this collection query")
    except WandBCursorValidationError as exc:
        record_exception_diagnostics(exc)
        safe_resource = resource if isinstance(resource, str) and resource in _INCLUDE_FIELDS else "unknown"
        return structured_error("invalid_cursor", str(exc), source="wandb_sdk", resource=safe_resource)
    except WandBQueryValidationError as exc:
        record_exception_diagnostics(exc)
        safe_resource = resource if isinstance(resource, str) and resource in _INCLUDE_FIELDS else "unknown"
        return structured_error("invalid_request", str(exc), source="wandb_sdk", resource=safe_resource)

    requested_limit = limit
    applied_limit = min(limit, MCP_MAX_WANDB_QUERY_ITEMS)
    try:
        if sdk_fallback_offset is not None:
            _validate_sdk_fallback_window(sdk_fallback_offset, applied_limit)
    except WandBCursorValidationError as exc:
        record_exception_diagnostics(exc)
        return structured_error("invalid_cursor", str(exc), source="wandb_sdk", resource=resource)
    path = f"{entity_name}/{project_name}"

    with track_tool_execution(
        "query_wandb",
        None,
        {
            "entity_name": entity_name,
            "project_name": project_name,
            "resource": resource,
            "limit": applied_limit,
            "response_mode": response_mode,
            "projected_summary_keys": len(summary_keys or []),
            "projected_config_keys": len(config_keys or []),
            "continued": cursor is not None,
        },
        mcp_tool_name="query_wandb_tool",
    ) as ctx:
        try:
            api = WandBApiManager.get_api()
            if resource == "project":
                try:
                    item = fetch_project_metadata(
                        api,
                        entity=entity_name,
                        project=project_name,
                    )
                except SelectiveReadUnavailable as exc:
                    project = api.project(project_name, entity=entity_name)
                    with _SDK_RUN_CACHE_LOCK:
                        flush = getattr(api, "flush", None)
                        if callable(flush):
                            flush()
                        runs = api.runs(
                            path,
                            per_page=1,
                            include_sweeps=False,
                            lazy=True,
                        )
                    item = _serialize_project(project)
                    item["run_count"] = _collection_total_count(runs)
                    count_caveat = (
                        "the exact run count came from the bounded public-SDK count path"
                        if item["run_count"] is not None
                        else "the public-SDK fallback could not expose an exact run count"
                    )
                    return _single_envelope(
                        resource,
                        entity_name,
                        project_name,
                        item,
                        compatibility_caveat=(
                            f"{exc}; used bounded public-SDK project metadata; {count_caveat}; "
                            "description may be unavailable because the public SDK does not expose it"
                        ),
                    )
                return _single_envelope(
                    resource,
                    entity_name,
                    project_name,
                    _decorate_projected_project(item, entity_name, project_name),
                    source="wandb_selective_read",
                )

            if resource == "run":
                use_projection = bool(summary_keys or config_keys) and not (
                    include_fields & {"system_metrics", "sweep"} or ("config" in include_fields and config_keys is None)
                )
                if use_projection:
                    try:
                        item = fetch_projected_run(
                            api,
                            entity=entity_name,
                            project=project_name,
                            run_id=str(run_id),
                            summary_keys=summary_keys if summary_keys is not None else None,
                            config_keys=config_keys or (),
                        )
                    except SelectiveReadUnavailable as exc:
                        run = api.run(f"{path}/{run_id}")
                        return _single_envelope(
                            resource,
                            entity_name,
                            project_name,
                            _serialize_run(
                                run,
                                include_fields,
                                summary_keys=summary_keys,
                                config_keys=config_keys,
                                include_summary=True,
                            ),
                            compatibility_caveat=(
                                f"{exc}; used one bounded full SDK run because projected fields were unavailable"
                            ),
                        )
                    if item is None:
                        raise ValueError(f"run not found: {run_id}")
                    return _single_envelope(
                        resource,
                        entity_name,
                        project_name,
                        _decorate_projected_run(item),
                        source="wandb_selective_read",
                    )
                run = api.run(f"{path}/{run_id}")
                return _single_envelope(
                    resource,
                    entity_name,
                    project_name,
                    _serialize_run(
                        run,
                        include_fields,
                        summary_keys=summary_keys,
                        config_keys=config_keys,
                        include_summary=True,
                    ),
                )

            if resource == "runs":
                if response_mode == "count":
                    with _SDK_RUN_CACHE_LOCK:
                        flush = getattr(api, "flush", None)
                        if callable(flush):
                            flush()
                        runs = api.runs(
                            path,
                            filters=filters,
                            order=order,
                            per_page=1,
                            include_sweeps=False,
                            lazy=True,
                        )
                    total_count = len(runs)
                    return {
                        "source": "wandb_sdk",
                        "resource": resource,
                        "entity": entity_name,
                        "project": project_name,
                        "response_mode": "count",
                        "total_count": total_count,
                        "project_exhaustive": True,
                    }

                use_projection = sdk_fallback_offset is None
                if use_projection:
                    try:
                        projected = fetch_projected_runs(
                            api,
                            entity=entity_name,
                            project=project_name,
                            filters=filters,
                            order=order,
                            limit=applied_limit,
                            page_size=MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE,
                            summary_keys=summary_keys if summary_keys is not None else None,
                            config_keys=config_keys if config_keys is not None else None,
                            include_summary="summary" in include_fields,
                            include_config="config" in include_fields,
                            include_sweep="sweep" in include_fields,
                            include_system_metrics="system_metrics" in include_fields,
                            cursor=projected_cursor,
                        )
                    except SelectiveReadUnavailable as exc:
                        if cursor is not None:
                            return structured_error(
                                "selective_read_unavailable",
                                (
                                    f"{exc}; this backend cannot project selected fields and the requested "
                                    "continuation or detail shape cannot be reproduced safely with the SDK fallback"
                                ),
                                source="wandb_sdk",
                                resource=resource,
                            )
                        if "sweep" in include_fields:
                            return structured_error(
                                "selective_read_unavailable",
                                f"{exc}; the SDK fallback would load one sweep per run",
                                source="wandb_sdk",
                                resource=resource,
                            )
                        if include_fields and applied_limit > MCP_MAX_FULL_DETAIL_ITEMS:
                            return structured_error(
                                "selective_read_unavailable",
                                (
                                    f"{exc}; the requested detail shape exceeds the bounded "
                                    "public-SDK compatibility window"
                                ),
                                source="wandb_sdk",
                                resource=resource,
                            )
                        compatibility_caveat = f"{exc}; used a bounded public-SDK compatibility page"
                    else:
                        return _collection_envelope(
                            resource,
                            entity_name,
                            project_name,
                            [_decorate_projected_run(item) for item in projected.items],
                            requested_limit,
                            applied_limit,
                            projected.has_more,
                            projected.total_count,
                            cursor=cursor,
                            next_cursor=(
                                _encode_query_cursor(
                                    kind="projected",
                                    position=projected.next_cursor,
                                    fingerprint=cursor_fingerprint,
                                )
                                if projected.next_cursor is not None
                                else None
                            ),
                            source="wandb_selective_read",
                            cursor_at=lambda count: _encode_query_cursor(
                                kind="projected",
                                position=projected.item_cursors[count - 1],
                                fingerprint=cursor_fingerprint,
                            )
                            if count <= len(projected.item_cursors) and projected.item_cursors[count - 1]
                            else None,
                        )
                else:
                    compatibility_caveat = "continued a bounded public-SDK compatibility page"

                offset = sdk_fallback_offset or 0
                with _SDK_RUN_CACHE_LOCK:
                    flush = getattr(api, "flush", None)
                    if callable(flush):
                        flush()
                    runs = api.runs(
                        path,
                        filters=filters,
                        order=order,
                        per_page=min(applied_limit, MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE),
                        include_sweeps=False,
                        lazy=not bool(include_fields & {"summary", "config", "system_metrics"}),
                    )
                total_count = _collection_total_count(runs)
                lookahead = 0 if total_count is not None else 1
                page = list(islice(runs, offset, offset + applied_limit + lookahead))
                items_page = page[:applied_limit]
                has_more = len(page) > applied_limit or bool(
                    total_count is not None and total_count > offset + len(items_page)
                )
                if total_count is None:
                    try:
                        has_more = has_more or bool(runs.more)
                    except (AttributeError, TypeError, ValueError):
                        # We requested one lookahead item from this iterator; if
                        # none arrived, the fallback collection is exhausted.
                        pass
                items = [
                    _serialize_run(
                        run,
                        include_fields,
                        summary_keys=summary_keys,
                        config_keys=config_keys,
                        include_summary="summary" in include_fields,
                    )
                    for run in items_page
                ]
                if total_count is None and not has_more:
                    total_count = offset + len(items)
                return _collection_envelope(
                    resource,
                    entity_name,
                    project_name,
                    items,
                    requested_limit,
                    applied_limit,
                    has_more,
                    total_count,
                    cursor=cursor,
                    next_cursor=(
                        _encode_query_cursor(
                            kind="sdk_offset",
                            position=offset + len(items),
                            fingerprint=cursor_fingerprint,
                        )
                        if has_more
                        else None
                    ),
                    cursor_at=lambda count: _encode_query_cursor(
                        kind="sdk_offset",
                        position=offset + count,
                        fingerprint=cursor_fingerprint,
                    ),
                    compatibility_caveat=compatibility_caveat,
                )

            if resource == "sweep":
                sweep = api.sweep(f"{path}/{sweep_id}")
                return _single_envelope(resource, entity_name, project_name, _serialize_sweep(sweep, include_fields))

            if resource == "sweeps":
                try:
                    sweeps = fetch_projected_sweeps(
                        api,
                        entity=entity_name,
                        project=project_name,
                        limit=applied_limit,
                        page_size=MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE,
                        include_config="config" in include_fields,
                        cursor=projected_cursor,
                    )
                except SelectiveReadUnavailable as exc:
                    return structured_error(
                        "selective_read_unavailable",
                        f"{exc}; the public SDK would load each sweep individually",
                        source="wandb_sdk",
                        resource=resource,
                    )
                return _collection_envelope(
                    resource,
                    entity_name,
                    project_name,
                    [_decorate_projected_sweep(item) for item in sweeps.items],
                    requested_limit,
                    applied_limit,
                    sweeps.has_more,
                    sweeps.total_count,
                    cursor=cursor,
                    next_cursor=(
                        _encode_query_cursor(
                            kind="projected",
                            position=sweeps.next_cursor,
                            fingerprint=cursor_fingerprint,
                        )
                        if sweeps.next_cursor is not None
                        else None
                    ),
                    source="wandb_selective_read",
                )

            try:
                if sdk_fallback_offset is not None:
                    raise SelectiveReadUnavailable("continuing bounded SDK fallback")
                reports = fetch_projected_reports(
                    api,
                    entity=entity_name,
                    project=project_name,
                    report_name=report_name,
                    limit=applied_limit,
                    page_size=MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE,
                    include_spec="spec" in include_fields,
                    cursor=projected_cursor,
                )
            except SelectiveReadUnavailable as exc:
                if "spec" not in include_fields:
                    return structured_error(
                        "selective_read_unavailable",
                        f"{exc}; the public SDK would download every report spec",
                        source="wandb_sdk",
                        resource=resource,
                    )
                if cursor is not None and sdk_fallback_offset is None:
                    return structured_error(
                        "selective_read_unavailable",
                        f"{exc}; a native continuation cannot be reproduced safely by the public SDK",
                        source="wandb_sdk",
                        resource=resource,
                    )
                if applied_limit > MCP_MAX_FULL_DETAIL_ITEMS:
                    return structured_error(
                        "selective_read_unavailable",
                        f"{exc}; report spec fallback is limited to {MCP_MAX_FULL_DETAIL_ITEMS} items",
                        source="wandb_sdk",
                        resource=resource,
                    )
                offset = sdk_fallback_offset or 0
                sdk_reports = api.reports(
                    path,
                    name=report_name,
                    per_page=min(applied_limit + 1, MCP_MAX_WANDB_QUERY_ITEMS_PER_PAGE),
                )
                report_page = list(islice(sdk_reports, offset, offset + applied_limit + 1))
                items = [_serialize_report(report, include_fields) for report in report_page[:applied_limit]]
                has_more = len(report_page) > applied_limit or bool(getattr(sdk_reports, "more", False))
                return _collection_envelope(
                    resource,
                    entity_name,
                    project_name,
                    items,
                    requested_limit,
                    applied_limit,
                    has_more,
                    None if has_more else offset + len(items),
                    cursor=cursor,
                    next_cursor=(
                        _encode_query_cursor(
                            kind="sdk_offset",
                            position=offset + len(items),
                            fingerprint=cursor_fingerprint,
                        )
                        if has_more
                        else None
                    ),
                    compatibility_caveat=f"{exc}; used a small bounded SDK fallback",
                )
            return _collection_envelope(
                resource,
                entity_name,
                project_name,
                [_decorate_projected_report(item, entity_name, project_name) for item in reports.items],
                requested_limit,
                applied_limit,
                reports.has_more,
                reports.total_count,
                cursor=cursor,
                next_cursor=(
                    _encode_query_cursor(
                        kind="projected",
                        position=reports.next_cursor,
                        fingerprint=cursor_fingerprint,
                    )
                    if reports.next_cursor is not None
                    else None
                ),
                source="wandb_selective_read",
            )
        except GraphQLResponseTooLarge as exc:
            ctx.mark_error("response_too_large")
            result = _sdk_error_result(
                exc,
                resource=resource,
                entity_name=entity_name,
                project_name=project_name,
            )
            retry = {
                "entity_name": entity_name,
                "project_name": project_name,
                "resource": resource,
                "run_id": run_id,
                "sweep_id": sweep_id,
                "report_name": report_name,
                "filters": filters,
                "order": order,
                "response_mode": response_mode,
                "cursor": cursor,
                "limit": 1,
            }
            if cursor:
                retry.update(include=include, summary_keys=summary_keys, config_keys=config_keys)
            result["retry_arguments"] = {key: value for key, value in retry.items() if value is not None}
            return result
        except Exception as exc:
            ctx.mark_error(f"sdk_query_failed: {type(exc).__name__}")
            return _sdk_error_result(
                exc,
                resource=resource,
                entity_name=entity_name,
                project_name=project_name,
            )
