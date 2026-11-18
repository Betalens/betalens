"""Index snapshots. Row presence/weight sums are not completeness evidence."""
from __future__ import annotations

from collections import defaultdict

from .contracts import PITUnavailableError, VersionConflictError, local_time, available, timestamp, pit_policy as resolve_policy, calendar_date
from .readers import get_reader, require_columns
from .query import PROVEN_COLUMNS

DEFAULT_TABLE = "index_membership"
DEFAULT_METRIC = "universe"


def _snapshots(reader, index_code):
    if not index_code:
        raise ValueError("index_code 不能为空")
    table = "index_membership"
    require_columns(reader, table, {"index_code": "text", "security_code": "text", "trade_date": "date", **PROVEN_COLUMNS})
    # Optional additive contract for a future manager revision; no DDL here.
    proof = {"snapshot_complete": "integer", "snapshot_member_count": "integer"}
    if not proof.keys() <= reader.columns(table).keys():
        raise PITUnavailableError("index_membership 缺少完整快照证明(snapshot_complete/snapshot_member_count)；不能推定成分完整")
    require_columns(reader, table, proof)
    groups = defaultdict(list)
    for row in reader.rows(table, ["index_code", "security_code", "trade_date", *PROVEN_COLUMNS, *proof], filters=[("index_code", "=", index_code)]):
        groups[row["trade_date"]].append(row)
    return groups


def _snapshot_at(groups, at, policy="research", *, allow_missing=False):
    day = local_time(at).date()
    candidates = [d for d, rows in groups.items() if d <= day and rows and all(available(row, at, policy) for row in rows)
                  and all(r["snapshot_complete"] == 1 for r in rows)]
    if not candidates:
        if allow_missing:
            return None, []
        raise PITUnavailableError("查询时点没有历史可知的指数完整快照")
    selected = max(candidates)
    rows = groups[selected]
    codes = {r["security_code"] for r in rows}
    counts = {r["snapshot_member_count"] for r in rows}
    if any(r["snapshot_complete"] != 1 for r in rows) or counts != {len(codes)} or not all(codes):
        raise PITUnavailableError("指数快照范围不完整")
    if len(codes) != len(rows):
        raise VersionConflictError("指数快照成分重复或版本冲突")
    return selected, sorted(codes)


def get_index_universe_panel(source, index_code, dates, table_name=DEFAULT_TABLE,
                             metric=DEFAULT_METRIC, *, pit_policy=None, allow_missing=False):
    if not isinstance(allow_missing, bool):
        raise ValueError("allow_missing 必须是布尔值")
    policy = resolve_policy(source, pit_policy)
    if table_name != DEFAULT_TABLE or metric != DEFAULT_METRIC:
        raise NotImplementedError("指数成分查询仅支持 index_membership/universe")
    if isinstance(dates, str):
        raise ValueError("dates 必须是列表")
    dates = [calendar_date(value) for value in dates]
    if not dates:
        return {}
    reader = get_reader(source)
    with reader.snapshot():
        groups = _snapshots(reader, index_code)
    # Availability labels and complete membership sets are invariant within
    # this database snapshot. Evaluate them once per historical snapshot,
    # rather than once per constituent × snapshot × requested trading day.
    eligible = []
    for day, rows in groups.items():
        if rows and all(r['snapshot_complete'] == 1 and available(r, None, policy) for r in rows):
            cutoff = max(timestamp(r['available_at'], stored=True) for r in rows)
            eligible.append((day, cutoff, rows))
    validated, result = {}, {}
    for value in dates:
        at = timestamp(value)
        day = local_time(at).date()
        candidates = [item for item in eligible if item[0] <= day and item[1] <= at]
        if not candidates:
            if not allow_missing:
                raise PITUnavailableError("查询时点没有历史可知的指数完整快照")
            result[day] = set()
            continue
        selected, _, rows = max(candidates, key=lambda item: item[0])
        if selected not in validated:
            validated[selected] = set(_snapshot_at({selected: rows}, at, policy)[1])
        result[day] = set(validated[selected])
    return result


def get_index_universe_date(source, index_code, date, table_name=DEFAULT_TABLE,
                            metric=DEFAULT_METRIC, *, pit_policy=None):
    policy = resolve_policy(source, pit_policy)
    if table_name != DEFAULT_TABLE or metric != DEFAULT_METRIC:
        raise NotImplementedError("指数成分查询仅支持 index_membership/universe")
    reader = get_reader(source)
    with reader.snapshot():
        groups = _snapshots(reader, index_code)
    return timestamp(_snapshot_at(groups, timestamp(date), policy)[0]).tz_convert("Asia/Shanghai").tz_localize(None).to_pydatetime()


def get_index_universe(source, index_code, date, table_name=DEFAULT_TABLE,
                        metric=DEFAULT_METRIC, *, pit_policy=None):
    policy = resolve_policy(source, pit_policy)
    if table_name != DEFAULT_TABLE or metric != DEFAULT_METRIC:
        raise NotImplementedError("指数成分查询仅支持 index_membership/universe")
    reader = get_reader(source)
    with reader.snapshot():
        groups = _snapshots(reader, index_code)
    return _snapshot_at(groups, timestamp(date), policy)[1]
