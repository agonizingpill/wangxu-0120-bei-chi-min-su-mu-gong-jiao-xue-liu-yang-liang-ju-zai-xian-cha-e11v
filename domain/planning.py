"""Joint allocation for lessons sharing a teaching day.

Several woodworking lessons may need specimens on the same day. Picking each
lesson's top-ranked tool independently can steal the only usable gauge from
another lesson. The planner therefore treats the whole day as one bipartite
matching problem: first maximise the number of lessons that receive a tool,
then, among the maximum-cardinality matchings, maximise the total retrieval
score. Ties resolve on the deterministic (lesson, tool) pairing so replays are
stable.

The matching is computed as a min-cost flow on a unit-capacity bipartite
network. Each eligible lesson -> specimen edge carries the integer-scaled cost
``CARDINALITY_WEIGHT - score``; the dominating constant makes one extra covered
lesson outweigh every achievable score difference. Shortest-path augmentations
run until no augmenting path remains, which both reaches the maximum
cardinality and, among such flows, minimises the total cost (maximises score).
A sub-score tie term orders equal-cost pairings by the smallest (lesson, tool)
sequence, so identical-score solutions still replay deterministically. Lessons
with no surviving flow stay unmatched.

Reservations are created through the same search-sheet proof and exclusive
custody rules as individual holds, so checkout, return and reconciliation keep
working unchanged.
"""
from collections import deque

from runtime.errors import BusinessError
from domain import custody, fields as parse, retrieval, teaching

MAX_ITEMS = 15
PLAN_LIMIT = 25
SCORE_SCALE = 10_000_000          # retrieval scores are rounded to seven decimals
CARDINALITY_WEIGHT = 10**12       # dominates every achievable score total


def min_cost_assignment(pools):
    """Return ``(assignment, total_score)`` for a sparse bipartite graph.

    The network is source -> lessons (unit) -> eligible specimens (unit, cost
    ``CARDINALITY_WEIGHT - score``) -> sink (unit). Successive shortest-path
    augmentations stop once no augmenting path remains, so the flow value is
    exactly the maximum cardinality; among maximum-cardinality flows the
    integer costs minimise the summed score loss, i.e. maximise total score.
    Unmatched lessons simply have no specimen edge carrying flow.
    """
    lessons = sorted(pools)
    tools = sorted({row["tool"] for lesson in lessons for row in pools[lesson]["eligible"]})
    source = 0
    lesson_first, tool_first = 1, 1 + len(lessons)
    sink = tool_first + len(tools)
    size = sink + 1
    graph = [[] for _ in range(size)]

    def add_edge(origin, target, capacity, cost):
        forward = [target, len(graph[target]), capacity, cost]
        backward = [origin, len(graph[origin]), 0, -cost]
        graph[origin].append(forward)
        graph[target].append(backward)

    lesson_node = {lesson: lesson_first + index for index, lesson in enumerate(lessons)}
    tool_node = {tool: tool_first + index for index, tool in enumerate(tools)}
    base = len(tools) + 1
    for lesson_index, lesson in enumerate(lessons):
        add_edge(source, lesson_node[lesson], 1, 0)
        for row in pools[lesson]["eligible"]:
            tool_index = tool_node[row["tool"]] - tool_first
            # Sub-score tie-break: on equal cardinality and retrieval total, prefer the matching
            # whose sorted (lesson, tool) pairing sequence is lexicographically smallest. The
            # symmetric negative rank sum orders whole pairings, never individual edges, and the
            # term stays far below one score unit so the primary objectives are untouched.
            tie = -(lesson_index * base + tool_index)
            add_edge(lesson_node[lesson], tool_node[row["tool"]], 1,
                     CARDINALITY_WEIGHT - round(row["score"] * SCORE_SCALE) + tie)
    for tool in tools:
        add_edge(tool_node[tool], sink, 1, 0)

    while True:  # successive shortest augmenting path (SPFA tolerates negative residuals)
        distance = [None] * size
        parent_edge = [None] * size
        distance[source] = 0
        queue, queued = deque([source]), {source}
        while queue:
            node = queue.popleft()
            queued.discard(node)
            for edge_index, edge in enumerate(graph[node]):
                target, rev, capacity, cost = edge
                if capacity > 0 and (distance[target] is None or
                                     distance[node] + cost < distance[target]):
                    distance[target] = distance[node] + cost
                    parent_edge[target] = (node, edge_index)
                    if target not in queued:
                        queue.append(target)
                        queued.add(target)
        if distance[sink] is None:  # no augmenting path: maximum cardinality reached
            break
        node = sink
        while node != source:
            origin, edge_index = parent_edge[node]
            edge = graph[origin][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = origin

    assignment, total = {}, 0.0
    for lesson in lessons:
        for edge in graph[lesson_node[lesson]]:
            target, _rev, capacity, _cost = edge
            if capacity == 0 and target >= tool_first:  # a unit flowed lesson -> specimen
                tool = tools[target - tool_first]
                assignment[lesson] = tool
                total += row_by_tool(pools[lesson], tool)["score"]
    return assignment, round(total, 7)


def optimise(pools):
    """Maximum-cardinality matching, then the highest deterministic total score."""
    if not pools:
        return {}, 0.0
    return min_cost_assignment(pools)


def parse_entries(body, refs_required):
    items = body.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        raise BusinessError(f"Batch requires 1–{MAX_ITEMS} lesson entries", 400)
    entries, seen_lessons, seen_refs = [], set(), set()
    for raw in items:
        if not isinstance(raw, dict):
            raise BusinessError("Each batch entry must be an object", 400)
        lesson = parse.code(raw["lesson"], "lesson code")
        if lesson in seen_lessons:
            raise BusinessError("A lesson can appear only once in a batch", 400)
        seen_lessons.add(lesson)
        entry = dict(raw)
        entry["lesson"] = lesson
        if refs_required:
            entry["ref"] = parse.code(raw["ref"], "custody receipt")
            if entry["ref"] in seen_refs:
                raise BusinessError("Custody receipts in a batch must be distinct", 409)
            seen_refs.add(entry["ref"])
        entries.append(entry)
    return entries


def parse_replan_entries(body):
    entries = parse_entries(body, refs_required=True)
    new_refs = set()
    for entry in entries:
        raw_new_ref = entry.get("new_ref")
        if raw_new_ref is not None:
            entry["new_ref"] = parse.code(raw_new_ref, "replacement custody receipt")
            if entry["new_ref"] in new_refs or entry["new_ref"] == entry["ref"]:
                raise BusinessError("Replacement custody receipts must be distinct new receipts", 409)
            new_refs.add(entry["new_ref"])
        else:
            entry["new_ref"] = None
    return entries


def build_pools(conn, entries):
    """Load the same-day scope and the ranked, currently free tool pool per lesson."""
    pools, day = {}, None
    for entry in entries:
        session, badge = teaching.scope(conn, entry["lesson"])
        if day is None:
            day = session["lesson_day"]
        elif session["lesson_day"] != day:
            raise BusinessError("Batch planning only covers lessons on the same teaching day", 400)
        need = retrieval.Need.read(entry)
        choices, unavailable = retrieval.rank_candidates(conn, session, badge, need)
        pools[entry["lesson"]] = {
            "need": need, "session": session, "badge": badge,
            "eligible": choices, "unavailable": unavailable,
        }
    return day, pools


def row_by_tool(pool, tool):
    return next(row for row in pool["eligible"] if row["tool"] == tool)


def report(day, pools, assignment, total, receipts=None, sheets=None):
    matched, unmatched = [], []
    for lesson in sorted(pools):
        pool = pools[lesson]
        if lesson in assignment:
            row = row_by_tool(pool, assignment[lesson])
            item = {"lesson": lesson, "tool": row["tool"], "title": row["title"],
                    "tray": row["tray"], "score": row["score"], "calibration": row["calibration"],
                    "eligible": pool["eligible"]}
            if receipts is not None:
                item["ref"] = receipts[lesson]["ref"]
                item["sheet"] = sheets[lesson]
            matched.append(item)
        else:
            unmatched.append({"lesson": lesson,
                              "reason": "no free eligible specimen remains for this lesson"
                              if pool["eligible"] else "no specimen clears the lesson requirements",
                              "unavailable": pool["unavailable"][:20]})
    return {"day": day, "matched_count": len(matched), "lesson_count": len(pools),
            "total_score": total, "assignments": matched, "unmatched": unmatched}


def plan(conn, body, _role):
    entries = parse_entries(body, refs_required=False)
    day, pools = build_pools(conn, entries)
    assignment, total = optimise(pools)
    return report(day, pools, assignment, total)


def reserve(conn, body, _role):
    entries = parse_entries(body, refs_required=True)
    for entry in entries:
        if conn.execute("SELECT 1 FROM loans WHERE ref=?", (entry["ref"],)).fetchone():
            raise BusinessError("Custody receipt already exists", 409)
    day, pools = build_pools(conn, entries)
    assignment, total = optimise(pools)
    receipts, sheets = {}, {}
    for entry in entries:
        lesson = entry["lesson"]
        if lesson not in assignment:
            continue
        pool = pools[lesson]
        row = row_by_tool(pool, assignment[lesson])
        if retrieval.occupied(conn, row["tool"]):  # stale snapshot: surface and retry whole batch
            raise BusinessError("Physical tool already assigned")
        sheet = retrieval.persist_sheet(conn, pool["session"], pool["badge"], pool["need"], [row])
        receipts[lesson] = custody.hold(
            conn, {"ref": entry["ref"], "sheet": sheet, "tool": row["tool"]}, _role,
        )
        sheets[lesson] = sheet
    return report(day, pools, assignment, total, receipts, sheets)


def replan(conn, body, _role):
    """Re-arrange provisional holds whose signed basis no longer clears.

    Already collected loans stay with their lessons and are returned in kind.
    Only the supplied reservations whose proof now fails are released and
    re-planned together against the specimens still free and qualified. A
    released receipt stays in the audit trail as ``void``, so any replacement
    hold needs a fresh custody receipt (``new_ref``).
    """
    entries = parse_replan_entries(body)
    for entry in entries:
        if entry["new_ref"] is not None and conn.execute(
            "SELECT 1 FROM loans WHERE ref=?", (entry["new_ref"],),
        ).fetchone():
            raise BusinessError("Replacement custody receipt already exists", 409)
    stale, collected = [], {}
    day = None
    for entry in entries:
        item = custody.loan(conn, entry["ref"])
        session = teaching.lesson(conn, item["lesson"])
        if day is None:
            day = session["lesson_day"]
        elif session["lesson_day"] != day:
            raise BusinessError("Batch re-planning only covers lessons on the same teaching day", 400)
        if item["lesson"] != entry["lesson"]:
            raise BusinessError("Custody receipt does not belong to the named lesson", 409)
        if item["custody"] == "collected":
            collected[item["lesson"]] = item
            continue
        if item["custody"] != "reserved":
            raise BusinessError("Only provisional custody holds can be re-planned")
        try:
            retrieval.proof(conn, item["sheet"], item["tool"])
        except BusinessError as error:
            stale.append((entry, item, str(error)))

    pools, voided = {}, []
    for entry, item, reason in stale:
        custody.release(conn, {"ref": item["ref"], "reason": reason}, "admin")
        voided.append(item["ref"])
        sheet = parse.one(
            conn.execute("SELECT * FROM search_sheets WHERE id=?", (item["sheet"],)), "search sheet",
        )
        need = retrieval.Need(sheet["query"], (), sheet["lower_mm"], sheet["upper_mm"],
                              sheet["precision_mm"], PLAN_LIMIT)
        session, badge = teaching.scope(conn, entry["lesson"])
        choices, unavailable = retrieval.rank_candidates(conn, session, badge, need)
        pools[entry["lesson"]] = {"need": need, "session": session, "badge": badge,
                                  "eligible": choices, "unavailable": unavailable}

    assignment, total = optimise(pools)
    receipts, sheets = {}, {}
    for entry, _item, _reason in stale:
        lesson = entry["lesson"]
        if lesson not in assignment:
            continue
        if entry["new_ref"] is None:
            raise BusinessError("A re-planned hold needs a fresh replacement custody receipt", 400)
        pool = pools[lesson]
        row = row_by_tool(pool, assignment[lesson])
        if retrieval.occupied(conn, row["tool"]):  # safety net; planning already excluded holds
            raise BusinessError("Physical tool already assigned")
        new_sheet = retrieval.persist_sheet(conn, pool["session"], pool["badge"], pool["need"], [row])
        receipts[lesson] = custody.hold(
            conn, {"ref": entry["new_ref"], "sheet": new_sheet, "tool": row["tool"]}, _role,
        )
        sheets[lesson] = new_sheet

    for item in collected.values():
        receipts[item["lesson"]] = item
        sheets[item["lesson"]] = item["sheet"]

    return {"day": day, "released": voided,
            "collected_untouched": [item["ref"] for item in collected.values()],
            "plan": report(day, pools, assignment, total, receipts or None, sheets or None)}
