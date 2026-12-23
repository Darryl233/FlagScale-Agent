"""Query explicit versioned links in a history export. The input is never changed."""

import argparse
import json
import sys
from collections import defaultdict, deque


def lookup(export, ref, direction, relations=(), direct=False, kind=None):
    rows = {r["ref"]: r for r in export["records"]}
    if len(rows) != len(export["records"]) or ref not in rows:
        raise ValueError("missing reference or duplicate records")
    sources, targets = defaultdict(set), defaultdict(set)
    for origin, item in rows.items():
        for relation, refs in item["links"].items():
            if relations and relation not in relations:
                continue
            for target in refs:
                if target not in rows:
                    raise ValueError(f"unresolved {target}, provide the unfiltered history")
                sources[target].add(origin)
                targets[origin].add(target)
    shared = {}
    if direction == "shared":
        # Report only explicit overlap. A shared assumption need not imply a shared outcome.
        found = set()
        for target in sorted(targets[ref]):
            for other in sources[target] - {ref}:
                shared.setdefault(other, []).append(target)
                found.add(other)
    else:
        graph = targets if direction == "outgoing" else sources
        queue = deque([ref])
        found = {ref}
        while queue:
            node = queue.popleft()
            for other in graph[node] - found:
                found.add(other)
                if not direct:
                    queue.append(other)
        found.remove(ref)
    selected = [
        item
        for key, item in rows.items()
        if key in found and (kind is None or item["kind"] == kind)
    ]
    return dict(
        task=export["task"],
        revision=export["revision"],
        ref=ref,
        records=selected,
        shared={r["ref"]: shared[r["ref"]] for r in selected if r["ref"] in shared},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref")
    parser.add_argument("direction", choices=["incoming", "outgoing", "shared"])
    parser.add_argument(
        "--relation", action="append", default=[], help="Include only these edge names"
    )
    parser.add_argument("--direct", action="store_true", help="Only immediate neighbors")
    parser.add_argument("--kind", help="Filter results after traversal")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                lookup(
                    json.load(sys.stdin),
                    args.ref,
                    args.direction,
                    args.relation,
                    args.direct,
                    args.kind,
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
