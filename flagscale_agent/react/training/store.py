"""Transactional issue subscriptions on the same local ledger as the Skill tools."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from importlib import import_module
from pathlib import Path

ATTEMPT_PURPOSES = ("training", "profile", "probe", "microbenchmark", "diagnostic")
SCRIPTS = "flagscale_agent.skills.training-rsi.scripts."
records = import_module(SCRIPTS + "state.records")

# A trigger covers native writes AND ordinary records.py append calls. Both the
# version and its audience disappear if validation fails at the end of a batch.
DDL = (
    "CREATE TABLE tr_scope (session TEXT PRIMARY KEY, required_arguments TEXT NOT NULL)",
    "CREATE TABLE reserved_writes (field TEXT, value TEXT, hint TEXT, PRIMARY KEY(field,value))",
    """INSERT INTO reserved_writes VALUES
       ('author','observer','use the actual writer and record independent evidence'),
       ('author','runtime','use the actual writer and record independent evidence'),
       ('kind','settled','use experiment collect for native jobs or research record for a custom launcher'),
       ('kind','process','record observations separately as evidence'),
       ('kind','workflow','automatic delegation receipts are runtime-owned'),
       ('kind','readback','local lookups are runtime-owned'),
       ('kind','decision_review','respond through research'),
       ('kind','measurement','use measure training'),
       ('kind','comparison','use measure pairs'),
       ('kind','report','use report generate')""",
    "CREATE TABLE tr_follow (issue TEXT, topic TEXT, PRIMARY KEY(issue,topic))",
    "CREATE INDEX tr_topic ON tr_follow(topic)",
    "CREATE TABLE tr_mail (issue TEXT, ref TEXT REFERENCES records(ref), PRIMARY KEY(issue,ref))",
    "CREATE TABLE tr_seen (reader TEXT, ref TEXT REFERENCES records(ref), created_ns INTEGER, PRIMARY KEY(reader,ref))",
    """CREATE TRIGGER tr_route AFTER INSERT ON records BEGIN
         INSERT OR IGNORE INTO tr_mail VALUES ('main', NEW.ref);
         INSERT OR IGNORE INTO tr_mail
           SELECT issue, NEW.ref FROM tr_follow WHERE topic=NEW.kind||'/'||NEW.id
              OR topic IN (SELECT substr(t.value,1,instr(t.value,'@')-1)
                           FROM json_each(NEW.links) AS rel, json_each(rel.value) AS t);
         INSERT OR IGNORE INTO tr_follow
           SELECT issue, NEW.kind||'/'||NEW.id FROM tr_mail
           WHERE ref=NEW.ref AND issue!='main';
       END""",
)


def short_key(value):
    return hashlib.sha256(records.encode(value).encode()).hexdigest()[:24]


def device_group(devices):
    """Presentation ID for a declared allocation, independent of endpoint labels or order."""
    if (
        not isinstance(devices, list)
        or not devices
        or not all(isinstance(d, str) and d.strip() for d in devices)
        or len(set(devices)) != len(devices)
    ):
        return None
    return short_key(sorted(devices))


def measurement_devices(row, attempt):
    """Only an exact input edge binds a measurement to a submission."""
    run = row["data"].get("attempt")
    if not attempt or not isinstance(run, str) or not run:
        return None
    if attempt["ref"] != f"attempt/{run}@1" or attempt["ref"] not in objects.inputs(row):
        return None
    return attempt["data"].get("devices")


def _native_intervals(heads, row):
    """Project bound native receipts from the ledger, without opening any recorded paths."""
    from .receipts import native_receipt_issue

    data = row["data"]
    run = data["attempt"]
    attempt = heads[f"attempt/{run}"]
    terminal = heads.get(f"settled/{run}")
    if (
        not terminal
        or terminal.get("author") != "observer"
        or not re.fullmatch(rf"settled/{re.escape(run)}@[1-9]\d*", terminal["ref"])
        or terminal["ref"] != data.get("settled")
        or [s for s in objects.inputs(row) if s.startswith("settled/")] != [terminal["ref"]]
        or [s for s in objects.inputs(terminal) if s.startswith("attempt/")] != [attempt["ref"]]
    ):
        return None

    jobs = attempt["data"].get("jobs")
    nodes = attempt["data"].get("endpoints")
    receipts = terminal["data"].get("receipts")
    logs = data.get("logs")
    if not isinstance(jobs, dict) or not jobs or not isinstance(nodes, list):
        return None
    if (
        len(nodes) != len(jobs)
        or not all(isinstance(n, str) for n in nodes)
        or set(nodes) != jobs.keys()
    ):
        return None
    if any(
        not isinstance(items, dict) or items.keys() != jobs.keys()
        for items in (receipts, terminal["data"].get("endpoints"), logs)
    ):
        return None

    intervals = {}
    for node, job in jobs.items():
        r = receipts[node]
        if not isinstance(job, dict) or native_receipt_issue(r):
            return None
        host, argv = job.get("expected_host"), job.get("argv")
        start, end = r.get("submitted_ns"), r.get("finished_ns")
        if (
            not isinstance(host, str)
            or not host.strip()
            or host != r.get("host")
            or host in intervals
            or type(start) is not int
            or type(end) is not int
            or not 0 < start < end
            or type(r.get("exit_code")) is not int
            or r["exit_code"] != 0
            or r.get("child_spawned", True) is not True
            or not isinstance(r.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
        ):
            return None
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(s, str) and "\0" not in s for s in argv)
            or hashlib.sha256(b"\0".join(s.encode() for s in argv)).hexdigest() != r["argv_sha256"]
            or not isinstance(logs[node], str)
            or not re.fullmatch("[0-9a-f]{64}", logs[node])
            or logs[node] != r["output_sha256"]
        ):
            return None
        intervals[host] = (node, start, end)
    return intervals


def _endpoint_timing(heads, order):
    """Compare command intervals on each pinned host's clock. Never merge clocks."""
    clocks = {}
    for ref in order:
        intervals = _native_intervals(heads, heads[ref.partition("@")[0]])
        if not intervals:
            return None
        for host, (node, start, end) in intervals.items():
            clocks.setdefault((node, host), []).append((start, end, ref))

    sequences = set()
    overlap = touching = False
    for spans in clocks.values():
        if len(spans) != len(order):
            return None
        spans.sort()
        for (_, end, _), (start, _, _) in zip(spans, spans[1:]):
            overlap |= end > start
            touching |= end == start
        sequences.add(tuple(ref for _, _, ref in spans))
    return dict(
        scope="账本中同一主机的命令回执区间。overlap 表示至少一台主机有重叠。不能据此定位训练步。",
        host_count=len(clocks),
        overlap=overlap,
        order=list(sequences.pop()) if len(sequences) == 1 and not (overlap or touching) else None,
    )


def measurement_order(rows, sources):
    """Project exact references against visible rows or heads keyed by kind/id.

    Parallel arrays follow citation order. Distinct submission revisions establish
    submitted_order. Optional endpoint_timing separately compares receipt intervals.
    """
    cited = [
        s
        for s in sources
        if isinstance(s, str) and re.fullmatch(r"measurement/[^/@\s]+@[1-9]\d*", s)
    ]
    if len(set(cited)) < 2:
        return {}
    if isinstance(rows, dict):
        heads = rows
    else:
        heads = {}
        for row in rows:
            name = row["ref"].partition("@")[0]
            if name not in heads or row.get("revision", 0) > heads[name].get("revision", 0):
                heads[name] = row

    groups, windows = [None] * len(cited), [None] * len(cited)
    submissions = {}
    for i, ref in enumerate(cited):
        row = heads.get(ref.partition("@")[0])
        if not row or row["ref"] != ref:
            continue
        links = objects.inputs(row)
        if any(heads.get(s.partition("@")[0], {}).get("ref") not in (None, s, ref) for s in links):
            continue  # A directly cited input was revised.
        window = row["data"].get("window")
        if (
            isinstance(window, list)
            and len(window) == 2
            and all(type(n) is int for n in window)
            and 1 <= window[0] <= window[1]
        ):
            windows[i] = window.copy()
        run = row["data"].get("attempt")
        if not isinstance(run, str) or not run:
            continue
        attempt = heads.get(f"attempt/{run}")
        refs = [s for s in links if s.startswith("attempt/")]
        if not attempt or refs != [attempt["ref"]] or attempt["ref"] != f"attempt/{run}@1":
            continue
        groups[i] = device_group(measurement_devices(row, attempt))
        revision = attempt.get("revision")
        if type(revision) is int and revision > 0:
            submissions[revision] = ref
    order = (
        [submissions[k] for k in sorted(submissions)] if len(submissions) == len(cited) else None
    )
    result = dict(
        source_order=cited,
        submitted_order=order,
        same_order=cited == order if order else None,
        device_groups=groups,
        windows=windows,
    )
    if order and groups[0] and len(set(groups)) == 1:
        if timing := _endpoint_timing(heads, order):
            result["endpoint_timing"] = timing
    return result


def refs(value):
    if not isinstance(value, list) or any(
        not isinstance(v, str) or not re.fullmatch(r"[^/@]+/[^/@]+@[1-9][0-9]*", v) for v in value
    ):
        raise ValueError(
            "sources must be a list of versioned references (kind/id@version). "
            "Record file paths in data.file or data.files, then use the returned ref."
        )
    return list(dict.fromkeys(value))


def topic(issue):
    records.text(issue)
    if issue == "main" or any(c in issue for c in "/@\n\x00"):
        raise ValueError("use a stable investigation ID without / or @, distinct from main")
    return "issue/" + issue


class Store:
    def __init__(self, root, task, session, *, actor="main"):
        self.root = Path(root).resolve(strict=True)
        self.path = self.root / "search" / "state.sqlite"
        self.task = records.text(task)
        self.session = records.text(session)
        self._actor = actor
        self._coordinator = actor == "main"

    def _visible(self, ref):
        # A subscription or a known ID does not grant access to coordinator reviews.
        if self._coordinator:
            return True
        if ref.startswith("checkpoint/"):
            return ref.partition("@")[0] == f"checkpoint/{self._actor}"
        return not ref.startswith("decision_review/")

    def _require_visible(self, ref):
        if not self._visible(ref):
            if ref.startswith("checkpoint/"):
                raise ValueError("checkpoint is private to its author")
            raise ValueError("decision reviews are private to the coordinator")

    def _links(self, raw):
        links = json.loads(raw)
        if self._coordinator:
            return links
        return {k: [r for r in values if self._visible(r)] for k, values in links.items()}

    def prepare(self, required_arguments=None):
        d = self.path.parent
        if d.is_symlink() or self.path.is_symlink():
            raise records.ScopeError("untrusted search path")
        d.mkdir(mode=0o700, exist_ok=True)
        # Only the parent creates a new ledger before dispatching, never adopt
        # another session's ledger even if the Markdown task name is identical.
        try:
            records.create(self.path, self.task)
        except FileExistsError:
            with self.connection() as db:
                self.check(db)
            return
        with self.connection(True, initializing=True) as db:
            for sql in DDL:
                db.execute(sql)
            db.execute(
                "INSERT INTO tr_scope VALUES (?, ?)",
                (self.session, records.encode(required_arguments or {})),
            )

    def required_arguments(self):
        """The same task constraints apply to workers, resumed sessions and evidence replay."""
        with self.connection() as db:
            row = db.execute("SELECT * FROM tr_scope")
            scope = dict(zip((col[0] for col in row.description), row.fetchone()))
        # Sessions created before the task opt-in have no such column.
        return json.loads(scope.get("required_arguments", "{}"))

    def check(self, db):
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tr_scope'"
        ).fetchone() or db.execute("SELECT session FROM tr_scope").fetchall() != [(self.session,)]:
            raise records.ScopeError("ledger belongs to a different session")

    def connection(self, write=False, initializing=False):
        if self.path.parent.resolve() != self.root / "search":
            raise records.ScopeError("search path changed")
        return records.connect(
            self.path, self.task, write=write, validate=None if initializing else self.check
        )

    def record(
        self,
        actor,
        kind,
        key,
        data,
        *,
        expected=0,
        sources=(),
        issue=None,
        write_id=None,
        before=None,
        review_reply=None,
        declarations=(),
    ):
        sources = refs(list(sources))
        related = [issue] if issue else []
        if kind == "issue":
            related.append(key)
        for name in related:
            topic(name)

        def bind(db):
            self.check(db)
            if before:
                before(db)
            for name in related:
                topics = [topic(name), kind + "/" + key]
                topics += [s.rpartition("@")[0] for s in sources]
                db.executemany(
                    "INSERT OR IGNORE INTO tr_follow VALUES (?,?)", [(name, k) for k in topics]
                )
                # New contracts can review prior evidence, including corrections
                # to an older source, without inheriting another reader's cursor.
                db.execute(
                    """INSERT OR IGNORE INTO tr_mail
                    SELECT ?, r.ref FROM records r JOIN tr_follow f
                    ON r.kind||'/'||r.id=f.topic WHERE f.issue=?""",
                    (name, name),
                )

        item = dict(
            kind=kind,
            id=key,
            expected=expected,
            data=data,
            links={"input": sources} if sources else {},
        )
        with self.connection(write=True) as db:
            # A compact submission can carry two earlier, separately versioned
            # declarations. A failed reservation rolls back all three records.
            for entry in declarations:
                if (
                    actor != "main"
                    or kind != "attempt"
                    or entry["kind"] not in {"candidate", "prediction"}
                ):
                    raise ValueError("only the coordinator can declare a trial before submission")
                records.append_in(db, self.task, entry, author=actor, write_id=uuid.uuid4().hex)
            result, inserted = records.append_in(
                db,
                self.task,
                item,
                author=actor,
                write_id=write_id or uuid.uuid4().hex,
                before_insert=bind,
                context=review_reply,
            )
            if inserted and review_reply is not None:
                if not self._coordinator or actor != "main":
                    raise ValueError("only a coordinator can answer a review")
                self._attach_reply(db, result["refs"][0], *review_reply)
        return result["refs"][0]

    def _attach_reply(self, db, record, review, text):
        """Keep the runtime receipt private and commit both authors together."""
        key, version = review.removeprefix("decision_review/").rsplit("@", 1)
        row = db.execute(
            "SELECT ref,data FROM records WHERE kind='decision_review' AND id=? "
            "ORDER BY version DESC LIMIT 1",
            (key,),
        ).fetchone()
        if not row or not review.startswith("decision_review/"):
            raise ValueError("expected a coordinator review_ref")
        data = json.loads(row[1])
        if not data.get("challenge"):
            raise ValueError("no challenge for that review")
        if data.get("response") == text and data.get("response_record") in (None, record):
            return  # A legacy response could already be committed before a failed edit.
        records.append_in(
            db,
            self.task,
            dict(
                kind="decision_review",
                id=key,
                expected=int(version),
                data=dict(data, response=records.text(text), response_record=record),
            ),
            author="runtime",
            write_id=uuid.uuid4().hex,
        )

    def pending(self, issue, reader, *, all_versions=False):
        with self.connection() as db:
            return [
                dict(
                    ref=ref,
                    author=author,
                    revision=rev,
                    at=ts,
                    inputs=self._links(links),
                    data=json.loads(data),
                )
                for ref, author, rev, ts, links, data in db.execute(
                    """
                  SELECT r.ref,w.author,r.revision,w.created_ns,r.links,r.data
                  FROM tr_mail m JOIN records r USING(ref) JOIN writes w USING(revision)
                  LEFT JOIN tr_seen s ON s.reader=? AND s.ref=m.ref
                  WHERE m.issue=? AND (? OR s.ref IS NULL)
                  ORDER BY r.revision,r.rowid""",
                    (reader, issue, all_versions),
                )
                if self._visible(ref)
            ]

    def seen(self, issue, reader, batch):
        if batch:
            with self.connection(True) as db:
                now = time.time_ns()
                db.executemany(
                    """INSERT OR IGNORE INTO tr_seen SELECT ?,ref,?
                                FROM tr_mail WHERE issue=? AND ref=?""",
                    [(reader, now, issue, r["ref"]) for r in batch],
                )
                shown = [r["ref"] for r in batch if r.get("_presented")]
                if shown:
                    # Add only on a successful acknowledgement. Old cursors do
                    # not contain enough information to reconstruct a preview.
                    db.execute("""CREATE TABLE IF NOT EXISTS tr_presented (
                        reader TEXT, ref TEXT, created_ns INTEGER, PRIMARY KEY(reader,ref),
                        FOREIGN KEY(reader,ref) REFERENCES tr_seen(reader,ref))""")
                    db.executemany(
                        """INSERT OR IGNORE INTO tr_presented SELECT ?,ref,?
                           FROM tr_mail WHERE issue=? AND ref=?""",
                        [(reader, now, issue, ref) for ref in shown],
                    )

    def lookup(self, ref):
        self._require_visible(ref)
        with self.connection() as db:
            row = db.execute(
                """SELECT r.ref,r.data,r.links,w.created_ns,w.author FROM records r
                              JOIN writes w USING(revision) WHERE ref=?""",
                (ref,),
            ).fetchone()
        if row is None:
            raise ValueError(f"no such version {ref}")
        return dict(
            ref=row[0], data=json.loads(row[1]), links=self._links(row[2]), at=row[3], author=row[4]
        )

    def heads(self, issue):
        with self.connection() as db:
            return [
                dict(ref=r, author=a, revision=v, data=json.loads(d), inputs=self._links(links))
                for r, a, v, d, links in db.execute(
                    """
              SELECT r.ref,w.author,r.revision,r.data,r.links FROM tr_mail m JOIN records r USING(ref)
              JOIN writes w USING(revision) WHERE m.issue=? AND NOT EXISTS (
                 SELECT 1 FROM records n WHERE n.kind=r.kind AND n.id=r.id AND n.version>r.version)
              ORDER BY r.revision DESC,r.rowid DESC""",
                    (issue,),
                )
                if self._visible(r)
            ]

    def decision_context(self, issue, actor="main"):
        """Read visible versions in one snapshot, independent of delivery acknowledgements."""
        return objects.decision_context(self.pending(issue, actor, all_versions=True), actor=actor)

    def delivery_index(self, issue, actor):
        """Resolve current versions without reading every past probe and result payload."""
        with self.connection() as db:
            rows = db.execute(
                """SELECT r.kind||'/'||r.id,r.ref,
                          CASE WHEN (r.kind='checkpoint' AND r.id=?)
                                 OR (r.kind='delegation' AND (?='main' OR r.id=?))
                               THEN r.links END
                   FROM tr_mail m JOIN records r USING(ref)
                   WHERE m.issue=? AND NOT EXISTS (
                       SELECT 1 FROM records n WHERE n.kind=r.kind AND n.id=r.id
                       AND n.version>r.version)""",
                (actor, actor, actor, issue),
            )
            current, sources = {}, {}
            for name, ref, links in rows:
                if not self._visible(ref):
                    continue
                current[name] = ref
                if links:
                    sources[ref] = self._links(links).get("input", [])
        return current, sources

    def delegate(self, task_id, constraints, goal, *, protocol=None):
        issue = constraints.get("investigation") or task_id
        from .layered import lane_for

        sources = refs(constraints.get("sources", []))
        lane = lane_for(self, sources, issue) if constraints["role"] == "researcher" else None
        identity = {}
        if constraints["role"] == "researcher":
            # A task is one immutable turn. Only this session's ledger can select
            # the conversation. Old ledgers had a different folder for every turn.
            with self.connection() as db:
                prior = db.execute(
                    """SELECT r.id, r.data FROM records r JOIN writes w USING(revision)
                       WHERE r.kind='delegation' AND w.author='main'
                       AND json_extract(r.data,'$.role')='researcher'
                       AND json_extract(r.data,'$.issue')=?
                       ORDER BY (r.id=?) DESC, r.revision DESC LIMIT 1""",
                    (issue, task_id),
                ).fetchone()
            if prior:
                previous = json.loads(prior[1])
                lane = lane or previous.get("lane")
                if prior[0] != task_id or "session_id" in previous:
                    identity["session_id"] = previous.get("session_id", prior[0])
            else:
                identity["session_id"] = task_id
        self.record(
            "main",
            "delegation",
            task_id,
            {
                "issue": issue,
                "role": constraints["role"],
                "goal": goal,
                **identity,
                **({"protocol": protocol} if protocol else {}),
                **({"lane": lane} if lane else {}),
            },
            issue=issue,
            sources=sources,
            write_id="dispatch:" + task_id,
        )
        return issue

    def bind_worker(self, worker):
        return self.lookup(f"delegation/{worker}@1")["data"]["issue"]

    def investigations(self, *, sources=()):
        """Return identities and routing facts. A subscription does not imply a review."""
        result = {}
        with self.connection() as db:
            for key, ref, issue, role, links, status in db.execute(
                """SELECT d.id,d.ref,json_extract(d.data,'$.issue'),json_extract(d.data,'$.role'),d.links,
                   (SELECT json_extract(w.data,'$.status') FROM records w
                    WHERE w.kind='worker' AND w.id=d.id ORDER BY w.version DESC LIMIT 1)
                   FROM records d WHERE d.kind='delegation' ORDER BY d.revision"""
            ):
                if issue:
                    result.setdefault(issue, {"delegations": {}})["delegations"][key] = dict(
                        ref=ref,
                        role=role,
                        status=status,
                        sources=self._links(links).get("input", []),
                    )
            if sources:
                for entry in result.values():
                    entry["linked_sources"] = []
                for issue, ref in db.execute(
                    """SELECT m.issue,m.ref FROM tr_mail m JOIN json_each(?) j ON j.value=m.ref
                    ORDER BY m.issue,m.ref""",
                    (json.dumps(list(sources)),),
                ):
                    if issue in result and self._visible(ref):
                        result[issue]["linked_sources"].append(ref)
        return result

    def current(self, name):
        self._require_visible(name)
        with self.connection() as db:
            row = db.execute(
                "SELECT ref FROM records WHERE kind=? AND id=? ORDER BY version DESC LIMIT 1",
                tuple(name.split("/", 1)),
            ).fetchone()
        if not row:
            raise ValueError(f"no such record {name}")
        return row[0]

    def question_bases(self, questions):
        """Look up direct input versions without loading another investigation's payloads."""
        if not questions:
            return {}
        with self.connection() as db:
            result = {}
            for question, source, latest in db.execute(
                """SELECT q.ref, old.ref, head.ref
                   FROM json_each(?) selected JOIN records q ON q.ref=selected.value
                   JOIN json_each(q.links,'$.input') link JOIN records old ON old.ref=link.value
                   JOIN records head ON head.kind=old.kind AND head.id=old.id
                   WHERE q.kind='question' AND (old.kind!='question' OR old.id!=q.id)
                   AND head.version=(SELECT max(version) FROM records
                                     WHERE kind=old.kind AND id=old.id)""",
                (json.dumps(list(questions)),),
            ):
                if source.startswith(("question/", *objects.OBSERVATIONS)):
                    result.setdefault(question, {})[source] = latest
        return result

    def describe(self, ref):
        name, _, version = ref.partition("@")
        head = self.current(name)
        return dict(**self.lookup(ref if version else head), current=head)

    def with_questions(self, issue, result):
        """Add a current, read-only projection. Never invalidate an already committed write."""
        try:
            linked = objects.linked_questions(self.heads(issue), result["ref"])
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            return dict(question_lookup_error=str(exc), **result)
        if linked:
            return dict(linked_questions=linked, **result)
        return result

    def with_routing(self, result, ref, *, saved=None):
        """Show actual investigation mailboxes, without inferring any worker acknowledgement."""
        if not self._coordinator:
            return result
        try:
            with self.connection() as db:
                routes = db.execute(
                    """SELECT f.issue, m.ref IS NOT NULL
                       FROM (SELECT DISTINCT issue FROM tr_follow WHERE issue!='main') f
                       LEFT JOIN tr_mail m ON m.issue=f.issue AND m.ref=?
                       ORDER BY f.issue""",
                    (ref,),
                ).fetchall()
                if not routes:
                    return result
                if saved is None:
                    row = db.execute("SELECT links FROM records WHERE ref=?", (ref,)).fetchone()
                    if not row:
                        raise ValueError("missing committed record")
                    links = self._links(row[0])
                else:
                    links = saved["links"]
            routed = [name for name, present in routes if present]
            sources = links.get("input", [])
            extra = dict(routed_investigations=routed, linked_sources=sources)
            if not routed:
                extra["available_investigations"] = [name for name, _ in routes[:3]]
                if len(routes) > 3:
                    extra["more_investigations"] = len(routes) - 3
                extra["routing_hint"] = (
                    "若需接续，可用 research(action=record, kind=evidence) 另记，"
                    "传 investigation 并用 sources 引用本条及相关原件版本。"
                )
            elif not sources and ref.startswith("attempt/"):
                extra["routing_hint"] = (
                    "已投递但未引用来源。可另记 evidence，用 sources 引用本次 attempt 和依据版本。"
                )
            return {**extra, **result}
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            # Reporting an error here must never invite a duplicate submission.
            return dict(routing_error=type(exc).__name__, **result)

    def run_refs(self, issue, run):
        """Current visible records for an attempt, including separately named measurements."""
        with self.connection() as db:
            return [
                ref
                for (ref,) in db.execute(
                    """SELECT r.ref FROM tr_mail m JOIN records r USING(ref)
                       WHERE m.issue=? AND (
                           (r.kind IN ('attempt','settled') AND r.id=?) OR
                           (r.kind='measurement' AND json_extract(r.data,'$.attempt')=?))
                       AND NOT EXISTS (
                           SELECT 1 FROM records n WHERE n.kind=r.kind AND n.id=r.id
                           AND n.version>r.version)
                       ORDER BY r.revision,r.rowid""",
                    (issue, run, run),
                )
            ]

    def related(self, ref, *, upstream=False):
        row = self.describe(ref)
        with self.connection() as db:
            users = db.execute(
                """SELECT DISTINCT r.ref FROM records r,json_each(r.links) g,json_each(g.value) v
                WHERE v.value=? ORDER BY r.revision""",
                (row["ref"],),
            ).fetchall()
            if upstream:
                # UNION on exact references also handles cycles within an atomic write.
                trail = db.execute(
                    """WITH RECURSIVE ancestors(ref) AS (
                        SELECT ? UNION
                        SELECT v.value FROM ancestors a JOIN records p ON p.ref=a.ref,
                               json_each(p.links) g, json_each(g.value) v
                        WHERE ? OR v.value NOT GLOB 'decision_review/*'
                    )
                    SELECT r.ref, w.author, r.links,
                           (SELECT latest.ref FROM records latest
                             WHERE latest.kind=r.kind AND latest.id=r.id
                             ORDER BY latest.version DESC LIMIT 1),
                           CASE WHEN r.kind IN ('issue','point','evidence','attempt','settled','measurement')
                                THEN r.data END
                    FROM ancestors a JOIN records r ON a.ref=r.ref
                    JOIN writes w USING(revision) WHERE r.ref != ?
                    ORDER BY r.revision DESC,r.rowid DESC""",
                    (row["ref"], self._coordinator, row["ref"]),
                ).fetchall()
        result = dict(
            ref=row["ref"],
            current=row["current"],
            inputs=row["links"],
            used_by=[r[0] for r in users if self._visible(r[0])],
        )
        if upstream:
            result["upstream"] = [
                dict(ref=source, author=author, inputs=self._links(links), current=head)
                for source, author, links, head, _ in trail
            ]
            scopes = {}
            for source, _, _, _, raw in trail:
                if raw and (scope := objects.evidence_scope(source, json.loads(raw))):
                    scopes[source] = scope
            if scope := objects.evidence_scope(row["ref"], row["data"]):
                scopes[row["ref"]] = scope
            result["evidence_scopes"] = scopes
        return result

    def delivery(self, ref, issue, *, processed=False):
        """Query a preview acknowledgement or the broader processing cursor."""
        self._require_visible(ref)
        with self.connection() as db:
            if (
                not processed
                and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tr_presented'"
                ).fetchone()
            ):
                return {
                    name: []
                    for (name,) in db.execute(
                        "SELECT issue FROM tr_mail WHERE ref=? AND (?='main' OR issue=?)",
                        (ref, issue, issue),
                    )
                }
            table = "tr_seen" if processed else "tr_presented"
            return {
                key: json.loads(acks)
                for key, acks in db.execute(
                    f"""SELECT m.issue,
                           (SELECT json_group_array(s.reader)
                            FROM {table} s LEFT JOIN records d
                              ON d.kind='delegation' AND d.id=s.reader AND d.version=1
                            WHERE s.ref=m.ref AND (
                              (s.reader='main' AND m.issue='main')
                              OR json_extract(d.data,'$.issue')=m.issue))
                       FROM tr_mail m WHERE m.ref=? AND (?='main' OR m.issue=?)""",
                    (ref, issue, issue),
                )
            }

    def history(self, name):
        self._require_visible(name)
        with self.connection() as db:
            rows = db.execute(
                """SELECT ref,revision,links,data FROM records WHERE kind=? AND id=? ORDER BY version""",
                tuple(name.split("@")[0].split("/", 1)),
            ).fetchall()
        return [
            dict(ref=r, revision=v, inputs=self._links(links), data=json.loads(d))
            for r, v, links, d in rows
        ]


objects = import_module(SCRIPTS + "state.search_objects")
