"""Surface a possible training retry using only the current ledger snapshot."""

from __future__ import annotations

import re

from .store import device_group, objects, short_key

_MASTER_PORT = re.compile(r"(?<!\S)(--master[-_]port(?:=|\s+)|MASTER_PORT=)\d+(?=$|[\s;])")


def _similar_jobs(previous, jobs, old_id, new_id):
    """Compare literal endpoint arguments. Never interpret or execute a launcher."""
    if not isinstance(previous, dict) or not previous or previous.keys() != jobs.keys():
        return False
    ports = []
    for node, before in previous.items():
        after = jobs[node]
        if not isinstance(before, dict) or not isinstance(after, dict):
            return False
        if before.get("expected_host") != after.get("expected_host"):
            return False
        left, right = before.get("argv"), after.get("argv")
        if (
            not isinstance(left, list)
            or not isinstance(right, list)
            or not left
            or len(left) != len(right)
        ):
            return False
        after_id = False
        for i, (a, b) in enumerate(zip(left, right)):
            if not isinstance(a, str) or not isinstance(b, str):
                return False
            if a.startswith("-"):
                after_id = False
            if a == b:
                continue
            if i and (a, b) == (old_id, new_id):
                after_id = True
                continue
            if _MASTER_PORT.sub(r"\1#", a) == _MASTER_PORT.sub(r"\1#", b):
                continue
            named = i and left[i - 1] in ("--master-port", "--master_port")
            if named and a.isdecimal() and b.isdecimal():
                continue
            # A wrapper may take the rendezvous port positionally after the run ID.
            # Allow a single shared difference, never normalize arbitrary numbers.
            if not after_id or not all(
                re.fullmatch(r"[1-9][0-9]{4}", v) and int(v) <= 65535 for v in (a, b)
            ):
                return False
            ports.append((i, a, b))
    return not ports or (len(ports) == len(jobs) and len(set(ports)) == 1)


def retry_review(submission: dict, heads: list[dict]) -> tuple[str, str] | None:
    """Review only the last training submission on this declared group, newest first."""
    group = device_group(submission.get("devices"))
    if not group or submission.get("purpose", "training") != "training":
        return None
    jobs = submission.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return None
    previous = next(
        (
            row
            for row in heads
            if row["ref"].startswith("attempt/")
            and row["data"].get("purpose", "training") == "training"
            and device_group(row["data"].get("devices")) == group
        ),
        None,
    )
    if not previous:
        return None
    ref = previous["ref"]
    run = ref.partition("/")[2].partition("@")[0]
    if not _similar_jobs(previous["data"].get("jobs"), jobs, run, submission.get("id")):
        return None
    end = next((r for r in heads if r["ref"].startswith(f"settled/{run}@")), None)
    if end:
        codes = objects.evidence_scope(end["ref"], end["data"])["exit_codes"]
        if not any(type(code) is int and code != 0 for code in codes.values()):
            return None
        check = f"{end['ref']} 有非零退出。用 experiment.diagnose(id={run}) 核对失败位置。"
    else:
        check = f"尚未见整组终态。用 experiment.status(id={run}) 核实，先等原作业结算。"
    sources = [
        r
        for r in objects.inputs(previous)
        if r.startswith(("question/", "prediction/", "candidate/"))
    ]
    cited = f"（{'、'.join(sources[:3])}）" if sources else ""
    key = short_key([ref, end and end["ref"]])
    return key, (
        f"同一声明设备组的上次训练 {ref} 与本次启动参数接近，实际实现是否相同仍未知。"
        f"{check}用 research.related(ref={ref}, upstream=true) 回看当时的假设和预测{cited}。"
        "本次改变了什么条件，或原样复测能排除什么解释？核实后可按理由重试。"
    )
