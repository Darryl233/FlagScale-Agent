# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PlanReviewGuard — the user reviews the plan before anything executes.

Proposal prop_1da25bd7 (user-approved). In an INTERACTIVE session the plan is
the user's only cheap view into what the agent is about to do: once tools start
running, the cheapest correction has already been paid for. So a freshly
created plan is handed back for review first:

  1. plan_create succeeds  → the plan is marked `review: pending` (persisted in
     the plan yaml, so a reload cannot silently release it) and the agent is told
     to present the plan and END ITS TURN with [NEED_USER_INPUT].
  2. While pending, EXECUTING tools (write_file / edit_file / shell / worker
     dispatch / hard_reset) are blocked. Reading, memory and plan_* calls stay
     open — the agent may still refine the plan, which is the point of a review.
  3. The user replies. If they asked for changes, the agent revises the plan;
     ANY revision while pending RE-ARMS the gate against the new user turn, so a
     "please change X" reply cannot also license approval of the changed plan.
  4. The user says go. The agent calls plan_update(action='approve'), which
     flips the state to approved and releases execution.

The anti-self-approval invariant is the whole point: approval is accepted only
when `ctx.user_turn_count > baseline_user_turn`, i.e. only in a user turn
LATER than the one that produced (or last revised) the plan. An agent cannot
approve the plan it just wrote in the same turn — no human has seen it yet.

Deliberately NOT active in single-shot/unattended runs (`set_single_shot`): no
human can reply there, so the gate would block every executing tool until the
deadline. `FLAGSCALE_PLAN_REVIEW=off` disables it everywhere (an A/B switch that
makes a run byte-identical to pre-feature behaviour).
"""

from __future__ import annotations

import os

from flagscale_agent.react.guard import Guard, GuardContext, GuardVerdict

#: Tools that change the world. Blocked while the plan awaits review.
#: Read-only tools (read_file / read_image / recall / memory_* / load_* /
#: web_* / plan_* / plan_status / proposal) are NOT listed: refining the plan
#: from the user's feedback is exactly what the review is for.
EXECUTION_TOOLS = frozenset({
    "write_file",
    "edit_file",
    "shell",
    "spawn_worker",
    "dispatch_many",
    "resume_child",
    "hard_reset",
    "evict",  # context surgery mid-review is a state change nobody approved
})

#: Plan-mutating actions that mean the document the user is looking at changed.
RESHAPING_ACTIONS = frozenset({
    "add_steps",
    "update_acceptance",
    "add_forbidden",
    "set_thinking",
    "step_skip",
    "deactivate",
    "reactivate",
})

_DISABLED_ENV = "FLAGSCALE_PLAN_REVIEW"

_PRESENT_MESSAGE = (
    "[Plan review] The plan is on disk and marked AWAITING USER REVIEW — nothing "
    "executes until the user approves it.\n"
    "Do this now, in ONE reply:\n"
    "  1. Show the plan as the user will read it (plan_status(), or a compact "
    "restatement: title, the steps in order with their acceptance criteria, and "
    "the forbidden list).\n"
    "  2. State the ONE decision you most want reviewed (scope, step order, an "
    "acceptance criterion you are unsure of).\n"
    "  3. END THE TURN with [NEED_USER_INPUT]. Do not start executing.\n"
    "When the user replies: if they want changes, revise with plan_update "
    "(add_steps / update_acceptance / set_thinking) and stop again for the "
    "revised plan; if they approve, call plan_update(action='approve') and then "
    "work the steps in order."
)

_EXECUTION_BLOCK = (
    "[Plan review] Blocked: the plan was created in this turn and the user has "
    "not seen it yet. Executing before the user reviews it is the mistake this "
    "gate exists to prevent — a correction that arrives after files are written "
    "or a job is launched is a rework, not a review.\n"
    "Do instead:\n"
    "  • present the plan (title, steps in order with acceptance criteria, "
    "forbidden list) and end the turn with [NEED_USER_INPUT]; or\n"
    "  • if the user has ALREADY approved it in their latest message, record "
    "that with plan_update(action='approve') — the gate releases on that call, "
    "not on your assertion; or\n"
    "  • if this plan genuinely needs no review (already-reviewed continuation, "
    "a one-line task), re-issue with `_override_reason: <why>`."
)

_APPROVE_TOO_EARLY = (
    "[Plan review] Not released: no user reply has arrived since this plan (or "
    "its last revision) was written, so an approval now would be the agent "
    "approving its own plan.\n"
    "Do instead: present the plan and end the turn with [NEED_USER_INPUT]. The "
    "gate releases on plan_update(action='approve') in a LATER user turn — that "
    "is the only thing that makes the approval evidence of a real review."
)


def _env_disabled() -> bool:
    raw = (os.environ.get(_DISABLED_ENV) or "").strip().lower()
    return raw in ("0", "off", "false", "no", "disable", "disabled")


class PlanReviewGuard(Guard):
    """Gate execution on an explicit, user-turn-later approval of the plan."""

    name = "plan_review"
    # Just ahead of PlanGuard (35): the review state is about the plan's
    # lifecycle, so it should speak before the plan-nagging guard does.
    priority = 34

    def __init__(self, task_plan=None, single_shot: bool = False,
                 enabled: bool | None = None):
        self._task_plan = task_plan
        self._single_shot = single_shot
        self._enabled = (not _env_disabled()) if enabled is None else bool(enabled)

    # ── wiring ────────────────────────────────────────────────────────────
    def set_single_shot(self, enabled: bool = True):
        """Unattended runs have no human to approve — never gate them."""
        self._single_shot = enabled

    def _active(self) -> bool:
        return self._enabled and not self._single_shot and self._task_plan is not None

    def _pending(self) -> bool:
        if not self._active():
            return False
        return self._task_plan.review_state() == self._task_plan.REVIEW_PENDING

    # ── pre ───────────────────────────────────────────────────────────────
    def check_pre(self, ctx: GuardContext) -> GuardVerdict | None:
        if not self._pending():
            return None
        name = ctx.tool_name or ""

        # plan_* stays open: revising the plan from the review IS the workflow.
        if name == "plan_update":
            action = str((ctx.tool_args or {}).get("action") or "")
            if action == "approve" and not self._approval_has_new_user_turn(ctx):
                return GuardVerdict.block(
                    message=_APPROVE_TOO_EARLY,
                    reason="approve_without_new_user_turn",
                    category="plan_review_gate",
                    overridable=True,
                )
            return None
        if name in ("plan_create", "plan_status"):
            return None

        if name in EXECUTION_TOOLS:
            return GuardVerdict.block(
                message=_EXECUTION_BLOCK,
                reason="execution_before_plan_review",
                category="plan_review_gate",
                overridable=True,
            )
        return None

    # ── post ──────────────────────────────────────────────────────────────
    def check_post(self, ctx: GuardContext) -> GuardVerdict | None:
        if not self._active():
            return None
        name = ctx.tool_name or ""
        action = str((ctx.tool_args or {}).get("action") or "")

        if name == "plan_create":
            # Only a plan_create that ACTUALLY produced a plan may arm the gate
            # — a blocked/errored attempt (guard block or the tool's own
            # "ERROR: ..." return) leaves the previous state alone, or the next
            # approval would release a plan that does not exist.
            if _result_is_failure(ctx.tool_result):
                return None
            plan = self._task_plan.set_review_pending(
                baseline_user_turn=ctx.user_turn_count,
                note="created",
            )
            if plan is None:
                return None
            return GuardVerdict.inject(
                _PRESENT_MESSAGE,
                reason="plan_awaiting_user_review",
                category="plan_review_armed",
            )

        if name == "plan_update" and action in RESHAPING_ACTIONS:
            # The user is looking at a document that just changed: require a
            # NEWER user turn before approval. (No-op when not pending.)
            self._task_plan.refresh_review_baseline(ctx.user_turn_count)
        return None

    # ── helpers ───────────────────────────────────────────────────────────
    def _approval_has_new_user_turn(self, ctx: GuardContext) -> bool:
        """True when a user turn arrived AFTER the plan (revision) was written.

        `user_turn_count` comes from the owner's own turn counter (one increment
        per user message), NOT from counting user-role messages: guard block
        messages are appended as role=user, and history merging rebuilds merged
        user dicts (dropping `_pin`), so a message-count signal can be forged or
        lost. A turn index cannot.
        """
        baseline = self._task_plan.review_baseline()
        return int(ctx.user_turn_count or 0) > int(baseline or 0)


def _result_is_failure(result) -> bool:
    """Same success test the plan guard uses: an error wrapper or block is not ok.

    Duplicated locally (5 lines) rather than imported across guard modules: the
    guards stay independently loadable, and a unit that imports another guard's
    private helper couples two reviews' lifecycles.
    """
    if result is None:
        return False
    text = str(result)
    for marker in ("Error executing tool", "[BLOCKED BY GUARD]", "ERROR:"):
        if marker in text:
            return True
    return False
