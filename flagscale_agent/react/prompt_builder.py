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

"""System prompt builder for FlagScale Agent.

V2 redesign: builds a static prompt body (cache-friendly) with a tiny
dashboard appended at the end. Memory and plan are NOT injected into the
prompt — they are accessed on-demand via tools (memory_list, plan_status).
"""

from __future__ import annotations
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Dict

from flagscale_agent.react.prompt import (
    system_prompt_template,
    DASHBOARD_TEMPLATE,
    resolve_src_tree,
)
from flagscale_agent.react.memory import Memory
from flagscale_agent.react.multi_agent.contract import resolve_role
from flagscale_agent.react.paths import get_memory_dir

if TYPE_CHECKING:
    from flagscale_agent.react.skills import SkillManager


SKILL_ROLE_ENV = "FLAGSCALE_SKILL_ROLE"
_BUILTIN_SKILLS = Path(__file__).resolve().parents[1] / "skills"


def load_skill_role(spec: str) -> str:
    """Only bundled prompts may contribute system text, never user skill roots."""
    if not isinstance(spec, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*", spec
    ):
        raise ValueError("skill_role must be a built-in skill/role")
    skill, role = spec.split("/")
    if role == "common":
        raise ValueError("skill_role must name a specific role")
    directory = _BUILTIN_SKILLS / skill / "system_prompts"
    parts = []
    for name in ("common", role):
        path = directory / f"{name}.md"
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError(f"unsafe built-in skill_role path for {spec}")
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, RuntimeError, UnicodeError) as exc:
            raise ValueError(f"cannot load built-in skill_role {spec}") from exc
        if not text:
            raise ValueError(f"empty built-in skill_role prompt for {spec}")
        parts.append(text)
    return "\n\n".join(parts)


class PromptBuilder:
    """Assembles the system prompt from static template + optional sections + dashboard."""

    def __init__(self, skill_manager: "SkillManager", *, memory_enabled: bool = True):
        self._skill_manager = skill_manager
        self._memory_enabled = memory_enabled
        self._pinned_role = os.environ.get(SKILL_ROLE_ENV)
        self._worker = bool(os.environ.get("FLAGSCALE_TASK_ID"))
        self.reset_skill_role()
        self._turn_count = 0
        # Live runtime gauges, populated by the agent before each refresh().
        # Keys (all optional): ctx_pressure (float 0..1+), evictable (int),
        # evict_count (int, cumulative evictions this session),
        # budget ({elapsed,budget,remaining,pct} or None). The dashboard only
        # renders a gauge when its key is present — absent means "no data",
        # never a fabricated value.
        self.runtime_stats: Dict[str, object] = {}

    def reset_skill_role(self):
        """Restore the launch role when switching sessions. Never inherit another session's role."""
        spec = self._pinned_role
        self._skill_role = load_skill_role(spec) if spec is not None else ""
        self.active_role_skill = None
        self._worker_roles = {}
        if spec and not self._worker:
            self.activate_skill(spec.split("/")[0])

    @property
    def training(self) -> bool:
        return bool(self._skill_role and (self.active_role_skill == "training-rsi" or
                    (self._pinned_role or "").startswith("training-rsi/")))

    def role_metadata(self) -> dict:
        return {"role_skill": self.active_role_skill} if self.active_role_skill else {}

    def role_config(self, name: str) -> dict:
        """Read the selected bundled manifest only. Overrides never supply system text."""
        if self._worker or not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            return {}
        path = _BUILTIN_SKILLS / name / "SKILL.md"
        if self._skill_manager.source_path(name) != path or path.resolve() != path:
            return {}
        metadata = self._skill_manager.get_meta(name).get("metadata")
        config = metadata.get("flagscale") if isinstance(metadata, dict) else None
        return config if isinstance(config, dict) and "main_role" in config else {}

    def activate_skill(self, name: str) -> bool:
        """Only the installed, selected Skill can opt in to automatic system text."""
        config = self.role_config(name)
        if not config:
            return False
        main = config["main_role"]
        workers = config.get("worker_roles", [])
        if not isinstance(main, str):
            raise ValueError(f"Invalid main_role declaration for {name}")
        if not isinstance(workers, list) or not all(
            isinstance(r, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", r)
            and r not in ("common", main) and not resolve_role({"role": r})
            for r in workers
        ):
            raise ValueError(f"Invalid worker_roles declaration for {name}")
        spec = f"{name}/{main}"
        if self._pinned_role and self._pinned_role != spec:
            return False
        prompt = load_skill_role(spec)
        worker_roles = {r: f"{name}/{r}" for r in workers}
        for worker in worker_roles.values():
            load_skill_role(worker)  # Validate the full declaration before changing state.
        self._worker_roles = worker_roles
        self._skill_role = prompt
        self.active_role_skill = name
        return True

    def bind_worker_role(self, constraints: dict) -> dict:
        """Resolve an explicit role before hashing the contract or starting a batch."""
        roles = self._worker_roles
        if not roles:
            return constraints
        role = constraints.get("role")
        if isinstance(role, str) and role in roles:
            spec = roles[role]
            if constraints.get("skill_role", spec) != spec:
                raise ValueError("Conflicting role and skill_role")
            return {**constraints, "skill_role": spec}
        if self.training:
            raise ValueError(f"Set constraints.role to one of: {', '.join(roles)}")
        if resolve_role(constraints) or constraints.get("skill_role") in roles.values():
            return constraints
        raise ValueError(f"Set constraints.role to one of: {', '.join(roles)}")

    def refresh(
        self,
        history,
        active_skill_content: dict[str, str],
        tool_names: list[str] | None = None,
        # Legacy params — accepted but ignored (removed from prompt injection)
        memory_context: str = "",
        plan_context: str = "",
        session_dir: str = "",
        # Deprecated — accepted but ignored
        shared_storage_paths: list[str] | None = None,
        # Dashboard rebuilds (e.g. per-tool-round refreshes) must NOT advance
        # the turn counter — bump only on genuine turn boundaries (default).
        bump_turn: bool = True,
    ):
        """Build and set the system prompt on the history manager.

        Args:
            history: HistoryManager instance to set prompt on
            active_skill_content: IGNORED (kept for backward compat, skill content no longer injected)
            tool_names: List of available tool names
            memory_context: IGNORED (kept for backward compat, not injected)
            plan_context: IGNORED for prompt injection (used only for dashboard)
            session_dir: Session directory path, injected into dashboard
        """
        if bump_turn:
            self._turn_count += 1

        # ── Tool names ──
        if tool_names is None:
            tool_names = ["read_file", "write_file", "edit_file", "shell", "web_fetch", "load_skill"]
            if self._memory_enabled:
                tool_names.extend(["memory_write", "memory_read", "memory_list"])
            tool_names.extend(["monitor", "plan_create", "plan_update", "plan_status"])
        tools_str = ", ".join(tool_names)

        if self.training:
            directory = _BUILTIN_SKILLS / "training-rsi"
            history.set_system_prompt(
                self._skill_role + f"\n\nActive skill directory on this host: {str(directory)!r}\n"
                "Resolve the skill's relative file references here. Do not search parent "
                "directories or unrelated workspaces to locate the skill.\n"
                f"Tools in this session: {tools_str}"
            )
            return

        # ── Skills summary for header ──
        skills_summary = self._build_skills_summary()

        # ── Knowledge summary for header ──
        knowledge_summary = self._build_knowledge_summary()

        # ── Assemble static block ──
        core = system_prompt_template(memory_enabled=self._memory_enabled).format(
            cwd=os.getcwd(),
            src_tree=resolve_src_tree(),
            tools=tools_str,
            skills=skills_summary,
            knowledge=knowledge_summary,
        )
        if self._skill_role:
            # Workers receive a validated role spec without the main session's
            # manual. Resolve assets from the same trusted bundle on either side.
            name = self.active_role_skill or self._pinned_role.split("/", 1)[0]
            directory = str(_BUILTIN_SKILLS / name)
            core += (
                f"\n\nActive skill directory on this host: {directory!r}\n"
                "Resolve the skill's relative file references here. Do not search parent "
                "directories or unrelated workspaces to locate the skill."
            )
            core += "\n\n" + self._skill_role

        # ── Append dashboard at the very end ──
        dashboard = self._build_dashboard(plan_context, session_dir, history=history)
        if dashboard:
            core += DASHBOARD_TEMPLATE.format(dashboard_content=dashboard)

        history.set_system_prompt(core)

    def _build_skills_summary(self) -> str:
        """Build compact summary of all available skills for the header line."""
        try:
            available = self._skill_manager.list_skills()
            lines = []
            for s in available:
                name = s.get("name", "")
                desc = s.get("description", "")
                lines.append(f"- {name}: {desc}")
            return "\n".join(lines)
        except Exception:
            return "(skills not available)"

    def _build_knowledge_summary(self) -> str:
        """Build compact summary of available knowledge groups."""
        try:
            from flagscale_agent.knowledge import KnowledgeManager
            km = KnowledgeManager()
            groups = km.list_groups()
            if not groups:
                return "(no knowledge loaded)"
            lines = []
            for g in groups:
                lines.append(f"- {g['name']}: {g['description']}")
            return "\n".join(lines)
        except Exception:
            return "(knowledge not available)"

    def _build_dashboard(self, plan_context: str, session_dir: str = "",
                         history=None) -> str:
        """Build the dashboard line for the end of the prompt.

        Extracts plan title/step from plan_context if available.
        Format: "Task: <title> | Step: N/M | Turn: <n>"
        Appends session paths so the agent can access conversation logs directly.
        Renders runtime gauges (Ctx / Time / BG) from self.runtime_stats when
        the corresponding data exists — absent data renders nothing.
        """
        parts = []

        # Extract the plan-level hypothesis (if any) and REMOVE it from the
        # working copy before step parsing. It is free text and may contain
        # patterns like "[🔄] Step N:" that would otherwise corrupt step
        # counting. Rendered in full below — never truncated.
        hypothesis = ""
        forbidden_block = ""
        if plan_context:
            hyp_match = re.search(
                r"<current-hypothesis>(.*?)</current-hypothesis>",
                plan_context, re.DOTALL,
            )
            if hyp_match:
                hypothesis = hyp_match.group(1).strip()
                plan_context = plan_context.replace(hyp_match.group(0), "")
            # The agent's own prohibitions — the negative half of the plan —
            # ride the same tag channel as the hypothesis: extracted here and
            # rendered below, because a bare block is dropped by the title/step
            # parser (reviewer finding N1: lines built into plan_context were
            # discarded by this function).
            forb_match = re.search(
                r"<current-forbidden>(.*?)</current-forbidden>",
                plan_context, re.DOTALL,
            )
            if forb_match:
                forbidden_block = forb_match.group(1).strip()
                plan_context = plan_context.replace(forb_match.group(0), "")

        if plan_context:
            # Extract title from <active-plan title="...">
            title_match = re.search(r'title="([^"]*)"', plan_context)
            if title_match:
                title = title_match.group(1).strip()
                if title:
                    parts.append(f"Task: {title}")

            # Count total steps and find current step
            step_lines = re.findall(r'\[.\] Step (\d+):', plan_context)
            total = len(step_lines)
            # Current step is the one with 🔄 or the first ⬜
            doing_match = re.search(r'\[🔄\] Step (\d+):', plan_context)
            pending_match = re.search(r'\[⬜\] Step (\d+):', plan_context)
            if doing_match:
                current = int(doing_match.group(1))
                parts.append(f"Step: {current}/{total}")
            elif pending_match:
                current = int(pending_match.group(1))
                parts.append(f"Step: {current}/{total}")

        # R suffix = rebuild count: per-message/per-tool-round refreshes make
        # this exceed the true turn count (which the turn summary reports).
        parts.append(f"Turn: {self._turn_count}R")

        # Session paths — injected so agent can read logs without shell(find ...)
        if session_dir:
            parts.append(
                f"Session: {session_dir}"
                f" | conversation.json: {session_dir}/conversation.json"
                f" | conversation_full.json: {session_dir}/conversation_full.json"
            )

        # Memory domain summary — compact per-domain counts so the agent can see
        # which retrieval prefixes exist without dumping every key (13KB → <1KB).
        memory_keys = self._build_memory_keys_summary() if self._memory_enabled else ""
        if memory_keys:
            parts.append(f"Memory domains: {memory_keys}")

        # ── Runtime gauges ──
        # Ctx: context pressure + evictable headroom + session evictions.
        # Prefer the history's own pressure (max of char-estimate and actual
        # API-reported tokens); fall back to a snapshot injected via
        # runtime_stats when history is not available (e.g. unit tests).
        ctx_parts = []
        pressure = None
        if history is not None:
            try:
                pressure = history.get_context_pressure()
            except Exception:
                pressure = None
        if pressure is None:
            pressure = self.runtime_stats.get("ctx_pressure")
        if pressure is not None:
            try:
                ctx_parts.append(f"{float(pressure):.0%}")
            except (TypeError, ValueError):
                pass
        evictable = self.runtime_stats.get("evictable")
        if evictable is None and history is not None:
            try:
                evictable = len(history.get_evictable_indexes())
            except Exception:
                evictable = None
        if evictable is not None:
            ctx_parts.append(f"evictable={evictable}")
        evict_count = self.runtime_stats.get("evict_count")
        if evict_count:
            ctx_parts.append(f"evicted={evict_count}")
        if ctx_parts:
            parts.append("Ctx: " + " ".join(ctx_parts))

        # Time: per-turn wall-clock budget (only when a real budget exists —
        # _task_budget_stats returns None when no external deadline is enforced;
        # we must NOT fabricate one).
        budget = self.runtime_stats.get("budget")
        if isinstance(budget, dict) and budget.get("budget"):
            try:
                remaining_m = max(0.0, float(budget["remaining"])) / 60.0
                parts.append(
                    f"Time: {float(budget['pct']):.0f}% used, {remaining_m:.0f}m left"
                )
            except (TypeError, ValueError, KeyError):
                pass
        else:
            # No external deadline -> no budget to report (we must NOT fabricate
            # one). But a live stopwatch for THIS turn is still useful: show pure
            # ELAPSED time, never a percentage or a made-up "remaining".
            turn_elapsed = self.runtime_stats.get("turn_elapsed")
            if turn_elapsed is not None:
                try:
                    total = int(max(0.0, float(turn_elapsed)))
                    m, s = divmod(total, 60)
                    h, m = divmod(m, 60)
                    stamp = f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
                    parts.append(f"Time: {stamp} elapsed")
                except (TypeError, ValueError):
                    pass

        # BG: live background jobs (the registry drops jobs once polled to
        # completion, so anything listed here is still alive — the anchor the
        # agent needs after an eviction wiped the conversation side).
        try:
            from flagscale_agent.react.tools.shell import _JOB_REGISTRY
            jobs = _JOB_REGISTRY.all()
        except Exception:
            jobs = []
        if jobs:
            import time as _time
            bg_parts = []
            for job in jobs:
                try:
                    elapsed = max(0, int(_time.time() - job.start))
                except Exception:
                    elapsed = 0
                bg_parts.append(f"{job.job_id}:{job.status_str()}({elapsed}s)")
            parts.append("BG: " + ", ".join(bg_parts[:4]))
            if len(jobs) > 4:
                parts[-1] += f" (+{len(jobs) - 4} more)"

        # ── Tail sections, rendered BELOW the one-line metric bar ──
        # Ordered by authority, not by recency: the USER's direct orders first,
        # then the agent's own prohibitions, then the agent's own model. A
        # single "|"-joined line cannot hold any of them untruncated.
        #
        # WHY THE DIRECTIVE BLOCK IS NOT IN MEMORY: memory is retrieved on
        # demand, so a rule nobody thinks to look up never applies. Measured
        # failure of exactly that shape — the "edit the source tree, not the
        # deploy tree" order was violated repeatedly while a memory entry
        # stating it existed. Knowledge competes with judgement at decision
        # time; an order does not. So it rides the prompt, every turn.
        sections = []
        try:
            from flagscale_agent.react.directives import render_directives_block
            directives_block = render_directives_block(session_dir)
        except Exception:
            # Best-effort: a directive-rendering hiccup must never break a run.
            directives_block = ""
        if directives_block:
            sections.append(directives_block)
        if forbidden_block:
            sections.append(
                "Forbidden list (what NOT to do — every turn, self-authored):\n"
                f"{forbidden_block}"
            )
        if hypothesis:
            sections.append(
                f"Hypothesis (current problem model):\n{hypothesis}"
            )

        head = " | ".join(parts)
        if not sections:
            return head
        return head + "\n\n" + "\n\n".join(sections)

    def _build_memory_keys_summary(self) -> str:
        """Return a domain-level summary of memory keys.

        Keys follow the three-level format ``type/domain/specific``. Instead of
        dumping every full key (which grows linearly with memory size and is
        mostly noise), summarize at the second level: ``type/domain(count)``,
        sorted alphabetically, no truncation. The labels double as retrieval
        prefixes for memory_list/memory_read (e.g. ``pitfall/baseline/``).
        """
        try:
            mem = Memory(get_memory_dir())
            entries = mem.list_entries()
            if not entries:
                return ""
            domains: Dict[str, int] = {}
            for e in entries:
                key = e.get("key", "")
                segments = key.split("/")
                if len(segments) >= 2:
                    group = f"{segments[0]}/{segments[1]}"
                else:
                    group = segments[0] if segments else "(malformed)"
                domains[group] = domains.get(group, 0) + 1
            summary = " ".join(f"{g}({n})" for g, n in sorted(domains.items()))
            return f"{summary} ({len(entries)} keys total; memory_list(keyword=...) to search)"
        except Exception:
            return ""


