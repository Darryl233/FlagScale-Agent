"""Exercise the actual subprocess contract with a local model-free test double."""

import os
import sys

from flagscale_agent.tools.training_rsi.agent import AgentPolicy


def test_dispatch(tmp_path, monkeypatch):
    exe = tmp_path / "flagscale-training-rsi-worker"
    exe.write_text(
        f"#!{sys.executable}\n"
        + """
import json,os
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.tools.training_rsi.agent import worker_main
class Double:
    def __init__(self,cfg,_tool_registry):
        self.tools=_tool_registry
    def run(self,single_shot_query):
        assert {t.name for t in self.tools.all_tools()}=={"training_rsi","report_result"}
        ctx=json.loads(self.tools.execute("training_rsi",action="snapshot"))
        self.tools.execute("training_rsi",action="decide",order=list(ctx["options"]),reason="stub")
        print(self.tools.execute("report_result",summary="submitted",claim={"goal_met":True}))
import flagscale_agent.react.agent
flagscale_agent.react.agent.WorkerAgent=Double
worker_main()
"""
    )
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / "home"))
    policy = AgentPolicy(tmp_path, "openai")
    view = dict(role="screen", options={"a": {}, "b": {}})
    decision = policy(view)
    assert decision["reason"] == "stub" and decision["contract_id"]
    assert policy(view) == decision
