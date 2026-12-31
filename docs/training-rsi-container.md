# 在容器里部署 TrainingRSI

TrainingRSI 随 FlagScale-Agent 安装。主会话、研究员和实验员共用同一个 `flagscale-agent` 命令。建议在容器中给 Agent 单独建一个 Python 3.11 或 3.12 虚拟环境，在任务书中另外指定训练框架、训练解释器与启动命令。

## 安装

在有 Git、Python 和 venv 的 Linux 容器中执行。若要在本地做关键路径并行回放，还需要可通过 `c++` 调用的 C++17 编译器。

```bash
git clone --depth 1 --single-branch -b codex/training-rsi-deploy \
  https://github.com/Darryl233/FlagScale-Agent.git FlagScale-Agent-training-rsi
cd FlagScale-Agent-training-rsi
git rev-parse HEAD
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
flagscale-agent --help
```

重新进入容器时先激活同一虚拟环境。若使用预构建 wheel，可在新的虚拟环境中直接运行 `python -m pip install /path/to/flagscale_agent-0.1.0-py3-none-any.whl`。wheel 包含 Skill、角色提示词、Harness 和辅助脚本。示例任务书单独存放在仓库的 [tasks/training-rsi](../tasks/training-rsi) 下。

## 离线自检

这一步只验证已安装的代码、SQLite JSON 功能和工具目录，不调用模型或访问设备。

```bash
python -I - <<'PY'
import sqlite3
from flagscale_agent.react.training.profile import worker_guide
from flagscale_agent.react.training.helpers import helpers
from flagscale_agent.react.training.survey import model_units

assert sqlite3.connect(":memory:").execute("SELECT json_valid('{}')").fetchone() == (1,)
assert "research" in worker_guide()
assert model_units(["self_attention"])
print("TrainingRSI loaded,", len(helpers()["modules"]), "helper modules")
PY
```

## 启动新会话

通过容器的密钥注入机制提供模型配置。例如 Anthropic 兼容服务可设置 `ANTHROPIC_BASE_URL`、`ANTHROPIC_AUTH_TOKEN` 和 `ANTHROPIC_MODEL`。已有配置文件时，可将 `FLAGSCALE_AGENT_CONFIG` 设为其绝对路径。保留虚拟环境的 PATH，方便子进程找到同一版本。

若要使用 FlagScale 显存公式，可设置 `FLAGSCALE_SOURCE_ROOT` 指向经过核验的 FlagScale 源码根目录。没有配置时显存模型使用近似估算。详见 [Cost Model 说明](../flagscale_agent/skills/training-rsi/references/cost.md)。

下列命令在独立目录启动交互会话。将 `$HOME` 替换为本轮授权的持久化目录可以保留容器重建后的会话。请记录命令打印的路径。每次执行都会建立新目录。

```bash
(
  set -eu
  umask 077
  run=$(mktemp -d "$HOME/training-rsi.XXXXXXXX")
  cd "$run"
  printf 'TrainingRSI workspace %s\n' "$PWD"
  export FLAGSCALE_HOME="$PWD/.flagscale" FLAGSCALE_TASKS_DIR="$PWD/ledger"
  export FLAGSCALE_AGENT_DISABLED_TOOLS="${FLAGSCALE_AGENT_DISABLED_TOOLS:+$FLAGSCALE_AGENT_DISABLED_TOOLS,}memory_list,memory_read,memory_write,proposal"
  unset FLAGSCALE_SKILL_ROLE FLAGSCALE_SESSION_ROOT FLAGSCALE_SESSION_ID
  unset FLAGSCALE_TASK_ID FLAGSCALE_TASK_DEPTH FLAGSCALE_TASK_ROLE FLAGSCALE_PARENT_TRACE
  unset FLAGSCALE_CONTRACT_PATH FLAGSCALE_RESUME_PATH FLAGSCALE_OUTPUT_DIR FLAGSCALE_AGENT_BIN
  unset FLAGSCALE_TRAINING_SESSION FLAGSCALE_TRAINING_ROOT FLAGSCALE_TRAINING_TASK
  unset FLAGSCALE_TRAINING_SOURCES FLAGSCALE_TRAINING_KNOWLEDGE
  unset FLAGSCALE_TASK_READERS FLAGSCALE_AUDIT_REVIEWER
  flagscale-agent
)
```

新会话的第一条消息粘贴完整 Markdown 任务书。首行保留 `$training-rsi`。要启用自动分层研究，可将下列两行放在实际任务书开头。委托超时按任务调整。

```text
$training-rsi
启用 TrainingRSI 分层研究，单次后台委托超时 120 分钟。
```

双机 HLE 请复制[容器内任务书模板](../tasks/training-rsi/qwen36-hle-2node/CONTAINER.md)，填好设备、执行通道、训练环境、输入、读写目录和授权范围。模板默认只读预检。各任务的 README 和 START 示例沿用 Mac 经 SSH 调用 Docker 的方式。任务书只给路径时，首条消息可能缺少自动研究授权与计分参数。

只想检查环境时，首条消息明确要求只读预检并禁止采样和训练。包含执行授权的任务书可能直接启动作业。新目录和禁用记忆工具用于隔离会话记录，文件与设备访问权限仍由容器挂载和运行时控制。
