> 部署示例。机器地址与目录为占位符。原样使用时不要连接设备或提交作业。请先复制任务书，按本轮授权替换机器、容器、路径和访问方式。

# 在 Mac 上启动四机并发的 HLE 双机实验

本任务用一个主会话调度两组独立的双机实验。每组 16 张 H100，训练 Qwen3.6-35B-A3B。每组序列长度为 8,192，全局批量为 32。每步平均每卡 16,384 个 token 位置。短筛每次 6 步，正式复验每次 10 步。只启动一次，使用全新会话与工作区。

主 Agent 将 `192.0.2.15`、`192.0.2.16`、`192.0.2.14`、`192.0.2.13` 分成两个不重叠的双机组。各组独立申请和释放设备锁。两组并行探索和取证。一个实测合格的布局即可作为基线，后续可按优化结果改选。跨布局比较和 AB、BA 复验均须在同一组完成。单组受阻时继续推进可用组。

默认不抢占他人作业。只有启动人明确授权本轮抢占时，才在本轮指令或独立任务书副本中注明可抢占的主机与作业范围。仅主 Agent 可按任务书定向处理已核实的外部占卡进程。不得访问他人目录、停止容器或干预系统服务。

任务书已授权 Agent 在本轮独立目录内修改和编译训练代码。基线和候选使用同一基础镜像与训练入口，允许加载不同的实现。代码方案须交付可在新目录重建的补丁或源码。

## 直接发给 FlagScale-Agent

在已为本轮独立设置 `FLAGSCALE_HOME` 和 `FLAGSCALE_TASKS_DIR` 的新 FlagScale-Agent 会话中，首条消息粘贴[任务书](README.md)全文，保留首行 `$training-rsi` 和「计分必传参数」行。只发文件路径会漏掉首条消息中的参数校验和自动研究授权。直接粘贴沿用进程启动时的工具和计划审阅设置。

## 从 Mac 冷启动

下面的命令只在 **Mac 终端** 执行。先进入已安装当前分支的仓库根目录。准备好模型服务配置，若设置了 `FLAGSCALE_AGENT_CONFIG` 请使用绝对路径。确认宿主机已配置免交互 SSH 和主机身份校验。

- 默认单次调用会直接读取任务书，无需粘贴或手动审阅计划。选机和预检通过、设备锁获取成功后会提交真实训练。
- 本机有 `/usr/bin/sandbox-exec` 时，可把最后一行换成 `run_training_rsi_agent isolated`，同时限制主进程和 Worker 对本机常见历史目录和公共临时目录的访问。使用主目录下的仓库和独立目录，配置文件、Python 和 SSH 依赖需能在这些限制下读取。此选项限制列举和指定路径的读写，不隔离网络和全部本机路径，远端权限仍按任务书核实。
- 要手动粘贴，把代码块最后一行换成 `run_training_rsi_agent interactive`，等出现 `>` 后粘贴任务书全文。交互模式仍遵守原生审阅设置。可以从仓库根目录另开终端用 `pbcopy < tasks/training-rsi/qwen36-hle-2node/README.md` 复制全文。
- 只做预检时，在交互模式中明确要求“只读取任务书并做只读预检，不提交任何训练或采样”，同时指定任务书路径。

```bash
task="$PWD/tasks/training-rsi/qwen36-hle-2node/README.md"
skill="$PWD/flagscale_agent/skills/training-rsi"
root=$(mktemp -d "$HOME/training-rsi-2node.XXXXXXXX") || exit 1
root=$(cd "$root" && pwd -P) || exit 1
printf '本轮目录 %s\n' "$root"

run_training_rsi_agent() (
  set -eu
  umask 077
  test -r "$task" && test -r "$skill/SKILL.md" || exit 1
  test -d "$root"
  export FLAGSCALE_AGENT_CONFIG="${FLAGSCALE_AGENT_CONFIG:-${FLAGSCALE_HOME:-$HOME/.flagscale}/agent.yaml}"
  export FLAGSCALE_HOME="$root/.flagscale" FLAGSCALE_TASKS_DIR="$root/ledger"
  export FLAGSCALE_AGENT_DISABLED_TOOLS="${FLAGSCALE_AGENT_DISABLED_TOOLS:+$FLAGSCALE_AGENT_DISABLED_TOOLS,}memory_list,memory_read,memory_write,proposal"
  unset FLAGSCALE_SKILL_ROLE
  unset FLAGSCALE_TRAINING_SOURCES FLAGSCALE_TRAINING_KNOWLEDGE
  unset FLAGSCALE_SESSION_ROOT FLAGSCALE_SESSION_ID FLAGSCALE_TASK_ID FLAGSCALE_TASK_DEPTH
  unset FLAGSCALE_TASK_ROLE FLAGSCALE_PARENT_TRACE FLAGSCALE_CONTRACT_PATH
  unset FLAGSCALE_RESUME_PATH FLAGSCALE_OUTPUT_DIR FLAGSCALE_AGENT_BIN
  unset FLAGSCALE_TASK_READERS FLAGSCALE_AUDIT_REVIEWER
  mkdir -p "$root/tmp"
  export TMPDIR="$root/tmp"
  cd "$root"
  case "${1:-}" in
    interactive) flagscale-agent ;;
    isolated)
      test -x /usr/bin/sandbox-exec || exit 1
      test -e "$root/task.md" || cp "$task" "$root/task.md"
      cmp -s "$task" "$root/task.md" || exit 1
      export PYTHONDONTWRITEBYTECODE=1
      /usr/bin/sandbox-exec -D "HOME_DIR=$HOME" -D "REPO=${task%/tasks/*}" -p '
        (version 1)
        (allow default)
        (deny file-read-data file-write*
          (subpath "/private/tmp")
          (literal (param "HOME_DIR"))
          (literal (string-append (param "HOME_DIR") "/.ssh"))
          (subpath (string-append (param "HOME_DIR") "/.flagscale/sessions"))
          (subpath (string-append (param "HOME_DIR") "/.flagscale/tasks"))
          (subpath (string-append (param "HOME_DIR") "/.flagscale/memory"))
          (literal (param "REPO"))
          (subpath (string-append (param "REPO") "/.flagscale"))
          (subpath (string-append (param "REPO") "/.git"))
          (subpath (string-append (param "REPO") "/tasks"))
          (subpath (string-append (param "REPO") "/docs")))
        (deny file-write* (subpath (param "REPO"))
          (subpath (string-append (param "HOME_DIR") "/.ssh")))' \
        flagscale-agent "$(cat "$root/task.md")

本轮专属目录为 $root ，任务书副本 $root/task.md ，Skill 在 $skill 。本轮远端目录名用 qwen36-hle-2node-${root##*.}。已有本轮作业先查原单。" ;;
    '') flagscale-agent "$(<"$task")

任务书来源 $task 。本轮专属目录为 $root ，Skill 在 $skill 。本轮远端目录名用 qwen36-hle-2node-${root##*.}。已有本轮作业先查原单。" ;;
    *) printf '只支持无参数、isolated 或 interactive\n' >&2; exit 1 ;;
  esac
)

run_training_rsi_agent
```

保存打印的本轮目录。新目录隔离默认会话、任务记录、记忆和临时文件。上述命令还通过通用的 `FLAGSCALE_AGENT_DISABLED_TOOLS` 将记忆和提案工具从主 Agent 和原生 Worker 中移除。该变量接受逗号分隔的工具名，默认不排除任何工具。直接粘贴任务书不会更改已启动进程的工具集。工具列表无法限制文件与 Shell 的外部路径访问。模型配置仅供原生服务加载，不向远端传递凭据。对于本次独立实验，禁止访问或清理旧的本地与远端实验目录。

恢复时确认原主会话已经退出。沿用原来的 `root`、`task` 和 `skill`，只调用 `run_training_rsi_agent`。换终端时重新定义这些变量和函数，不重复创建目录。核对本轮记录、设备、进程及退出回执。状态不明时保留现场，不重提或强行释放资源。
