> 部署示例。机器地址与目录为占位符。原样使用时不要连接设备或提交作业。请先复制任务书，按本轮授权替换机器、容器、路径和访问方式。

# 在 Mac 上启动 HLE 纯文本吞吐实验

## 直接发给 FlagScale-Agent

在当前分支新启动的 FlagScale-Agent 输入框中粘贴[任务书](README.md)全文，保留首行 `$training-rsi`，按一次回车。也可以在有仓库读取权限的会话中只发送下面这句话。仓库位置不同时替换绝对路径。

```text
$training-rsi 请在当前会话读取并执行 /path/to/FlagScale-Agent/tasks/training-rsi/qwen36-hle-throughput/README.md，完成预检、实际训练、自主优化和复验交付。
```

这两种粘贴方式都会在首次模型请求前加载主角色的系统提示。派发时主 Agent 选定 Worker 角色后，框架会加载该角色的系统提示。无需手动设置角色环境变量。已有会话沿用原有历史目录和计划审阅设置。需要独立冷启动时用下方命令新开会话。

## 从 Mac 冷启动

下面的命令只在 **Mac 终端** 执行。先进入已安装当前分支的仓库根目录。准备好模型服务配置，若设置了 `FLAGSCALE_AGENT_CONFIG` 请使用绝对路径。确认宿主机已配置免交互 SSH 和主机身份校验。

- 默认单次调用会直接读取任务书，无需粘贴或手动审阅计划。预检通过后会提交真实训练。
- 要手动粘贴，把代码块最后一行换成 `run_training_rsi_agent interactive`，等出现 `>` 后粘贴任务书或上面的短指令。交互模式仍遵守原生审阅设置。可以从仓库根目录另开终端用 `pbcopy < tasks/training-rsi/qwen36-hle-throughput/README.md` 复制全文。
- 只做预检时，在交互模式中明确要求“只读取任务书并做只读预检，不提交任何训练或采样”，同时指定任务书路径。

```bash
task="$PWD/tasks/training-rsi/qwen36-hle-throughput/README.md"
skill="$PWD/flagscale_agent/skills/training-rsi"
root=$(mktemp -d "$HOME/training-rsi.XXXXXXXX") || exit 1
root=$(cd "$root" && pwd -P) || exit 1
printf '本轮目录 %s\n' "$root"

run_training_rsi_agent() (
  set -eu
  umask 077
  test -r "$task" && test -r "$skill/SKILL.md" || exit 1
  test -d "$root"
  export FLAGSCALE_AGENT_CONFIG="${FLAGSCALE_AGENT_CONFIG:-${FLAGSCALE_HOME:-$HOME/.flagscale}/agent.yaml}"
  export FLAGSCALE_HOME="$root/.flagscale" FLAGSCALE_TASKS_DIR="$root/ledger"
  unset FLAGSCALE_SKILL_ROLE
  unset FLAGSCALE_SESSION_ROOT FLAGSCALE_SESSION_ID FLAGSCALE_TASK_ID FLAGSCALE_TASK_DEPTH
  unset FLAGSCALE_TASK_ROLE FLAGSCALE_PARENT_TRACE FLAGSCALE_CONTRACT_PATH
  unset FLAGSCALE_RESUME_PATH FLAGSCALE_OUTPUT_DIR FLAGSCALE_AGENT_BIN
  unset FLAGSCALE_TASK_READERS FLAGSCALE_AUDIT_REVIEWER
  mkdir -p "$root/tmp"
  export TMPDIR="$root/tmp"
  cd "$root"
  case "${1:-}" in
    interactive) flagscale-agent ;;
    '') flagscale-agent "\$training-rsi 请读取并执行任务书 $task 。本轮专属目录为 $root ，已有本轮作业先查原单。" ;;
    *) printf '只支持无参数或 interactive\n' >&2; exit 1 ;;
  esac
)

run_training_rsi_agent
```

保存打印的本轮目录。新目录隔离默认会话、任务记录、记忆和临时文件，原生文件与 Shell 工具仍能访问外部路径。模型配置仅供原生服务加载，不向远端传递凭据。对于本次独立实验，禁止访问或清理旧的本地与远端实验目录。

恢复时确认原主会话已经退出。沿用原来的 `root`、`task` 和 `skill`，只调用 `run_training_rsi_agent`。换终端时重新定义这些变量和函数，不重复创建目录。核对本轮记录、设备、进程及退出回执。状态不明时保留现场，不重提或强行释放资源。
